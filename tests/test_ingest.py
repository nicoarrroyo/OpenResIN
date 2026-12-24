"""Tests for Stage 1a scene ingestion (src/openresin/ingest.py)."""

import ast
import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine
from shapely.geometry import box

from openresin import ingest

TILE_CRS = CRS.from_epsg(32631)
TILE_TRANSFORM = Affine(10.0, 0.0, 300000.0, 0.0, -10.0, 5800000.0)
SAFE_NAME = "S2B_MSIL2A_20260430T110619_N0512_R137_T31UCU_20260430T132541.SAFE"
PREFIX = "T31UCU_20260430T110619"


def _write_raster(path, data, crs=TILE_CRS, transform=TILE_TRANSFORM):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype=data.dtype,
        crs=crs,
        transform=transform,
    ) as dst:
        dst.write(data, 1)


def _write_mtd_xml(scene_dir, quantification=10000, offsets=None,
                   include_offsets=True, namespace=True):
    ns = ' xmlns:n1="https://psd-14.sentinel2.eo.esa.int/PSD/User_Product"'
    tag_open = f"<n1:Level-2A_User_Product{ns}>" if namespace else "<Root>"
    tag_close = "</n1:Level-2A_User_Product>" if namespace else "</Root>"

    offset_lines = []
    if include_offsets:
        if offsets is None:
            offsets = {band_id: -1000 for band_id in range(13)}
        for band_id, value in sorted(offsets.items()):
            offset_lines.append(
                f'    <BOA_ADD_OFFSET band_id="{band_id}">'
                f"{value}</BOA_ADD_OFFSET>"
            )
    offsets_xml = (
        "  <BOA_ADD_OFFSET_VALUES_LIST>\n"
        + "\n".join(offset_lines)
        + "\n  </BOA_ADD_OFFSET_VALUES_LIST>"
        if include_offsets
        else ""
    )
    quant_xml = (
        f"  <BOA_QUANTIFICATION_VALUE>{quantification}"
        "</BOA_QUANTIFICATION_VALUE>"
        if quantification is not None
        else ""
    )
    xml_text = f"{tag_open}\n{quant_xml}\n{offsets_xml}\n{tag_close}\n"
    (scene_dir / "MTD_MSIL2A.xml").write_text(xml_text, encoding="utf-8")


def _make_synthetic_safe(tmp_path, shape_10m=(12, 12), bands_10m=None,
                         bands_20m=None, include_offsets=True, offsets=None):
    """Create a minimal synthetic .SAFE directory with 10 m and 20 m bands."""
    scene_dir = tmp_path / SAFE_NAME
    img_10m = scene_dir / "GRANULE" / "L2A_T31UCU_A001" / "IMG_DATA" / "R10m"
    img_20m = scene_dir / "GRANULE" / "L2A_T31UCU_A001" / "IMG_DATA" / "R20m"
    img_10m.mkdir(parents=True, exist_ok=True)
    img_20m.mkdir(parents=True, exist_ok=True)

    _write_mtd_xml(scene_dir, offsets=offsets, include_offsets=include_offsets)

    h10, w10 = shape_10m
    h20, w20 = h10 // 2, w10 // 2
    transform_20m = TILE_TRANSFORM @ Affine.scale(2)

    for band in ingest.BANDS_10M:
        arr = (
            bands_10m[band]
            if bands_10m and band in bands_10m
            else np.full((h10, w10), 2000, dtype=np.uint16)
        )
        _write_raster(
            img_10m / f"{PREFIX}_{band}_10m.jp2",
            arr, transform=TILE_TRANSFORM,
        )

    for band in ingest.BANDS_20M:
        arr = (
            bands_20m[band]
            if bands_20m and band in bands_20m
            else np.full((h20, w20), 2500, dtype=np.uint16)
        )
        _write_raster(
            img_20m / f"{PREFIX}_{band}_20m.jp2",
            arr, transform=transform_20m,
        )

    return scene_dir


# %% 1. Scene discovery and metadata
def test_discover_scenes_filters_to_valid_safe_directories(tmp_path):
    good = tmp_path / SAFE_NAME
    good.mkdir()
    (tmp_path / "S2A_MSIL2A_20260425T110621_N0512_R137_T31UCU_X.SAFE").touch()
    (tmp_path / "short_name.SAFE").mkdir()
    (tmp_path / "README.md").touch()
    assert ingest.discover_scenes(str(tmp_path)) == [str(good)]


def test_check_boa_scaling_accepts_standard_product(tmp_path):
    scene_dir = _make_synthetic_safe(tmp_path)
    ingest.check_boa_scaling(str(scene_dir))


def test_check_boa_scaling_refuses_missing_offsets(tmp_path):
    scene_dir = _make_synthetic_safe(tmp_path, include_offsets=False)
    with pytest.raises(ValueError, match="unexpected reflectance scaling"):
        ingest.check_boa_scaling(str(scene_dir))


def test_check_boa_scaling_refuses_one_different_offset(tmp_path):
    offsets = {band_id: -1000 for band_id in range(13)}
    offsets[12] = -900
    scene_dir = _make_synthetic_safe(tmp_path, offsets=offsets)
    with pytest.raises(ValueError, match="unexpected reflectance scaling"):
        ingest.check_boa_scaling(str(scene_dir))


def test_missing_band_image_is_named(tmp_path):
    scene_dir = _make_synthetic_safe(tmp_path)
    Path(ingest.band_path(str(scene_dir), "B11", "20m")).unlink()
    with pytest.raises(FileNotFoundError, match="B11_20m"):
        ingest.band_path(str(scene_dir), "B11", "20m")


# %% 2. Cloud inference device
def _fake_predictor(monkeypatch, gpu_available, error=None):
    """Replace OmniCloudMask with a recorder; return its list of calls."""
    calls = []

    def predict_from_array(stacked, **options):
        calls.append(options)
        if error is not None:
            raise error
        return np.zeros((1, *stacked.shape[1:]), dtype=np.uint8)

    monkeypatch.setattr("torch.cuda.is_available", lambda: gpu_available)
    monkeypatch.setattr(
        "omnicloudmask.predict_from_array", predict_from_array)
    return calls


def test_cloud_mask_uses_cpu_in_full_precision_without_gpu(monkeypatch,
                                                           capsys):
    calls = _fake_predictor(monkeypatch, gpu_available=False)
    band = np.full((4, 4), 2000, dtype=np.uint16)
    ingest.predict_cloud_mask(band, band, band)
    assert len(calls) == 1
    assert calls[0]["inference_device"] == "cpu"
    assert calls[0]["inference_dtype"] == "fp32"
    assert "no CUDA GPU" in capsys.readouterr().out


def test_cloud_mask_does_not_hide_errors(monkeypatch):
    calls = _fake_predictor(
        monkeypatch, gpu_available=True, error=TypeError("a bug"))
    band = np.full((4, 4), 2000, dtype=np.uint16)
    with pytest.raises(TypeError, match="a bug"):
        ingest.predict_cloud_mask(band, band, band)
    assert len(calls) == 1


# %% 3. Pre-offset NoData, BOA conversion, and 20 m resampling
def test_pre_offset_nodata_masked_and_negative_boa_preserved(tmp_path):
    """DN == 0 becomes NaN before offset; small positive DN stays negative."""
    b03 = np.full((8, 8), 2000, dtype=np.uint16)
    b03[0, 0] = 0      # unimaged NoData -> must become NaN, not -0.1
    b03[0, 1] = 500    # dark water -> (500 - 1000) / 10000 = -0.05 (kept!)
    b11 = np.full((4, 4), 2500, dtype=np.uint16)
    b11[0, 0] = 0      # native 20 m NoData

    scene_dir = _make_synthetic_safe(
        tmp_path, shape_10m=(8, 8),
        bands_10m={"B03": b03}, bands_20m={"B11": b11},
    )
    bands_10m, _ = ingest.read_10m_bands(str(scene_dir))
    cloud_mask = np.zeros((8, 8), dtype=np.uint8)

    boa = ingest.resample_and_convert_boa(
        str(scene_dir), bands_10m, cloud_mask)

    assert boa["B03"].dtype == np.float32
    assert np.isnan(boa["B03"][0, 0])
    assert np.isclose(boa["B03"][0, 1], -0.05)
    assert np.isclose(boa["B03"][4, 4], 0.10)
    assert np.isnan(boa["B11"][0, 0])
    assert np.isclose(boa["B11"][6, 6], 0.15)


def test_20m_cloud_child_masking_blocks_cloud_bleed(tmp_path):
    """A single cloudy 10 m pixel masks its 2 x 2 20 m parent before warp."""
    b11 = np.full((6, 6), 2000, dtype=np.uint16)
    b11[2, 2] = 9000  # bright cloud pixel in native 20 m grid

    scene_dir = _make_synthetic_safe(
        tmp_path, shape_10m=(12, 12), bands_20m={"B11": b11})
    bands_10m, _ = ingest.read_10m_bands(str(scene_dir))

    # Flag only one 10 m child of 20 m pixel (2, 2) -> 10 m pixel (4, 4).
    cloud_mask = np.zeros((12, 12), dtype=np.uint8)
    cloud_mask[4, 4] = 1

    boa = ingest.resample_and_convert_boa(
        str(scene_dir), bands_10m, cloud_mask)

    # All four 10 m children of (2, 2) must not contain bright 9000 bleed.
    finite_vals = boa["B11"][np.isfinite(boa["B11"])]
    assert np.allclose(finite_vals, 0.10)
    assert np.isnan(boa["B11"][4, 4])


def test_striped_resampling_matches_single_pass_with_halo(tmp_path,
                                                          monkeypatch):
    """Bilinear strip boundaries match a single-pass warp bit-for-bit."""
    rng = np.random.default_rng(42)
    b11 = rng.integers(1200, 4000, size=(8, 8), dtype=np.uint16)
    scene_dir = _make_synthetic_safe(
        tmp_path, shape_10m=(16, 16), bands_20m={"B11": b11})
    bands_10m, _ = ingest.read_10m_bands(str(scene_dir))
    cloud_mask = np.zeros((16, 16), dtype=np.uint8)

    monkeypatch.setattr(ingest, "STRIP_ROWS_10M", 1000)
    single_pass = ingest.resample_and_convert_boa(
        str(scene_dir), bands_10m, cloud_mask)

    monkeypatch.setattr(ingest, "STRIP_ROWS_10M", 4)
    striped = ingest.resample_and_convert_boa(
        str(scene_dir), bands_10m, cloud_mask)

    np.testing.assert_array_equal(striped["B11"], single_pass["B11"])


# %% 4. Static masks (sea and urban)
def _write_land_geojson(path, geom, crs=TILE_CRS):
    gdf = gpd.GeoDataFrame({"id": [1]}, geometry=[geom], crs=crs)
    gdf.to_file(path, driver="GeoJSON")


def test_build_static_masks_reprojects_urban_on_transform_or_crs_mismatch(
        tmp_path):
    """Same-shape urban raster with shifted transform or other CRS reprojects."""
    profile = {
        "height": 8,
        "width": 8,
        "crs": TILE_CRS,
        "transform": TILE_TRANSFORM,
    }
    # Land covers west half (x: 300000..300040); east half is sea.
    sea_path = tmp_path / "land.geojson"
    land_geom = box(300000.0, 5799920.0, 300040.0, 5800000.0)
    _write_land_geojson(sea_path, land_geom, crs=TILE_CRS)

    # Urban raster has SAME (8, 8) shape and CRS, but shifted 20 m east.
    urban_shifted = np.zeros((8, 8), dtype=np.uint8)
    urban_shifted[:, 0:2] = 20  # covers x: 300020..300040 in world coords
    shifted_transform = Affine(10.0, 0.0, 300020.0, 0.0, -10.0, 5800000.0)
    urban_path = tmp_path / "urban_shifted.tif"
    _write_raster(urban_path, urban_shifted, crs=TILE_CRS,
                  transform=shifted_transform)

    masks = ingest.build_static_masks(profile, str(sea_path), str(urban_path))

    # Sea mask: west 4 cols are land (False), east 4 cols are sea (True).
    assert not masks["sea"][:, :4].any()
    assert masks["sea"][:, 4:].all()

    # Urban mask must land on cols 2..3 (x: 300020..300040), NOT cols 0..1!
    assert not masks["urban"][:, :2].any()
    assert masks["urban"][:, 2:4].all()
    assert not masks["urban"][:, 4:].any()

    # Now test a same-shape urban raster in a different CRS (EPSG:27700).
    urban_bng = np.full((8, 8), 21, dtype=np.uint8)
    bng_crs = CRS.from_epsg(27700)
    # Place it far away in BNG so reprojected overlap with TILE_CRS is empty.
    bng_transform = Affine(10.0, 0.0, 100000.0, 0.0, -10.0, 100000.0)
    urban_bng_path = tmp_path / "urban_bng.tif"
    _write_raster(urban_bng_path, urban_bng, crs=bng_crs,
                  transform=bng_transform)

    masks_bng = ingest.build_static_masks(
        profile, str(sea_path), str(urban_bng_path))
    assert not masks_bng["urban"].any()


def test_urban_raster_in_neighbouring_utm_zone_is_reprojected(tmp_path):
    """Equal coordinate numbers in another CRS are a different place.

    Guards the image_handling.py:117 bug, which read the window directly
    because its shape matched and marked every pixel here as urban.
    """
    profile = {
        "height": 8,
        "width": 8,
        "crs": TILE_CRS,
        "transform": TILE_TRANSFORM,
    }
    all_urban = np.full((40, 40), 20, dtype=np.uint8)
    zone_30_transform = Affine(10.0, 0.0, 299900.0, 0.0, -10.0, 5800100.0)
    urban_path = tmp_path / "urban_zone_30.tif"
    _write_raster(urban_path, all_urban, crs=CRS.from_epsg(32630),
                  transform=zone_30_transform)
    assert not ingest._build_urban_mask(profile, str(urban_path)).any()


def test_land_file_without_nearby_land_warns(tmp_path, capsys):
    profile = {
        "height": 8,
        "width": 8,
        "crs": TILE_CRS,
        "transform": TILE_TRANSFORM,
    }
    land_path = tmp_path / "far_land.geojson"
    _write_land_geojson(
        land_path, box(100000.0, 5099920.0, 100040.0, 5100000.0))
    assert ingest._build_sea_mask(profile, str(land_path)).all()
    assert "every pixel will be marked as sea" in capsys.readouterr().out


# %% 5. Validity priority and GeoTIFF round-trip
def test_build_validity_mask_enforces_overlap_priority():
    """Priority: 1 (nodata) > 2 (cloud) > 3 (sea) > 4 (urban) > 0 (valid)."""
    shape = (2, 8)  # one row of four 20 m pixels
    bands_10m = {b: np.full(shape, 2000, dtype=np.uint16)
                 for b in ingest.BANDS_10M}
    boa_bands = {b: np.full(shape, 0.1, dtype=np.float32)
                 for b in ingest.ALL_BANDS}

    cloud_mask = np.zeros(shape, dtype=np.uint8)
    sea_mask = np.zeros(shape, dtype=bool)
    urban_mask = np.zeros(shape, dtype=bool)

    # Cols 0-1: nodata + cloud + sea + urban -> 1; cloud + sea + urban -> 2
    bands_10m["B02"][:, 0] = 0
    cloud_mask[:, 0:2] = 1
    sea_mask[:, 0:2] = True
    urban_mask[:, 0:2] = True

    # Cols 2-3: sea + urban -> 3; urban only -> 4
    sea_mask[:, 2] = True
    urban_mask[:, 2:4] = True

    # Cols 4-5: cloud -> 2; clear but lost with the shared 20 m pixel -> 2
    cloud_mask[:, 4] = 3
    boa_bands["B11"][:, 4:6] = np.nan

    # Cols 6-7: 20 m value missing with no cloud -> 1; clean pixel -> 0
    boa_bands["B11"][:, 6] = np.nan

    validity = ingest.build_validity_mask(
        bands_10m, boa_bands, cloud_mask, sea_mask, urban_mask)
    assert validity.dtype == np.uint8
    expected = [1, 2, 3, 4, 2, 2, 1, 0]
    np.testing.assert_array_equal(validity, [expected, expected])


def test_ingest_scene_roundtrips_tiled_validity_geotiff(tmp_path,
                                                        monkeypatch):
    b02 = np.full((8, 8), 2000, dtype=np.uint16)
    b02[0, 0] = 0  # nodata
    scene_dir = _make_synthetic_safe(
        tmp_path, shape_10m=(8, 8), bands_10m={"B02": b02})

    # Land covers west 6 cols; east 2 cols are sea.
    sea_path = tmp_path / "land.geojson"
    _write_land_geojson(
        sea_path, box(300000.0, 5799920.0, 300060.0, 5800000.0))

    # Urban covers row 7.
    urban = np.zeros((8, 8), dtype=np.uint8)
    urban[7, :] = 20
    urban_path = tmp_path / "urban.tif"
    _write_raster(urban_path, urban)

    fake_cloud = np.zeros((8, 8), dtype=np.uint8)
    fake_cloud[0, 0] = 1  # overlaps nodata -> stays 1
    fake_cloud[2, 2] = 3  # shadow -> 2
    monkeypatch.setattr(
        ingest, "predict_cloud_mask", lambda *args, **kwargs: fake_cloud)

    out_dir = tmp_path / "out"
    result = ingest.ingest_scene(
        str(scene_dir), str(out_dir), str(sea_path), str(urban_path))

    validity_path = Path(result["validity_path"])
    assert validity_path.name == f"validity_{SAFE_NAME}.tif"
    assert validity_path.is_file()

    with rasterio.open(validity_path) as src:
        assert src.dtypes == ("uint8",)
        assert src.count == 1
        assert src.nodata is None
        assert src.descriptions == ("validity",)
        assert src.profile["tiled"] is True
        assert src.block_shapes == [(512, 512)]
        assert src.compression.name.lower() == "deflate"
        on_disk = src.read(1)

    np.testing.assert_array_equal(on_disk, result["validity"])
    assert on_disk[0, 0] == ingest.VALIDITY_NODATA
    assert on_disk[2, 2] == ingest.VALIDITY_CLOUD
    assert on_disk[4, 7] == ingest.VALIDITY_SEA
    assert on_disk[7, 1] == ingest.VALIDITY_URBAN
    assert on_disk[5, 3] == ingest.VALIDITY_VALID


def test_ingest_has_no_v1_sw_imports():
    """V2 modules must not import from legacy _sw modules."""
    source_path = Path(ingest.__file__)
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    sw_imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module and "_sw" in node.module:
                sw_imports.append(node.module)
            for alias in node.names:
                if "_sw" in alias.name:
                    sw_imports.append(alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if "_sw" in alias.name:
                    sw_imports.append(alias.name)
    assert sw_imports == []
