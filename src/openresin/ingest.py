"""Stage 1a: ingest one Sentinel-2 L2A scene to BOA reflectance and validity.

Reads 10 m and 20 m bands from a .SAFE product, runs OmniCloudMask at 10 m,
rasterises sea and urban masks once as booleans, bilinearly resamples the six
20 m bands onto the 10 m B03 grid, converts all 10 bands to finite unclamped
float32 BOA reflectance, and writes a coded uint8 validity GeoTIFF.
"""

import glob
import os
import xml.etree.ElementTree as ET

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import array_bounds
from rasterio.warp import reproject
from rasterio.windows import Window, from_bounds

from . import config as c

BANDS_10M = ("B02", "B03", "B04", "B08")
BANDS_20M = ("B05", "B06", "B07", "B8A", "B11", "B12")
ALL_BANDS = BANDS_10M + BANDS_20M

# Reflectance = (DN + BOA_OFFSET) / BOA_QUANTIFICATION, the same for all bands.
BOA_OFFSET = -1000.0
BOA_QUANTIFICATION = 10000.0

# Coded validity raster values, ordered by priority: 1 > 2 > 3 > 4 > 0.
VALIDITY_VALID = 0
VALIDITY_NODATA = 1
VALIDITY_CLOUD = 2
VALIDITY_SEA = 3
VALIDITY_URBAN = 4

# CEH Land Cover Map classes representing urban and suburban land cover.
URBAN_CLASS_CODES = (20, 21)

# Horizontal strip height (even 10 m rows) for bounded-memory 20 m resampling.
STRIP_ROWS_10M = 512
TILE_BLOCK_PX = 512


# %% 1. Discover scenes and locate band images
def discover_scenes(sat_images_dir):
    """Return sorted Sentinel-2 .SAFE scene directories from one directory."""
    scenes = []
    for name in sorted(os.listdir(sat_images_dir)):
        path = os.path.join(sat_images_dir, name)
        if (name.endswith(".SAFE")
                and len(name.split("_")) == 7
                and os.path.isdir(path)):
            scenes.append(path)
    return scenes


def band_path(scene_dir, band, resolution):
    """Return the path of one band image, for example B03 at "10m".

    The granule folder and image names vary by scene, so they are matched by
    pattern. A missing image means the scene was only partly copied.
    """
    pattern = os.path.join(
        scene_dir, "GRANULE", "*", "IMG_DATA", f"R{resolution}",
        f"*_{band}_{resolution}.jp2")
    matches = glob.glob(pattern)
    if len(matches) != 1:
        raise FileNotFoundError(
            f"expected one image matching {pattern}, found {len(matches)}")
    return matches[0]


# %% 2. Check the reflectance scaling
def check_boa_scaling(scene_dir):
    """Refuse a scene that does not use BOA_OFFSET and BOA_QUANTIFICATION.

    Products before processing baseline 04.00 have no offset. Applying one
    would silently make every reflectance 0.1 too low.
    """
    metadata_path = os.path.join(scene_dir, "MTD_MSIL2A.xml")
    root = ET.parse(metadata_path).getroot()
    offsets = {float(item.text) for item in root.iter("BOA_ADD_OFFSET")}
    quantifications = {
        float(item.text) for item in root.iter("BOA_QUANTIFICATION_VALUE")}

    if offsets != {BOA_OFFSET} or quantifications != {BOA_QUANTIFICATION}:
        raise ValueError(
            f"unexpected reflectance scaling in {metadata_path}: "
            f"offsets {offsets}, quantification {quantifications}")


# %% 3. Read 10 m bands and predict clouds
def read_10m_bands(scene_dir):
    """Read raw B02, B03, B04, B08 DN arrays and the B03 10 m raster profile."""
    bands_10m = {}
    for band in BANDS_10M:
        with rasterio.open(band_path(scene_dir, band, "10m")) as src:
            bands_10m[band] = src.read(1)
            if band == "B03":
                profile = src.profile.copy()
    return bands_10m, profile


def predict_cloud_mask(red, green, nir, inference_device=None,
                       inference_dtype=None):
    """Run OmniCloudMask on raw 10 m red (B04), green (B03), and NIR (B08).

    Uses the CPU, with a warning, when no CUDA GPU is available. Any other
    failure, including a full GPU, stops the run.
    """
    import torch
    from omnicloudmask import predict_from_array

    if inference_device is None:
        inference_device = c.SW_OCM_DEVICE
    if inference_device == "cuda" and not torch.cuda.is_available():
        print("WARNING: no CUDA GPU available; using the CPU (slower)")
        inference_device = "cpu"
    if inference_dtype is None:
        # OmniCloudMask advises against reduced precision on the CPU.
        inference_dtype = (
            "fp32" if inference_device == "cpu" else c.SW_OCM_DTYPE)

    stacked = np.stack((red, green, nir)).astype(np.float32)
    cloud_mask = predict_from_array(
        stacked,
        patch_size=c.SW_OCM_PATCH_SIZE,
        patch_overlap=c.SW_OCM_PATCH_OVERLAP,
        batch_size=c.SW_OCM_BATCH_SIZE,
        inference_device=inference_device,
        inference_dtype=inference_dtype,
    )[0]
    if inference_device != "cpu":
        torch.cuda.empty_cache()
    return cloud_mask


# %% 4. Build static boolean sea and urban masks
def _build_sea_mask(profile, sea_path):
    """Rasterise land-boundary vector file and invert to a boolean sea mask."""
    import fiona
    import geopandas as gpd
    from rasterio import features
    from shapely.geometry import box

    height = profile["height"]
    width = profile["width"]
    s2_crs = profile["crs"]
    s2_transform = profile["transform"]
    s2_bounds = array_bounds(height, width, s2_transform)

    with fiona.open(sea_path, "r") as collection:
        vector_crs = collection.crs

    if s2_crs != vector_crs:
        bbox_gdf = gpd.GeoDataFrame(
            {"geometry": [box(*s2_bounds)]}, crs=s2_crs)
        filter_bounds = tuple(bbox_gdf.to_crs(vector_crs).total_bounds)
    else:
        filter_bounds = s2_bounds

    land_gdf = gpd.read_file(sea_path, bbox=filter_bounds)
    if land_gdf.empty:
        print(f"WARNING: no land in {sea_path} overlaps this scene; "
              "every pixel will be marked as sea")
        return np.ones((height, width), dtype=bool)

    if land_gdf.crs != s2_crs:
        land_gdf = land_gdf.to_crs(s2_crs)

    land_raster = features.rasterize(
        shapes=land_gdf.geometry,
        out_shape=(height, width),
        fill=0,
        transform=s2_transform,
        default_value=1,
        dtype=np.uint8,
    )
    return land_raster == 0


def _build_urban_mask(profile, urban_path):
    """Read or nearest-reproject urban land-cover raster to a boolean mask.

    Checks both CRS and exact affine transform alignment before skipping
    reprojection, so a same-shape but shifted or different-CRS raster is
    never read unaligned.
    """
    height = profile["height"]
    width = profile["width"]
    s2_crs = profile["crs"]
    s2_transform = profile["transform"]
    s2_bounds = array_bounds(height, width, s2_transform)

    with rasterio.open(urban_path) as urban_src:
        direct_window = None
        if urban_src.crs == s2_crs:
            raw_win = from_bounds(*s2_bounds, transform=urban_src.transform)
            col_off = round(raw_win.col_off)
            row_off = round(raw_win.row_off)
            candidate = Window(col_off, row_off, width, height)
            in_bounds = (
                col_off >= 0
                and row_off >= 0
                and col_off + width <= urban_src.width
                and row_off + height <= urban_src.height
            )
            if (in_bounds
                    and urban_src.window_transform(candidate) == s2_transform):
                direct_window = candidate

        if direct_window is not None:
            urban_codes = urban_src.read(1, window=direct_window)
        else:
            urban_codes = np.zeros((height, width), dtype=np.uint8)
            reproject(
                source=rasterio.band(urban_src, 1),
                destination=urban_codes,
                src_transform=urban_src.transform,
                src_crs=urban_src.crs,
                dst_transform=s2_transform,
                dst_crs=s2_crs,
                resampling=Resampling.nearest,
            )

    return np.isin(urban_codes, URBAN_CLASS_CODES)


def build_static_masks(profile, sea_path, urban_path):
    """Rasterise sea and urban masks once as boolean 10 m arrays."""
    return {
        "sea": _build_sea_mask(profile, sea_path),
        "urban": _build_urban_mask(profile, urban_path),
    }


# %% 5. Resample 20 m bands and convert all 10 bands to BOA reflectance
def _cloudy_20m_pixels(cloudy_10m):
    """Mark each 20 m pixel that has cloud in any of its four 10 m pixels."""
    height, width = cloudy_10m.shape
    blocks = cloudy_10m.reshape(height // 2, 2, width // 2, 2)
    return blocks.any(axis=(1, 3))


def _resample_20m_strip(source, reference, row0, row1, cloudy_10m):
    """Mask native 20 m DN == 0 and cloud children, then bilinearly resample."""
    # One native-pixel halo supplies bilinear neighbours across strip edges.
    row_start = max(0, row0 // 2 - 1)
    row_end = min(source.height, (row1 + 1) // 2 + 1)
    n_rows_20m = row_end - row_start

    source_window = Window(0, row_start, source.width, n_rows_20m)
    dn_20m = source.read(1, window=source_window).astype(np.float32)

    cloud_20m = _cloudy_20m_pixels(cloudy_10m[2 * row_start:2 * row_end, :])
    dn_20m[(dn_20m == c.SW_NODATA_VALUE) | cloud_20m] = np.nan

    target = np.full((row1 - row0, reference.width), np.nan, dtype=np.float32)
    target_window = Window(0, row0, reference.width, row1 - row0)
    reproject(
        source=dn_20m,
        destination=target,
        src_transform=source.window_transform(source_window),
        src_crs=source.crs,
        src_nodata=np.nan,
        dst_transform=reference.window_transform(target_window),
        dst_crs=reference.crs,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )
    return target


def resample_and_convert_boa(scene_dir, bands_10m, cloud_mask):
    """Convert all 10 bands to finite unclamped float32 BOA reflectance.

    Per-band DN == 0 is masked before adding BOA_OFFSET. For 20 m bands,
    any 20 m pixel whose 2 x 2 10 m children contain cloud/shadow is also
    masked before bilinear resampling onto the 10 m B03 grid.
    """
    cloudy = np.isin(cloud_mask, c.SW_CLOUD_SHADOW_CLASSES)
    boa_bands = {}

    for band in BANDS_10M:
        raw_dn = bands_10m[band]
        nodata = raw_dn == c.SW_NODATA_VALUE
        boa = (raw_dn.astype(np.float32) + BOA_OFFSET) / BOA_QUANTIFICATION
        boa[nodata | cloudy] = np.nan
        boa_bands[band] = boa

    with rasterio.open(band_path(scene_dir, "B03", "10m")) as reference:
        for band in BANDS_20M:
            dn_10m = np.empty(reference.shape, dtype=np.float32)
            with rasterio.open(band_path(scene_dir, band, "20m")) as source:
                for row0 in range(0, reference.height, STRIP_ROWS_10M):
                    row1 = min(row0 + STRIP_ROWS_10M, reference.height)
                    dn_10m[row0:row1, :] = _resample_20m_strip(
                        source, reference, row0, row1, cloudy)

            boa = (dn_10m + BOA_OFFSET) / BOA_QUANTIFICATION
            boa[cloudy] = np.nan
            boa_bands[band] = boa

    return boa_bands


# %% 6. Build and write the coded validity GeoTIFF
def build_validity_mask(bands_10m, boa_bands, cloud_mask, sea_mask,
                        urban_mask):
    """Combine masks into uint8 codes with priority 1 > 2 > 3 > 4 > 0.

    Codes: 0 = valid, 1 = nodata, 2 = cloud/shadow, 3 = sea, 4 = urban.
    Unimaged swath edges (10 m DN == 0) always take code 1 even if cloud or
    sea masks overlap them.
    """
    shape = cloud_mask.shape
    nodata_10m = np.zeros(shape, dtype=bool)
    for band in BANDS_10M:
        nodata_10m |= (bands_10m[band] == c.SW_NODATA_VALUE)

    cloudy = np.isin(cloud_mask, c.SW_CLOUD_SHADOW_CLASSES)

    nonfinite_boa = np.zeros(shape, dtype=bool)
    for band in ALL_BANDS:
        nonfinite_boa |= ~np.isfinite(boa_bands[band])

    # A clear 10 m pixel loses its 20 m bands when it shares a 20 m pixel with
    # cloud, so it is coded as cloud. Any other missing value is nodata.
    shares_cloudy_20m = _cloudy_20m_pixels(cloudy).repeat(2, 0).repeat(2, 1)
    lost_to_cloud = nonfinite_boa & shares_cloudy_20m

    # Apply from lowest to highest priority: 0 < 4 < 3 < 2 < 1.
    validity = np.full(shape, VALIDITY_VALID, dtype=np.uint8)
    validity[urban_mask] = VALIDITY_URBAN
    validity[sea_mask] = VALIDITY_SEA
    validity[nonfinite_boa] = VALIDITY_NODATA
    validity[cloudy | lost_to_cloud] = VALIDITY_CLOUD
    validity[nodata_10m] = VALIDITY_NODATA
    return validity


def write_validity_geotiff(path, validity, profile):
    """Write tiled 512 x 512 deflate-compressed uint8 validity GeoTIFF."""
    if validity.dtype != np.uint8:
        raise ValueError(
            f"validity array must be uint8, got {validity.dtype}")
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    out_profile = {
        "driver": "GTiff",
        "dtype": "uint8",
        "count": 1,
        "width": profile["width"],
        "height": profile["height"],
        "crs": profile["crs"],
        "transform": profile["transform"],
        "tiled": True,
        "blockxsize": TILE_BLOCK_PX,
        "blockysize": TILE_BLOCK_PX,
        "compress": "deflate",
        "nodata": None,
    }
    with rasterio.open(path, "w", **out_profile) as dst:
        dst.write(validity, 1)
        dst.set_band_description(1, "validity")


# %% 7. Orchestrate scene ingestion
def ingest_scene(scene_dir, out_dir, sea_path, urban_path,
                 inference_device=None, inference_dtype=None):
    """Ingest one Sentinel-2 .SAFE scene and write validity_<SAFE>.tif."""
    # Stop before the slow steps if the reflectance formula does not apply.
    check_boa_scaling(scene_dir)

    # The B03 profile defines the 10 m grid that every later array uses.
    bands_10m, profile = read_10m_bands(scene_dir)

    # Clouds are found first because they must be removed before resampling.
    cloud_mask = predict_cloud_mask(
        bands_10m["B04"], bands_10m["B03"], bands_10m["B08"],
        inference_device=inference_device,
        inference_dtype=inference_dtype,
    )

    # Sea and urban areas come from map files, not from the image.
    static_masks = build_static_masks(profile, sea_path, urban_path)

    # Missing and cloudy pixels become NaN; sea and urban keep their values.
    boa_bands = resample_and_convert_boa(scene_dir, bands_10m, cloud_mask)

    # Record why each pixel is unusable, or 0 if it can be used.
    validity = build_validity_mask(
        bands_10m, boa_bands, cloud_mask,
        static_masks["sea"], static_masks["urban"],
    )

    scene = os.path.basename(os.path.normpath(scene_dir))
    validity_path = os.path.join(out_dir, f"validity_{scene}.tif")
    write_validity_geotiff(validity_path, validity, profile)

    # The bands stay in memory for the feature step; only validity is saved.
    return {
        "scene": scene,
        "bands": boa_bands,
        "validity": validity,
        "profile": profile,
        "validity_path": validity_path,
    }
