"""Compute the difference between SRTM and LiDAR DEMs (SRTM - LiDAR)."""
import numpy as np
from osgeo import gdal

gdal.UseExceptions()

srtm_path = "n52_e012_1arc_v3.tif"
lidar_paths = {
    "1m": "interpolated_cut.tif",
    "3m": "interpolated_cut_3m.tif",
    "10m": "interpolated_cut_10m.tif",
}

for res, path in lidar_paths.items():
    # read LiDAR, set no-data to NaN
    lidar_ds = gdal.Open(path)
    band = lidar_ds.GetRasterBand(1)
    lidar = band.ReadAsArray().astype(np.float32)
    lidar[lidar == band.GetNoDataValue()] = np.nan

    # reproject SRTM (WGS84) onto the LiDAR grid (UTM 33N);
    # nearest neighbour keeps the original SRTM pixel values
    gt = lidar_ds.GetGeoTransform()
    width, height = lidar_ds.RasterXSize, lidar_ds.RasterYSize
    bounds = (gt[0], gt[3] + height * gt[5], gt[0] + width * gt[1], gt[3])
    srtm_ds = gdal.Warp("", srtm_path, format="MEM",
                        dstSRS=lidar_ds.GetProjection(), outputBounds=bounds,
                        width=width, height=height, resampleAlg="near",
                        outputType=gdal.GDT_Float32, dstNodata=np.nan)
    diff = srtm_ds.ReadAsArray() - lidar

    # write difference raster
    out = gdal.GetDriverByName("GTiff").Create(
        f"diff_lidar_srtm_{res}.tif", width, height, 1, gdal.GDT_Float32)
    out.SetGeoTransform(gt)
    out.SetProjection(lidar_ds.GetProjection())
    out.GetRasterBand(1).SetNoDataValue(np.nan)
    out.GetRasterBand(1).WriteArray(diff)
    out = None

    print(f"{res}: mean difference {np.nanmean(diff):.2f} m")
