from pyhdf.SD import *
import scipy.interpolate
from osgeo.gdalconst import *
from shapely.geometry import Polygon
from osgeo import gdal
import glob, os
import ntpath
import numpy as np
import rasterio
from rasterio.mask import mask
import cv2
import dataset_utils

os.environ['GDAL_PAM_ENABLED'] = 'NO'
import sklearn.feature_extraction
import tifffile

FINAL_RESOLUTION = 0.0001801801802 / 2  # 10 meters
CORRUPTED_AMS_FILES = """FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0700103_03_20061028_0118_0122_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0700103_02_20061028_0105_0112_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0700103_08_20061028_0735_0745_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0700103_09_20061028_0751_0756_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0700103_10_20061028_0812_0824_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0700103_11_20061028_0829_0833_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0700103_12_20061028_0849_0858_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0700103_13_20061028_0907_0912_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0700103_15_20061028_0955_0959_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0700103_16_20061028_1003_1016_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0700103_17_20061028_1041_1055_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0700103_18_20061028_1100_1104_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0700103_19_20061028_1108_1122_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0700103_20_20061028_1126_1130_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0700103_21_20061028_1138_1149_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0700103_22_20061028_1157_1202_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0700103_23_20061028_1209_1221_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0700103_24_20061028_1227_1232_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0700103_25_20061028_1239_1251_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0700103_26_20061028_1259_1303_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0700103_27_20061028_1316_1324_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704300_04_20070829_0235_0244_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704300_05_20070829_0246_0254_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704300_06_20070829_0400_0408_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704300_07_20070829_0413_0423_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704300_08_20070829_0426_0434_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704300_09_20070829_0454_0501_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704300_10_20070829_0503_0512_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704300_11_20070829_0514_0521_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704300_12_20070829_0544_0554_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704300_13_20070829_0556_0605_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704300_14_20070829_0607_0616_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704300_15_20070829_0742_0751_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704300_16_20070829_0753_0801_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704300_17_20070829_0804_0813_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704300_18_20070829_0816_0824_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704300_19_20070829_0829_0839_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704300_20_20070829_0841_0850_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704300_21_20070829_0853_0902_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704300_22_20070829_0904_0913_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704400_04_20070908_0425_0430_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704400_05_20070908_0436_0444_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704400_06_20070908_0447_0453_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704400_07_20070908_0457_0503_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704400_08_20070908_0537_0542_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704400_09_20070908_0631_0636_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704400_10_20070908_0638_0644_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704400_11_20070908_0647_0654_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704400_12_20070908_0823_0828_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704400_15_20070908_1129_1134_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704400_16_20070908_1137_1146_V02
FIRE_EMPHASIZING_ENHANCED_CLEAN_TIF_AMSL1B_0704400_17_20070908_1307_1315_V02"""
CORRUPTED_AMS_FILES = CORRUPTED_AMS_FILES.split('\n')
CORRUPTED_AMS_FILES = [file + '.tif' for file in CORRUPTED_AMS_FILES]
CORRUPTED_AMS_FILES = [file[17:] for file in CORRUPTED_AMS_FILES]


def enhance(tif_file):
    img = cv2.imread(tif_file)
    R, G, B = cv2.split(img)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    R = clahe.apply(R)
    G = clahe.apply(G)
    B = clahe.apply(B)

    R = clahe.apply(R)
    G = clahe.apply(G)
    B = clahe.apply(B)

    img = cv2.merge((R, G, B))

    cv2.imwrite(f'{os.path.dirname(tif_file)}/ENHANCED_{os.path.basename(tif_file)}', img)


def enhance_tif_folder(in_folder, out_folder):
    tif_files = glob.glob(f"{in_folder}/*.tif")
    for tif_file in tif_files:
        enhance(tif_file)


def get_image_basename(img):
    return '_'.join(os.path.basename(img).split('_')[4:])


def get_image_band(img):
    return int(os.path.basename(img).split('_')[3])


def get_slices(data, bands):
    im_slices = data
    im_slices = np.rint(dataset_utils.normalize(im_slices) * 255).astype(int)
    im_slices = im_slices[:, bands, :] # swap this line w one above to get back to band-by-band norm
    im_slices = np.swapaxes(im_slices, 0, 1)
    return im_slices


def get_geotransform(flat_lat, flat_long, res):
    ymin, ymax = min(flat_lat), max(flat_lat)
    xmin, xmax = min(flat_long), max(flat_long)
    geotransform = (xmin, res, 0, ymax, 0, -res)
    return geotransform


def get_new_grid(flat_lat, flat_long, res):
    ymin, ymax = min(flat_lat), max(flat_lat)
    xmin, xmax = min(flat_long), max(flat_long)
    xi = np.arange(xmin, xmax, res)
    yi = np.arange(ymin, ymax, res)
    xi, yi = np.meshgrid(xi, yi)
    return (xi, yi)


def interpolate_hdf(data, bands, old_long_lat_grid, new_long_lat_grid):
    data_slices = []
    data_slices = get_slices(data, bands)

    interp_data = []
    for layer in data_slices:
        ex_slice = layer.flatten()

        zi = scipy.interpolate.griddata(old_long_lat_grid, ex_slice, new_long_lat_grid, method='nearest', fill_value=-1)
        shape = zi.shape
        zi = zi[::-1, :]
        interp_data.append(zi)

    return interp_data


def write_data_out(interp_data, out_data):
    for i in range(len(interp_data)):
        out_band = out_data.GetRasterBand(i + 1)
        out_band.WriteArray(interp_data[i], 0, 0)
        out_band.FlushCache()
        out_band.SetNoDataValue(-1)


def get_outside_points(lats, longs):
    new_long = np.array([])
    new_lat = np.array([])

    new_long = np.append(new_long, longs[0])
    new_lat = np.append(new_lat, lats[0])

    lats = lats.T
    longs = longs.T
    new_long = np.append(new_long, longs[0])
    new_lat = np.append(new_lat, lats[0])

    lats = lats.T
    longs = longs.T
    new_long = np.append(new_long, np.flip(longs[len(longs) - 1]))
    new_lat = np.append(new_lat, np.flip(lats[len(lats) - 1]))

    lats = lats.T
    longs = longs.T
    new_long = np.append(new_long, np.flip(longs[len(longs) - 1]))
    new_lat = np.append(new_lat, np.flip(lats[len(lats) - 1]))

    new_latlong = np.array(list(zip(new_long, new_lat)))

    return new_latlong


def crop_to_hdf(lats, longs, tif_file):
    shell_points = get_outside_points(lats, longs)
    hull = Polygon(shell_points)
    hull_pts = list(hull.exterior.coords)
    hull_geom = [{'type': 'Polygon', 'coordinates': [hull_pts]}]

    with rasterio.open(tif_file) as src:
        out_image, out_transform = mask(src, hull_geom, crop=True)
    out_meta = src.meta.copy()

    # save the resulting raster
    out_meta.update({"driver": "GTiff",
                     "height": out_image.shape[1],
                     "width": out_image.shape[2],
                     "transform": out_transform})

    cleaned_out_file = f'{os.path.dirname(tif_file)}/CLEANTIF_{os.path.basename(tif_file)}'

    with rasterio.open(cleaned_out_file, 'w', **out_meta) as dest:
        dest.write(out_image)

    return cleaned_out_file


# def resample_tif(tif_file, res):
#     out_file = f'{RESAMPLED_FOLDER}/{os.path.basename(tif_file)}'
#     ds = gdal.Translate(out_folders[i]+basename, f, xRes=res, yRes=res, resampleAlg="linear")
#     ds = None

def process_ams(ams_image, out_path, bands, overwrite=False):
    out_file = out_path + "TIF_" + ntpath.basename(ams_image).split(".")[0] + ".tif"
    if os.path.exists(out_file) and not overwrite:
        print('found')
        return
    if os.path.exists(out_file) and overwrite:
        os.remove(out_file)

    file = SD(ams_image, SDC.READ)

    ds = file.datasets()

    data = np.asarray(file.select('CalibratedData'), dtype=np.float64)
    lats = np.asarray(file.select('PixelLatitude'))
    longs = np.asarray(file.select('PixelLongitude'))
    flat_lat = lats.flatten()
    flat_long = longs.flatten()

    geotransform = get_geotransform(flat_lat, flat_long, FINAL_RESOLUTION)

    new_long_lat_grid = get_new_grid(flat_lat, flat_long, FINAL_RESOLUTION)

    if any([band >= len(data[0]) for band in bands]):
        return

    interp_data = interpolate_hdf(data, bands, (flat_long, flat_lat), new_long_lat_grid)

    # define output tiff
    template = gdal.Open("./data/ams_data/template.tif")
    driver = template.GetDriver()

    out_data = driver.Create(out_file, interp_data[0].shape[1], interp_data[0].shape[0], len(bands), GDT_Float64)

    write_data_out(interp_data, out_data)

    out_data.SetGeoTransform(geotransform)
    out_data.SetProjection(template.GetProjection())

    del template
    del out_data

    cleaned_out_file = crop_to_hdf(lats, longs, out_file)

    enhance(cleaned_out_file)


def extract_all_bands(hdf_files, out_folder):
    out_paths = [f'{out_folder}/BAND_{i}_' for i in range(1, 17)]
    band_combinations = [[i] for i in range(16)]

    for i, ams_image in enumerate(hdf_files):
        print("Processing image " + str(i + 1) + "/" + str(len(hdf_files)))
        for j, out_path in enumerate(out_paths):
            print("Creating ", out_path)
            process_ams(ams_image, out_path, band_combinations[j], overwrite=False)


##################################################################################################################
# This code is used to generate patches of the AMS data. This was for testing and development.
##################################################################################################################

def check_corruption(filename):
    for f in CORRUPTED_AMS_FILES:
        if f in filename:
            return True
    return False


def extract_patches(filename):
    img = dataset_utils.load_tif_image(filename, [], all_bands=True)
    patches = sklearn.feature_extraction.image.extract_patches_2d(img, (256, 256), max_patches=100)
    return patches


def determine_patch_validity(patch):
    if np.sum(patch <= 10) > 0.1 * np.sum(patch >= 0):
        return False
    return True


def split_image(filename, patch_folder):
    patches = extract_patches(filename)
    patch_num = 0
    for i in range(patches.shape[0]):
        patch = patches[i]
        if determine_patch_validity(patch):
            new_name = f'{patch_folder}/PATCH_{patch_num}_{os.path.basename(filename)}'
            tifffile.imwrite(new_name, patch)
            patch_num += 1


def generate_ams_patches(orig_folder, patch_folder):
    complete_images = glob.glob(f'{orig_folder}/*.tif')
    for img in complete_images:
        if not check_corruption(img):
            split_image(img, patch_folder)




