"""Schistosomiasis model tests."""
import os
import shutil
import tempfile
import unittest

import numpy
import pandas
import pygeoprocessing
from osgeo import gdal
from osgeo import ogr
from osgeo import osr
from shapely import Polygon


gdal.UseExceptions()

# FLOAT32_NODATA is used as a "custom" nodata vs PGP_FLOAT32_NODATA is
# pygeoprocessing's default nodata for a float32 raster and is used in the
# model beginning at the step where delta ndvi is calculated
FLOAT32_NODATA = float(numpy.finfo(numpy.float32).min)
PGP_FLOAT32_NODATA = pygeoprocessing.choose_nodata(numpy.float32)
ORIGIN_X = 461251
ORIGIN_Y = 4923445

def make_simple_vector(path_to_shp, fields={"id": ogr.OFTReal},
                       attribute_list=[{"id": 0}], epsg=26910,
                       # this polygon fits within middle pixel of raster
                       shapely_geometry_list=[
                        Polygon([(ORIGIN_X, ORIGIN_Y-254),
                                (ORIGIN_X+300, ORIGIN_Y-254),
                                (ORIGIN_X+300, ORIGIN_Y-100),
                                (ORIGIN_X, ORIGIN_Y-100),
                                (ORIGIN_X, ORIGIN_Y-254)])]):
    """
    Generate shapefile with one rectangular polygon.

    This shapefile covers just over 1/2 of a pixel in the default raster
    created via ``make_raster_from_array``. This is to allow for the smallest
    possible raster to be used in testing, so that when the AOI is buffered
    by ``search_radius``, the area of analysis becomes just 3x3 pixels.

    Args:
        path_to_shp (str): path to target shapefile
        fields (dict): dictionary with attribute: datatype key/value pairs
        attribute_list (list): list of attribute: value dictionaries 
        epsg (int): EPSG code
        shapely_geometry_list (list): list of shapely geometry elements. For
            polygons, order of elements in list is:
            (xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax), (xmin, ymin)
            Note: list length must equal length of values in attribute_list dicts.

    Returns:
        None.
    """

    srs = osr.SpatialReference()
    srs.ImportFromEPSG(epsg)
    projection_wkt = srs.ExportToWkt()

    pygeoprocessing.shapely_geometry_to_vector(shapely_geometry_list,
                                               path_to_shp, projection_wkt,
                                               "ESRI Shapefile", fields,
                                               attribute_list)


def make_raster_from_array(base_raster_path, array):
    """Create a raster on designated path with array values.

    Args:
        base_raster_path (str): the raster path for making the new raster.

    Returns:
        None.
    """
    # UTM Zone 10N
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(26910)
    projection_wkt = srs.ExportToWkt()

    pixel_size = (100, -100)
    no_data = FLOAT32_NODATA

    pygeoprocessing.numpy_array_to_raster(
        array.astype(numpy.float32), no_data, pixel_size,
        (ORIGIN_X, ORIGIN_Y), projection_wkt, base_raster_path)


def make_synthetic_data_and_params(workspace_dir, model_option):
    """Make all data needed to run UMH model.

    Args:
        workspace_dir (str): path to workspace directory
        model_option (int): Which model option to create input data for,
            either 'lulc' or 'ndvi'

    """

    # make synthetic input data
    baseline_prevalence_path = os.path.join(
        workspace_dir, "baseline_prevalence.shp")
    fields = {"id": ogr.OFTReal, "risk_rate": ogr.OFTReal}
    attribute_list = [{"id": 0, "risk_rate": 10}]
    make_simple_vector(baseline_prevalence_path, fields, attribute_list,
                       shapely_geometry_list=[
                           Polygon([(ORIGIN_X, ORIGIN_Y-250),
                                    (ORIGIN_X+250, ORIGIN_Y-250),
                                    (ORIGIN_X+250, ORIGIN_Y),
                                    (ORIGIN_X, ORIGIN_Y),
                                    (ORIGIN_X, ORIGIN_Y-250)])])

    # make pop a different shape than ndvi to test if resampled correctly
    pop_array = numpy.array(
        [[12, 22, 10], [20, 30, 80], [90, 14, 14],
         [16, 17, 30], [16, 17, 30]])
    pop_path = os.path.join(workspace_dir, "population.tif")
    make_raster_from_array(pop_path, pop_array)

    aoi_path = os.path.join(workspace_dir, "aoi.shp")
    make_simple_vector(aoi_path)

    ndvi_base_array = numpy.array(
        [[.1, .2, .35], [.5, .6, .7],
         [.8, .9, .10], [.11, .12, FLOAT32_NODATA]])
    ndvi_base_path = os.path.join(workspace_dir, "ndvi_base.tif")
    make_raster_from_array(ndvi_base_path, ndvi_base_array)

    args = {
        'aoi_path': aoi_path,
        'baseline_prevalence_vector': baseline_prevalence_path,
        'effect_size': 0.94,
        'health_cost_rate': None,
        'ndvi_base': ndvi_base_path,
        'population_raster': pop_path,
        'results_suffix': 'test1',
        'search_radius': 100, # 1 pixel
        'workspace_dir': workspace_dir,
    }

    if model_option == 'lulc':
        args['model_option'] = 'lulc'
        # make lulc arrays
        lulc_base_array = numpy.array(
            [[FLOAT32_NODATA, 2, 3], [1, 2, 2], [2, 1, 2], [1, 3, 1]])
        lulc_base_path = os.path.join(workspace_dir, "lulc_base.tif")
        make_raster_from_array(lulc_base_path, lulc_base_array)
        args['lulc_base'] = lulc_base_path

        lulc_alt_array = numpy.array(
            [[2, 2, 2], [1, 2, 1], [1, 2, 4], [1, 2, 3]])
        lulc_alt_path = os.path.join(workspace_dir, "lulc_alt.tif")
        make_raster_from_array(lulc_alt_path, lulc_alt_array)
        args['lulc_alt'] = lulc_alt_path

        # make attribute table
        lulc_attr_table = pandas.DataFrame({"lucode": [1, 2, 3, 4],
                                            "ndvi": [.1, .2, .35, .8],
                                            "exclude": [0, 0, 1, 1]})
        lulc_attr_path = os.path.join(workspace_dir, "lulc_attr_table.csv")
        lulc_attr_table.to_csv(lulc_attr_path)
        args['lulc_attr_csv'] = lulc_attr_path

    elif model_option == 'ndvi':
        args['model_option'] = 'ndvi'
        ndvi_alt_array = numpy.array(
            [[.12, .22, .1], [.2, .3, .8], [.9, .14, .14], [.16, .17, .3]])
        ndvi_alt_path = os.path.join(workspace_dir, "ndvi_alt.tif")
        make_raster_from_array(ndvi_alt_path, ndvi_alt_array)
        args['ndvi_alt'] = ndvi_alt_path

    else:
        raise ValueError("model_option must be 'lulc' or 'ndvi'")

    return args


class SchistosomiasisTests(unittest.TestCase):
    """Regression tests for Schistosomiasis model."""

    def setUp(self):
        """Initialize SchistosomiasisRRegression tests."""
        self.workspace_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Clean up remaining files."""
        shutil.rmtree(self.workspace_dir)

    @staticmethod
    def generate_base_args(workspace_dir):
        """Generate a base sample args dict for Schistosomiasis."""
        args = {
        }
        return args

    def test_generic_scurve_function(self):
        """Schistosomiasis test for the generic scurve function."""
        from invest_schistosomiasis import schistosomiasis

        nodata = -11

        test_array = numpy.array(
            [[-1.0, 0.0, 1.0],
             [2.0, 3.0, 5.0],
             [10.0, 20.0, 30.0],
             [nodata, nodata, nodata]], dtype=numpy.float32)

        srs = osr.SpatialReference()
        srs.ImportFromEPSG(26910)  # NAD83 / UTM zone 11N
        srs_wkt = srs.ExportToWkt()
        origin = (463250, 4929700)
        pixel_size = (30, -30)

        test_raster_path = os.path.join(self.workspace_dir, 'test_array.tif')
        pygeoprocessing.numpy_array_to_raster(
            test_array, nodata, pixel_size, origin, srs_wkt,
            test_raster_path)

        target_scurve_path = os.path.join(self.workspace_dir, 'scurve.tif')
        schistosomiasis._scurve_op(test_raster_path, target_scurve_path, xin=0,
                                   xfin=25, k=10)

        scurve_result = pygeoprocessing.raster_to_numpy_array(target_scurve_path)
        nodata = float(numpy.finfo(numpy.float32).max)
        
        expected_scurve = numpy.array(
            [[1.0, 1.0, 0.99669683],
             [0.99180919, 0.98460549, 0.95871431],
             [0.73419338, 0.041285682, 5.7022604e-9],
             [FLOAT32_NODATA, FLOAT32_NODATA, FLOAT32_NODATA]], dtype=numpy.float32)

        numpy.testing.assert_allclose(
                scurve_result, expected_scurve, rtol=1e-6)
    
    def test_default_pop_density_function(self):
        """Schistosomiasis test the default pop density function."""
        from invest_schistosomiasis import schistosomiasis

        nodata = -11

        test_array = numpy.array(
            [[-1.0, 0.0, 1.0],
             [2.0, 3.0, 5.0],
             [10.0, 20.0, 30.0],
             [nodata, nodata, nodata]], dtype=numpy.float32)

        srs = osr.SpatialReference()
        srs.ImportFromEPSG(26910)  # NAD83 / UTM zone 11N
        srs_wkt = srs.ExportToWkt()
        origin = (463250, 4929700)
        pixel_size = (30, -30)

        pop_density_path = os.path.join(self.workspace_dir, 'pop_density.tif')
        pygeoprocessing.numpy_array_to_raster(
            test_array, nodata, pixel_size, origin, srs_wkt,
            pop_density_path)

        target_pop_risk_path = os.path.join(self.workspace_dir, 'pop_risk.tif')
        rural_population_max = 5
        urbanization_population_max = 25
        schistosomiasis._population_curve_people_per_sqkm(
            pop_density_path, target_pop_risk_path, rural_population_max,
            urbanization_population_max)

        scurve_result = pygeoprocessing.raster_to_numpy_array(target_pop_risk_path)
        nodata = float(numpy.finfo(numpy.float32).max)
        
        expected_scurve = numpy.array(
            [[0.0, 0.0, 0.0],
             [0.4, 0.6, 1.0],
             [0.9298963, 0.070103705, 5.7022604e-9],
             [255.0, 255.0, 255.0]], dtype=numpy.float32)

        numpy.testing.assert_allclose(
                scurve_result, expected_scurve, rtol=1e-6)
