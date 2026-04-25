import unittest

import numpy as np

from .context import Images, MegapixDownscaler, MegapixScaler, Stitcher, create_parser


class TestMaxEdgeLength(unittest.TestCase):
    def test_megapix_scaler_get_scale_by_edge_length(self):
        scaler = MegapixScaler(megapix=0.6, max_edge_length=1000)
        
        self.assertEqual(scaler.get_scale_by_edge_length((500, 600)), 1.0)
        self.assertAlmostEqual(scaler.get_scale_by_edge_length((1000, 2000)), 0.5)
        self.assertAlmostEqual(scaler.get_scale_by_edge_length((2000, 1000)), 0.5)
        self.assertAlmostEqual(scaler.get_scale_by_edge_length((1500, 1500)), 1000.0 / 1500.0)

    def test_megapix_scaler_get_scale_by_edge_length_none(self):
        scaler = MegapixScaler(megapix=0.6, max_edge_length=None)
        self.assertEqual(scaler.get_scale_by_edge_length((1000, 2000)), 1.0)
        
        scaler2 = MegapixScaler(megapix=0.6, max_edge_length=0)
        self.assertEqual(scaler2.get_scale_by_edge_length((1000, 2000)), 1.0)
        
        scaler3 = MegapixScaler(megapix=0.6, max_edge_length=-1)
        self.assertEqual(scaler3.get_scale_by_edge_length((1000, 2000)), 1.0)

    def test_megapix_scaler_set_scale_by_img_size(self):
        img_size = (4000, 3000)
        
        scaler1 = MegapixScaler(megapix=0.6, max_edge_length=None)
        scaler1.set_scale_by_img_size(img_size)
        expected_megapix_scale = np.sqrt(0.6 * 1e6 / (4000 * 3000))
        self.assertAlmostEqual(scaler1.scale, expected_megapix_scale)
        
        scaler2 = MegapixScaler(megapix=100, max_edge_length=1000)
        scaler2.set_scale_by_img_size(img_size)
        expected_edge_scale = 1000.0 / 4000.0
        self.assertAlmostEqual(scaler2.scale, expected_edge_scale)
        
        scaler3 = MegapixScaler(megapix=0.01, max_edge_length=2000)
        scaler3.set_scale_by_img_size(img_size)
        expected_megapix_scale2 = np.sqrt(0.01 * 1e6 / (4000 * 3000))
        self.assertAlmostEqual(scaler3.scale, expected_megapix_scale2)

    def test_megapix_downscaler_with_max_edge_length(self):
        scaler = MegapixDownscaler(megapix=100, max_edge_length=2000)
        
        scaler.set_scale_by_img_size((4000, 3000))
        self.assertAlmostEqual(scaler.scale, 0.5)
        
        scaler2 = MegapixDownscaler(megapix=100, max_edge_length=5000)
        scaler2.set_scale_by_img_size((4000, 3000))
        self.assertEqual(scaler2.scale, 1.0)

    def test_images_with_max_edge_length(self):
        img1 = np.zeros((3000, 4000, 3), dtype=np.uint8)
        img2 = np.zeros((3000, 4000, 3), dtype=np.uint8)
        
        images = Images.of([img1, img2], max_edge_length=1000)
        
        self.assertEqual(images._scalers["MEDIUM"].max_edge_length, 1000)
        self.assertEqual(images._scalers["LOW"].max_edge_length, 1000)
        self.assertEqual(images._scalers["FINAL"].max_edge_length, 1000)

    def test_images_default_max_edge_length_none(self):
        img1 = np.zeros((100, 200, 3), dtype=np.uint8)
        img2 = np.zeros((100, 200, 3), dtype=np.uint8)
        
        images = Images.of([img1, img2])
        
        self.assertIsNone(images._scalers["MEDIUM"].max_edge_length)
        self.assertIsNone(images._scalers["LOW"].max_edge_length)
        self.assertIsNone(images._scalers["FINAL"].max_edge_length)

    def test_stitcher_default_max_edge_length_none(self):
        stitcher = Stitcher()
        self.assertIsNone(stitcher.max_edge_length)

    def test_stitcher_with_max_edge_length(self):
        stitcher = Stitcher(max_edge_length=2000)
        self.assertEqual(stitcher.max_edge_length, 2000)

    def test_cli_parser_max_edge_length(self):
        parser = create_parser()
        
        args = parser.parse_args(["img1.jpg", "img2.jpg", "--max_edge_length", "2000"])
        self.assertEqual(args.max_edge_length, 2000)
        
        args2 = parser.parse_args(["img1.jpg", "img2.jpg"])
        self.assertIsNone(args2.max_edge_length)


def start_test():
    unittest.main()


if __name__ == "__main__":
    start_test()
