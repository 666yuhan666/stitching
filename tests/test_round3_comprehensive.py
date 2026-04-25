import unittest
import subprocess
import sys
import os
import tempfile

import cv2 as cv
import numpy as np

from .context import Images, MegapixDownscaler, MegapixScaler, Stitcher, StitchingError, create_parser, main, AffineStitcher


class TestErrorHandling(unittest.TestCase):
    def test_api_empty_list(self):
        stitcher = Stitcher()
        with self.assertRaises(StitchingError) as context:
            stitcher.stitch([])
        self.assertIn("No files matched", str(context.exception))

    def test_api_single_numpy_image(self):
        stitcher = Stitcher()
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        with self.assertRaises(StitchingError) as context:
            stitcher.stitch([img])
        self.assertIn("At least 2 images", str(context.exception))

    def test_api_single_filename_image(self):
        stitcher = Stitcher()
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            temp_file = f.name
        
        try:
            img = np.zeros((100, 100, 3), dtype=np.uint8)
            cv.imwrite(temp_file, img)
            
            with self.assertRaises(StitchingError) as context:
                stitcher.stitch([temp_file])
            self.assertIn("At least 2 images", str(context.exception))
        finally:
            if os.path.exists(temp_file):
                os.unlink(temp_file)

    def test_api_wildcard_no_match(self):
        stitcher = Stitcher()
        with self.assertRaises(StitchingError) as context:
            stitcher.stitch(["non_existent_files_*.jpg"])
        self.assertIn("No files matched", str(context.exception))

    def test_api_multiple_wildcards_no_match(self):
        stitcher = Stitcher()
        with self.assertRaises(StitchingError) as context:
            stitcher.stitch(["none1*.jpg", "none2*.png"])
        self.assertIn("No files matched", str(context.exception))

    def test_api_error_message_consistency(self):
        stitcher = Stitcher()
        
        try:
            stitcher.stitch([])
        except StitchingError as e:
            api_msg = str(e)
        
        self.assertIn("No files matched", api_msg)
        self.assertNotIn("must not be", api_msg)
        self.assertNotIn("Traceback", api_msg)

    def test_affine_stitcher_error_handling(self):
        stitcher = AffineStitcher()
        with self.assertRaises(StitchingError):
            stitcher.stitch([])


class TestMaxEdgeLength(unittest.TestCase):
    def test_max_edge_length_none_default(self):
        scaler = MegapixScaler(megapix=0.6, max_edge_length=None)
        self.assertEqual(scaler.get_scale_by_edge_length((4000, 3000)), 1.0)

    def test_max_edge_length_zero(self):
        scaler = MegapixScaler(megapix=0.6, max_edge_length=0)
        self.assertEqual(scaler.get_scale_by_edge_length((4000, 3000)), 1.0)

    def test_max_edge_length_negative(self):
        scaler = MegapixScaler(megapix=0.6, max_edge_length=-100)
        self.assertEqual(scaler.get_scale_by_edge_length((4000, 3000)), 1.0)

    def test_max_edge_length_larger_than_image(self):
        scaler = MegapixScaler(megapix=0.6, max_edge_length=5000)
        self.assertEqual(scaler.get_scale_by_edge_length((4000, 3000)), 1.0)

    def test_max_edge_length_exact_match(self):
        scaler = MegapixScaler(megapix=0.6, max_edge_length=4000)
        self.assertEqual(scaler.get_scale_by_edge_length((4000, 3000)), 1.0)

    def test_max_edge_length_portrait_image(self):
        scaler = MegapixScaler(megapix=0.6, max_edge_length=1000)
        self.assertAlmostEqual(scaler.get_scale_by_edge_length((2000, 4000)), 0.25)

    def test_max_edge_length_vs_megapix_smaller_megapix_wins(self):
        img_size = (4000, 3000)
        
        scaler = MegapixScaler(megapix=0.1, max_edge_length=3000)
        scaler.set_scale_by_img_size(img_size)
        
        expected_megapix_scale = np.sqrt(0.1 * 1e6 / (4000 * 3000))
        self.assertAlmostEqual(scaler.scale, expected_megapix_scale)

    def test_max_edge_length_vs_megapix_smaller_edge_wins(self):
        img_size = (4000, 3000)
        
        scaler = MegapixScaler(megapix=100, max_edge_length=2000)
        scaler.set_scale_by_img_size(img_size)
        
        self.assertAlmostEqual(scaler.scale, 0.5)

    def test_images_with_max_edge_length_uses_megapix_downscaler(self):
        img1 = np.zeros((3000, 4000, 3), dtype=np.uint8)
        img2 = np.zeros((3000, 4000, 3), dtype=np.uint8)
        
        images = Images.of([img1, img2], max_edge_length=2000)
        
        self.assertIsInstance(images._scalers["MEDIUM"], MegapixDownscaler)
        self.assertEqual(images._scalers["MEDIUM"].max_edge_length, 2000)


class TestDefaultCompatibility(unittest.TestCase):
    def test_stitcher_defaults_unchanged(self):
        stitcher = Stitcher()
        
        self.assertIsNone(stitcher.max_edge_length)
        self.assertEqual(stitcher.medium_megapix, 0.6)
        self.assertEqual(stitcher.low_megapix, 0.1)
        self.assertEqual(stitcher.final_megapix, -1)

    def test_images_default_max_edge_length_none(self):
        img1 = np.zeros((100, 200, 3), dtype=np.uint8)
        img2 = np.zeros((100, 200, 3), dtype=np.uint8)
        
        images = Images.of([img1, img2])
        
        for key in ["MEDIUM", "LOW", "FINAL"]:
            self.assertIsNone(images._scalers[key].max_edge_length)

    def test_megapix_scaler_default_no_max_edge(self):
        scaler = MegapixScaler(megapix=0.6)
        
        self.assertIsNone(scaler.max_edge_length)
        self.assertEqual(scaler.get_scale_by_edge_length((4000, 3000)), 1.0)

    def test_cli_parser_default_max_edge_length_none(self):
        parser = create_parser()
        args = parser.parse_args(["img1.jpg", "img2.jpg"])
        
        self.assertIsNone(args.max_edge_length)

    def test_backward_compatible_without_max_edge_length(self):
        scaler1 = MegapixScaler(megapix=0.6)
        scaler2 = MegapixScaler(megapix=0.6, max_edge_length=None)
        
        img_size = (4000, 3000)
        scaler1.set_scale_by_img_size(img_size)
        scaler2.set_scale_by_img_size(img_size)
        
        self.assertAlmostEqual(scaler1.scale, scaler2.scale)


class TestMaxEdgeLengthCLI(unittest.TestCase):
    def test_cli_parser_accepts_max_edge_length(self):
        parser = create_parser()
        args = parser.parse_args(["img1.jpg", "img2.jpg", "--max_edge_length", "2000"])
        
        self.assertEqual(args.max_edge_length, 2000)

    def test_cli_parser_max_edge_length_as_integer(self):
        parser = create_parser()
        args = parser.parse_args(["a.jpg", "b.jpg", "--max_edge_length", "1500"])
        
        self.assertEqual(args.max_edge_length, 1500)
        self.assertIsInstance(args.max_edge_length, int)


def start_test():
    unittest.main()


if __name__ == "__main__":
    start_test()
