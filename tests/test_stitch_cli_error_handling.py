#!/usr/bin/env python3
"""
Test CLI error handling for insufficient input or wildcard no match
"""
import subprocess
import sys
import os
import tempfile


def test_wildcard_no_match():
    """Test that wildcard not matching files gives clear error"""
    cmd = [sys.executable, "-m", "stitching.cli.stitch", "non_existent_files*.jpg"]
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(__file__)))
    
    assert result.returncode != 0, "Should return non-zero exit code"
    assert "No files matched" in result.stderr, "Should show 'No files matched' error"
    assert "Error:" in result.stderr, "Should show error prefix"


def test_insufficient_images():
    """Test that single image input gives clear error"""
    # Create a temporary test image
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        temp_file = f.name
    
    try:
        # Create a simple black image
        import cv2 as cv
        import numpy as np
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        cv.imwrite(temp_file, img)
        
        cmd = [sys.executable, "-m", "stitching.cli.stitch", temp_file]
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(__file__)))
        
        assert result.returncode != 0, "Should return non-zero exit code"
        assert "At least 2 images" in result.stderr, "Should show 'At least 2 images' error"
        assert "Error:" in result.stderr, "Should show error prefix"
    finally:
        if os.path.exists(temp_file):
            os.unlink(temp_file)


if __name__ == "__main__":
    test_wildcard_no_match()
    test_insufficient_images()
    print("All tests passed!")
