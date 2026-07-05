import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from svd_compression import compress_array, quality_metrics, read_ppm, write_ppm


class SVDTests(unittest.TestCase):
    def test_full_rank_reconstruction(self):
        image = np.arange(64, dtype=np.uint8).reshape(8, 8)
        reconstructed = compress_array(image, 8)
        self.assertLessEqual(quality_metrics(image, reconstructed)["mse"], 1.0)

    def test_rgb_shape(self):
        image = np.ones((10, 8, 3), dtype=np.uint8) * 127
        self.assertEqual(compress_array(image, 2).shape, image.shape)

    def test_ppm_round_trip(self):
        image = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.ppm"
            write_ppm(path, image)
            self.assertTrue(np.array_equal(read_ppm(path), image))


if __name__ == "__main__":
    unittest.main()
