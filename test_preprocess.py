import unittest
import numpy as np
from src.inference.preprocess import process


class Filters(unittest.TestCase):
    def test_dimensions(self):
        self.assertEqual(process(np.zeros((720,1280,3), np.uint8)).shape, (180,320,3))

    def test_options(self):
        rgb = np.random.default_rng(22).integers(0, 256, (120,80,3), dtype=np.uint8)
        original = rgb.copy()
        results = [process(rgb, a, b) for a in (False, True) for b in (False, True)]
        self.assertEqual(len({x.tobytes() for x in results}), 4)
        np.testing.assert_array_equal(original, results[0])
        for x in results:
            self.assertEqual(x.shape, rgb.shape)
            self.assertEqual(x.dtype, np.uint8)
        self.assertFalse(np.array_equal(results[2], process(rgb, True, angle=90)))
        with self.assertRaises(ValueError):
            process(rgb, True, length=4)
