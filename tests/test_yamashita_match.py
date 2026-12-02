"""Small numerical controls for stereo sign, visibility, and invalid pixels."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from yamashita_match import _background, restore_left


class StereoControls(unittest.TestCase):
    def test_two_planes_and_donor(self):
        rng = np.random.default_rng(5)
        h, w, background_d, glass_d = 160, 220, 4, 43
        world = rng.integers(0, 256, (h, w + background_d, 3), dtype=np.uint8)
        clean_left = world[:, :w]
        left, right = clean_left.copy(), world[:, background_d:].copy()
        glass = rng.integers(0, 256, (29, 26, 3), dtype=np.uint8)
        left[60:89, 125:151] = glass
        right[60:89, 125-glass_d:151-glass_d] = glass
        res = restore_left(left, right, glass_d, max_disparity=55)

        for name in ("d_left", "d_right"):
            self.assertTrue((res[name][15:45, 80:140] == background_d).all())
            self.assertTrue((res[name][:5] == -1).all())
            self.assertTrue((res[name][:, :5] == -1).all())
        interior = np.s_[65:84, 130:146]
        self.assertTrue(res["detected_left"][interior].all())
        self.assertTrue((res["d_left"][interior] == glass_d).all())
        np.testing.assert_allclose(res["d_background"][interior], background_d, atol=0.01)
        expected_x = np.broadcast_to(np.arange(130, 146) - background_d, (19, 16))
        np.testing.assert_allclose(res["donor_x"][interior], expected_x, atol=0.01)
        np.testing.assert_array_equal(res["output"][interior], clean_left[interior])

    def test_flat_images_have_no_correspondences(self):
        flat = np.full((24, 24, 3), 75, dtype=np.uint8)
        res = restore_left(flat, flat, glass_disparity=18, max_disparity=20)
        self.assertTrue((res["d_left"] == -1).all())
        self.assertFalse(res["replaced"].any())
        self.assertTrue(np.isnan(res["donor_x"]).all())
        np.testing.assert_array_equal(res["output"], flat)

    def test_inpainting_obeys_constant_exterior(self):
        field = np.full((20, 30), 7, dtype=np.int16)
        mask = np.zeros(field.shape, dtype=bool)
        mask[5:15, 7:20] = True
        field[mask] = 35
        np.testing.assert_array_equal(_background(field, np.ones_like(mask), mask), 7)


if __name__ == "__main__":
    unittest.main()
