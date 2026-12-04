"""Regression controls for asymmetric donor choices and unavailable correspondences."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from stereo_fusion import fuse


class TwoViewFusion(unittest.TestCase):
    def setUp(self):
        self.clean = np.full((96, 120, 3), (221, 231, 243), np.uint8)
        self.dirty = self.clean.copy()
        cv2.circle(self.dirty, (50, 44), 14, (110, 124, 136), 3)
        self.valid = np.ones(self.clean.shape[:2], bool)

    def test_right_ring_stays_out_of_clean_left(self):
        out, weight = fuse(self.clean, self.dirty, self.valid)
        np.testing.assert_array_equal(out, self.clean)
        self.assertFalse(weight.any())

    def test_left_ring_receives_right_background(self):
        out, weight = fuse(self.dirty, self.clean, self.valid)
        self.assertLess(np.abs(out.astype(float)-self.clean).sum(),
                        np.abs(self.dirty.astype(float)-self.clean).sum())
        self.assertGreater(weight.max(), 0)
        self.assertTrue(np.all((0 <= weight) & (weight <= 1)))

    def test_no_correspondence_keeps_input(self):
        out, weight = fuse(self.dirty, self.clean, ~self.valid)
        np.testing.assert_array_equal(out, self.dirty)
        self.assertFalse(weight.any())


if __name__ == "__main__":
    unittest.main()
