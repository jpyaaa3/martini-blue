"""Cross-check deterministic material support and legacy water input bytes."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from road_materials import soil

class MaterialControls(unittest.TestCase):
    def test_frozen_coverage_and_independent_eyes(self):
        clean=np.random.default_rng(4).integers(0,256,(240,420,3),dtype=np.uint8)
        for name in ("mud","grime","insect","water"):
            for pct in (5,15):
                with self.subTest(name=name,pct=pct):
                    a,mask,info=soil(clean,"check",name,pct,"L")
                    b,other,right=soil(clean,"check",name,pct,"R")
                    self.assertLessEqual(abs(mask.mean()-pct/100),.01)
                    np.testing.assert_array_equal(a[~mask],clean[~mask])
                    self.assertNotEqual(info["seed"],right["seed"])
                    self.assertFalse(np.array_equal(mask,other))
                    again,_,_=soil(clean,"check",name,pct,"L")
                    np.testing.assert_array_equal(a,again)

if __name__=="__main__":
    unittest.main()
