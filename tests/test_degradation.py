from __future__ import annotations

import unittest
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from detection.degradation import apply_degradation, is_supported_degradation_scenario


class DegradationScenarioTest(unittest.TestCase):
    def test_parameterized_blur_scenario_is_supported_and_changes_image(self) -> None:
        image = np.zeros((17, 17, 3), dtype=np.uint8)
        image[:, 8, :] = 255

        out = apply_degradation(image, scenario="blur_k07")

        self.assertTrue(is_supported_degradation_scenario("blur_k07"))
        self.assertEqual(out.shape, image.shape)
        self.assertGreater(int(out[:, 7, :].sum()), 0)

    def test_parameterized_fog_scenario_is_supported_and_brightens_image(self) -> None:
        image = np.full((8, 8, 3), 30, dtype=np.uint8)

        out = apply_degradation(image, scenario="fog_s050")

        self.assertTrue(is_supported_degradation_scenario("fog_s050"))
        self.assertEqual(out.shape, image.shape)
        self.assertGreater(float(out.mean()), float(image.mean()))

    def test_unknown_parameterized_scenario_is_rejected(self) -> None:
        self.assertFalse(is_supported_degradation_scenario("blur_x07"))


if __name__ == "__main__":
    unittest.main()
