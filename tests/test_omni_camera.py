from pathlib import Path
import sys
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "scripts" if (ROOT / "scripts").is_dir() else ROOT / "src"
sys.path.insert(0, str(CODE_DIR))

from omni_camera import OmniCamera  # noqa: E402


class OmniCameraTest(unittest.TestCase):
    def test_calibration_and_round_trip(self) -> None:
        for side in ("left", "right"):
            camera = OmniCamera.from_kalibr_yaml(
                ROOT / "calibration" / "mmaud" / f"{side}.yaml")
            self.assertEqual((camera.width, camera.height), (1280, 960))
            for pixel in ([camera.cu, camera.cv], [640.0, 480.0],
                          [420.0, 360.0], [820.0, 600.0]):
                bearing = camera.pixel_to_bearing(pixel)
                self.assertIsNotNone(bearing)
                assert bearing is not None
                self.assertLess(abs(np.linalg.norm(bearing) - 1.0), 1e-12)
                recovered = camera.bearing_to_pixel(bearing)
                self.assertIsNotNone(recovered)
                assert recovered is not None
                self.assertLess(np.max(np.abs(recovered - pixel)), 1e-7)

    def test_optical_center_points_forward(self) -> None:
        camera = OmniCamera.from_kalibr_yaml(
            ROOT / "calibration" / "mmaud" / "left.yaml")
        bearing = camera.pixel_to_bearing([camera.cu, camera.cv])
        self.assertIsNotNone(bearing)
        assert bearing is not None
        self.assertLess(np.max(np.abs(bearing - [0.0, 0.0, 1.0])), 1e-12)


if __name__ == "__main__":
    unittest.main()
