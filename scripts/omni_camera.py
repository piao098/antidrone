"""Minimal Kalibr/aslam omni+radtan camera model for MMAUD."""

from __future__ import annotations

import ast
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class OmniCamera:
    xi: float
    fu: float
    fv: float
    cu: float
    cv: float
    k1: float
    k2: float
    p1: float
    p2: float
    width: int
    height: int
    rostopic: str
    source_path: str
    source_sha256: str

    @classmethod
    def from_kalibr_yaml(cls, path: str | Path) -> "OmniCamera":
        source = Path(path)
        values: dict[str, object] = {}
        for raw in source.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.endswith(":"):
                continue
            key, value = line.split(":", 1)
            value = value.strip()
            values[key] = ast.literal_eval(value) if value.startswith("[") else value
        if values.get("camera_model") != "omni":
            raise ValueError(f"unsupported camera model in {source}")
        if values.get("distortion_model") != "radtan":
            raise ValueError(f"unsupported distortion model in {source}")
        intrinsics = values.get("intrinsics")
        distortion = values.get("distortion_coeffs")
        resolution = values.get("resolution")
        if not (isinstance(intrinsics, list) and len(intrinsics) == 5):
            raise ValueError(f"invalid omni intrinsics in {source}")
        if not (isinstance(distortion, list) and len(distortion) == 4):
            raise ValueError(f"invalid radtan coefficients in {source}")
        if not (isinstance(resolution, list) and len(resolution) == 2):
            raise ValueError(f"invalid resolution in {source}")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        return cls(
            *map(float, intrinsics), *map(float, distortion),
            int(resolution[0]), int(resolution[1]),
            str(values.get("rostopic", "")), str(source), digest,
        )

    def _distort(self, xy: np.ndarray) -> np.ndarray:
        x, y = np.asarray(xy, dtype=np.float64)
        r2 = x * x + y * y
        radial = 1.0 + self.k1 * r2 + self.k2 * r2 * r2
        return np.array([
            x * radial + 2.0 * self.p1 * x * y + self.p2 * (r2 + 2.0 * x * x),
            y * radial + self.p1 * (r2 + 2.0 * y * y) + 2.0 * self.p2 * x * y,
        ])

    def _undistort(self, distorted: np.ndarray, iterations: int = 20) -> np.ndarray:
        target = np.asarray(distorted, dtype=np.float64)
        x, y = target.copy()
        for _ in range(iterations):
            r2 = x * x + y * y
            radial = 1.0 + self.k1 * r2 + self.k2 * r2 * r2
            drdx = 2.0 * self.k1 * x + 4.0 * self.k2 * x * r2
            drdy = 2.0 * self.k1 * y + 4.0 * self.k2 * y * r2
            residual = np.array([
                x * radial + 2.0 * self.p1 * x * y
                + self.p2 * (r2 + 2.0 * x * x) - target[0],
                y * radial + self.p1 * (r2 + 2.0 * y * y)
                + 2.0 * self.p2 * x * y - target[1],
            ])
            jacobian = np.array([
                [radial + x * drdx + 2.0 * self.p1 * y + 6.0 * self.p2 * x,
                 x * drdy + 2.0 * self.p1 * x + 2.0 * self.p2 * y],
                [y * drdx + 2.0 * self.p1 * x + 2.0 * self.p2 * y,
                 radial + y * drdy + 6.0 * self.p1 * y + 2.0 * self.p2 * x],
            ])
            step = np.linalg.solve(jacobian, residual)
            x -= step[0]
            y -= step[1]
            if float(np.linalg.norm(step, ord=np.inf)) < 1e-13:
                break
        result = np.array([x, y])
        if float(np.linalg.norm(self._distort(result) - target, ord=np.inf)) > 1e-9:
            raise ValueError("radtan inverse did not converge")
        return result

    def pixel_to_bearing(self, pixel: list[float] | np.ndarray) -> np.ndarray | None:
        u, v = np.asarray(pixel, dtype=np.float64)
        distorted = np.array([(u - self.cu) / self.fu, (v - self.cv) / self.fv])
        x, y = self._undistort(distorted)
        rho2 = x * x + y * y
        radicand = 1.0 + (1.0 - self.xi * self.xi) * rho2
        if radicand < -1e-12:
            return None
        lam = (self.xi + math.sqrt(max(0.0, radicand))) / (1.0 + rho2)
        bearing = np.array([lam * x, lam * y, lam - self.xi])
        norm = float(np.linalg.norm(bearing))
        return bearing / norm if norm > 0.0 else None

    def bearing_to_pixel(self, bearing: list[float] | np.ndarray) -> np.ndarray | None:
        ray = np.asarray(bearing, dtype=np.float64)
        norm = float(np.linalg.norm(ray))
        if norm == 0.0:
            return None
        x, y, z = ray / norm
        denominator = z + self.xi
        if denominator <= 0.0:
            return None
        distorted = self._distort(np.array([x / denominator, y / denominator]))
        return np.array([self.fu * distorted[0] + self.cu,
                         self.fv * distorted[1] + self.cv])

    def bearing_jacobian(self, pixel: list[float] | np.ndarray,
                         epsilon: float = 0.25) -> np.ndarray | None:
        center = np.asarray(pixel, dtype=np.float64)
        columns = []
        for axis in range(2):
            delta = np.zeros(2)
            delta[axis] = epsilon
            positive = self.pixel_to_bearing(center + delta)
            negative = self.pixel_to_bearing(center - delta)
            if positive is None or negative is None:
                return None
            columns.append((positive - negative) / (2.0 * epsilon))
        return np.column_stack(columns)


def bearing_angles_deg(bearing: np.ndarray) -> list[float]:
    x, y, z = bearing
    azimuth_right = math.degrees(math.atan2(x, z))
    elevation_down = math.degrees(math.atan2(y, math.hypot(x, z)))
    return [azimuth_right, elevation_down]
