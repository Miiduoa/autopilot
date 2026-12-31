"""Offline camera motion for KITTI Tracking (default sequences 0015 and 0019).

The same OXTS unit supplies both position and velocity. Comparing the two
estimates measures sensitivity, not accuracy against independent ground truth.
"""
import argparse
from collections.abc import Iterable
import csv
from dataclasses import dataclass
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from openpilot.tools.corolla_sil import kitti_labels
from openpilot.tools.corolla_sil.pedestrian_eval import verified

OXTS_SHA = "0b93e47a01d9479b7aeffcad50c0a08566f723119b6dfb7a11da3466acaf02de"
DEFAULT = (15, 19)
DT = .1  # nominal rate, tracking archives omit original capture timestamps


def _rigid(matrices: np.ndarray) -> None:
  rotation = matrices[..., :3, :3]
  if (not np.isfinite(matrices).all() or np.any(matrices[..., 3, :] != [0., 0., 0., 1.]) or
      not np.allclose(rotation.swapaxes(-1, -2) @ rotation, np.eye(3), atol=1e-5, rtol=0.) or np.any(np.linalg.det(rotation) < 0.)):
    raise ValueError("Expected finite, right-handed rigid transforms")


@dataclass(frozen=True)
class Motion:
  """Rectified camera 0 to east/north/up, with the initial IMU location as origin."""
  gps: np.ndarray
  integrated: np.ndarray
  speed: np.ndarray  # horizontal magnitude in m/s
  posacc: np.ndarray  # OXTS accuracy fields in m and m/s
  velacc: np.ndarray

  def __post_init__(self):
    n = self.speed.size
    for values in (self.speed, self.posacc, self.velacc):
      if not n or values.shape != (n,) or not np.isfinite(values).all() or np.any(values < 0.):
        raise ValueError("Expected nonnegative speed and accuracy vectors")
    for poses in (self.gps, self.integrated):
      if poses.shape != (n, 4, 4):
        raise ValueError("Expected one 4x4 matrix per frame")
      _rigid(poses)


def _calibration(text: str) -> np.ndarray:
  """IMU to rectified reference camera. P2 is for pixel projection only."""
  lines = [line.split() for line in text.splitlines() if line.strip()]
  result = np.eye(4)
  for key, columns in (("R_rect", 3), ("Tr_velo_cam", 4), ("Tr_imu_velo", 4)):
    rows = [line[1:] for line in lines if line[0].rstrip(":") == key]
    if len(rows) != 1 or len(rows[0]) != 3 * columns:
      raise ValueError(f"Invalid or missing calibration field {key}")
    factor = np.eye(4)
    factor[:3, :columns] = np.array(rows[0], dtype=float).reshape(3, columns)
    _rigid(factor)
    result = result @ factor
  return result


def _motion(data: np.ndarray, calibration: np.ndarray) -> Motion:
  if (data.ndim != 2 or not len(data) or data.shape[1] != 30 or not np.isfinite(data).all() or
      np.any(np.abs(data[:, 0]) >= 90.) or np.any(np.abs(data[:, 1]) > 180.) or
      np.any(np.abs(data[:, 3:6]) > [np.pi, np.pi / 2., np.pi]) or np.any(data[:, 23:25] < 0.)):
    raise ValueError("Invalid OXTS measurements")
  if calibration.shape != (4, 4):
    raise ValueError("Expected a 4x4 calibration")
  _rigid(calibration)
  camera_to_imu = np.linalg.inv(calibration)

  # KITTI raw devkit convertOxtsToPose: scaled Mercator and Rz(yaw) Ry(pitch) Rx(roll).
  # Keep world axes east, north, up rather than rotating them to the first IMU.
  lat, lon = np.deg2rad(data[:, :2]).T
  radius = 6378137. * np.cos(lat[0])
  xyz = np.column_stack((radius * lon, radius * np.log(np.tan(np.pi / 4. + lat / 2.)), data[:, 2]))
  world = np.broadcast_to(np.eye(4), (len(data), 4, 4)).copy()
  world[:, :3, 3] = xyz - xyz[0]
  for i, angles in enumerate(data[:, 3:6]):
    sx, sy, sz = np.sin(angles)
    cx, cy, cz = np.cos(angles)
    rx = np.array([[1., 0., 0.], [0., cx, -sx], [0., sx, cx]])
    ry = np.array([[cy, 0., sy], [0., 1., 0.], [-sy, 0., cy]])
    rz = np.array([[cz, -sz, 0.], [sz, cz, 0.], [0., 0., 1.]])
    world[i, :3, :3] = rz @ ry @ rx
  gps = world @ camera_to_imu

  # Only replace the horizontal displacement. At t this uses velocities through t.
  east_north = data[:, [7, 6]]
  world[1:, :2, 3] = np.cumsum((east_north[1:] + east_north[:-1]) * (DT / 2.), axis=0)
  return Motion(gps, world @ camera_to_imu, np.linalg.norm(east_north, axis=1), data[:, 23], data[:, 24])


def load(directory: Path, keys: Iterable[int] = DEFAULT) -> dict[int, Motion]:
  selection = tuple(keys)
  if (not selection or any(isinstance(k, bool) or not isinstance(k, int | np.integer) or not 0 <= k < len(kitti_labels._EXPECTED) for k in selection)
      or len(set(selection)) != len(selection)):
    raise ValueError("Expected distinct KITTI training sequence numbers")
  oxts = verified(directory / "data_tracking_oxts.zip", OXTS_SHA)
  calib = verified(directory / "data_tracking_calib.zip", kitti_labels.CALIB_SHA)
  clips = {}
  with ZipFile(io.BytesIO(oxts)) as positions, ZipFile(io.BytesIO(calib)) as camera:
    for key in selection:
      with positions.open(f"training/oxts/{key:04d}.txt") as stream:
        data = np.loadtxt(stream, comments=None, ndmin=2)
      if data.shape != (kitti_labels._EXPECTED[key][0], 30):
        raise ValueError(f"Unexpected OXTS dimensions for {key:04d}")
      text = camera.read(f"training/calib/{key:04d}.txt").decode("ascii")
      clips[key] = _motion(data, _calibration(text))
  return clips


def transforms(motion: Motion, method: str, lag: int) -> np.ndarray:
  """Map a static camera-0 point from t-lag to t. Identity padding does not supply missing observations."""
  if method not in ("gps", "integrated") or isinstance(lag, bool) or not isinstance(lag, int | np.integer) or lag < 0:
    raise ValueError("Expected gps or integrated and a nonnegative integer lag")
  lag = int(lag)
  poses = motion.gps if method == "gps" else motion.integrated
  result = np.broadcast_to(np.eye(4), poses.shape).copy()
  if 0 < lag < len(poses):
    result[lag:] = np.linalg.inv(poses[lag:]) @ poses[:-lag]
  return result


def summary(key: int, motion: Motion) -> dict:
  """Distances are Euclidean. Lag comparisons exclude the two unavailable leading samples."""
  if len(motion.speed) < 3:
    raise ValueError("Need three samples to compare two-frame transforms")
  gps = transforms(motion, "gps", 2)[2:, :3, 3]
  integrated = transforms(motion, "integrated", 2)[2:, :3, 3]
  delta = np.linalg.norm(gps - integrated, axis=1)
  a, b = motion.gps[:, :3, 3], motion.integrated[:, :3, 3]
  drift = np.linalg.norm(a - b, axis=1)
  return {
    "seq": key, "frames": len(a), "speed_max_mps": motion.speed.max(), "speed_lt_0p1_frames": (motion.speed < .1).sum(),
    "posacc_max_m": motion.posacc.max(), "posacc_max_frame": motion.posacc.argmax(), "posacc_gt_1m_frames": (motion.posacc > 1.).sum(),
    "velacc_max_mps": motion.velacc.max(), "velacc_max_frame": motion.velacc.argmax(), "velacc_gt_0p1_frames": (motion.velacc > .1).sum(),
    "gps_net_m": np.linalg.norm(a[-1] - a[0]), "integrated_net_m": np.linalg.norm(b[-1] - b[0]),
    "gps_path_m": np.linalg.norm(np.diff(a, axis=0), axis=1).sum(), "integrated_path_m": np.linalg.norm(np.diff(b, axis=0), axis=1).sum(),
    "pose_delta_max_m": drift.max(), "pose_delta_max_frame": drift.argmax(), "pose_delta_end_m": drift[-1],
    "lag2_gps_max_m": np.linalg.norm(gps, axis=1).max(), "lag2_integrated_max_m": np.linalg.norm(integrated, axis=1).max(),
    "lag2_delta_p95_m": np.percentile(delta, 95), "lag2_delta_max_m": delta.max(), "lag2_delta_max_frame": delta.argmax() + 2,
    "lag2_delta_gt_0p1m_frames": (delta > .1).sum(), "lag2_delta_x_max_m": np.abs((gps - integrated)[:, 0]).max(),
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--all", action="store_true", help="Summarize all KITTI Tracking training sequences")
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  keys = range(len(kitti_labels._EXPECTED)) if args.all else DEFAULT
  rows = [summary(key, motion) for key, motion in load(args.directory, keys).items()]
  args.csv.parent.mkdir(parents=True, exist_ok=True)
  with args.csv.open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
      writer.writerow({k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v for k, v in row.items()})


if __name__ == "__main__":
  main()
