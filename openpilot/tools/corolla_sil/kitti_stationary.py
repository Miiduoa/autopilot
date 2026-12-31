"""Offline near-stationarity check for KITTI Tracking 0016 and 0017 using GPS/IMU measurements."""
import argparse
import csv
import io
from pathlib import Path
import zipfile

import numpy as np

from openpilot.tools.corolla_sil.pedestrian_eval import verified

# https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_oxts.zip
OXTS_SHA = "0b93e47a01d9479b7aeffcad50c0a08566f723119b6dfb7a11da3466acaf02de"
_FRAMES = {16: 209, 17: 145}
# Retrospective checks for these two recordings only, not vehicle motion thresholds.
_LIMITS = {"max_speed_mps": .05, "max_displacement_m": .10, "max_yaw_delta_deg": .5,
           "max_posacc_m": .05, "max_velacc_mps": .03}


def _measure(key: int, rows: np.ndarray) -> dict:
  if rows.shape != (_FRAMES[key], 30) or not np.isfinite(rows).all():
    raise ValueError(f"Malformed OXTS sequence {key:04d}")
  if (np.any(np.abs(rows[:, 0]) >= 90.) or np.any(np.abs(rows[:, 1]) > 180.) or np.any(np.abs(rows[:, 5]) > np.pi) or
      np.any(rows[:, 23:25] <= 0.) or np.any(rows[:, 26] < 4) or np.any(rows[:, 26] != np.trunc(rows[:, 26])) or
      np.any(rows[:, [25, 27, 28, 29]] != [4, 6, 6, 6])):
    raise ValueError(f"Invalid OXTS fix or status for {key:04d}")

  # KITTI devkit_raw_data.zip, matlab/latToScale.m and latlonToMercator.m.
  # Measure excursions from the first GPS/IMU position, including intermediate frames.
  lat, lon = np.deg2rad(rows[:, :2]).T
  radius = 6378137. * np.cos(lat[0])
  east = radius * (lon - lon[0])
  north = radius * np.log(np.tan(np.pi / 4 + lat / 2))
  yaw = np.unwrap(rows[:, 5])
  metrics = {
    "max_speed_mps": float(np.hypot(rows[:, 6], rows[:, 7]).max()),  # vn, ve
    "max_displacement_m": float(np.hypot(east, north - north[0]).max()),
    "max_yaw_delta_deg": float(np.rad2deg(np.abs(yaw - yaw[0])).max()),
    "max_posacc_m": float(rows[:, 23].max()),
    "max_velacc_mps": float(rows[:, 24].max()),
  }
  for name, limit in _LIMITS.items():
    if not metrics[name] <= limit:
      raise ValueError(f"OXTS {key:04d} fails near-stationarity check: {name}={metrics[name]} exceeds {limit}")
  return {"sequence": f"{key:04d}", "frames": len(rows), **metrics,
          "min_satellites": int(rows[:, 26].min()), "archive_sha256": OXTS_SHA}


def verify(directory: Path) -> dict[int, dict]:
  """Verify both complete OXTS sequences without using images or annotations."""
  data = verified(directory / "data_tracking_oxts.zip", OXTS_SHA)
  result = {}
  with zipfile.ZipFile(io.BytesIO(data)) as archive:
    for key in _FRAMES:
      with archive.open(f"training/oxts/{key:04d}.txt") as stream:
        result[key] = _measure(key, np.loadtxt(stream, comments=None, ndmin=2))
  return result


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  result = verify(args.directory)
  args.csv.parent.mkdir(parents=True, exist_ok=True)
  with args.csv.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(result[16]), lineterminator="\n")
    writer.writeheader()
    for row in result.values():
      writer.writerow({k: round(v, 9) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
  main()
