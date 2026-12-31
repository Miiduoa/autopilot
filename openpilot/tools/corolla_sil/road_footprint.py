"""Static KITTI Road image diagnostic for a rectangular footprint in the road plane.

The geometric center is at the requested Z and the mean of the two inner lane
lines there. Heading follows the centered difference over Z +/- 1 m, positive
to the right of +Z. Each placement is independent. No vehicle motion is modeled.
"""
import argparse
from collections.abc import Iterator
from itertools import islice
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil.road_data import KEYS, Sample, load
from openpilot.tools.corolla_sil.road_eval import Observation, grid, intervals, read_cache, sample_mask, write

MODES = ("straight", "aligned", "repeat6", "identity")
DEPTHS = (12, 20, 30)
UM = tuple(k for k in KEYS if k.startswith("um_"))
# Include both ends of each axis, all edges, corners and the center. Steps: 0.05 m and 4.63/94 m.
RIGHT, FORWARD = np.meshgrid(np.linspace(-.90, .90, 37), np.linspace(-2.315, 2.315, 95))


def placement(obs: Observation | None, camera: np.ndarray, z: float) -> tuple[float, float] | None:
  """Return X and heading (radians) without using the masks. Reject crossed or coincident lines."""
  bounds = intervals(obs, camera, "lane", np.array([z - 1., z, z + 1.]))
  if np.any(bounds[:, 0] >= bounds[:, 1]):
    return None
  before, x, after = bounds.mean(axis=1)
  return float(x), float(np.arctan2(after - before, 2.))


def footprint(x: float, z: float, yaw: float) -> np.ndarray:
  """Road-plane coordinates (X, Z) with rows rear to front and columns left to right."""
  c, s = np.cos(yaw), np.sin(yaw)
  return np.stack((x + RIGHT * c + FORWARD * s, z - RIGHT * s + FORWARD * c), axis=-1)


def project(points: np.ndarray, homography: np.ndarray) -> np.ndarray:
  """Project paired road-plane coordinates, including the rotated sides of the body."""
  uvw = points @ homography[:, :2].T + homography[:, 2]
  if not np.isfinite(uvw).all() or np.any(uvw[..., 2] <= 0):
    raise ValueError("Footprint must be in front of the camera")
  return uvw[..., :2] / uvw[..., 2:]


def status(labels: np.ndarray) -> str:
  """One known negative suffices. An ignored or off-image point precludes an inside result."""
  if np.any(labels == 0):
    return "outside"
  return "inside" if np.all(labels == 1) else "unknown"


def score(kind: str, mask: np.ndarray, pixels: np.ndarray | None) -> dict:
  # Counts refer to grid points. Multiple ground points may round to the same original pixel.
  labels = sample_mask(mask, pixels, offset=0) if pixels is not None else None
  result = {
    kind: status(labels) if labels is not None else "unknown",
    f"{kind}_outside_points": int(np.count_nonzero(labels == 0)) if labels is not None else "",
    f"{kind}_unknown_points": int(np.count_nonzero(labels == -1)) if labels is not None else "",
  }
  for section, idx in (("rear", 0), ("mid", len(RIGHT) // 2), ("front", -1)):
    result[f"{kind}_{section}"] = status(labels[idx]) if labels is not None else "unknown"
  return result


def evaluate(sample: Sample, observations: dict[str, Observation]) -> Iterator[dict]:
  if sample.lane is None or not sample.key.startswith("um_"):
    raise ValueError("Expected an ego-lane annotation from the um split")
  pose = sample.rect_to_road
  _, camera = grid(sample.p2, pose, x=np.array([0.]), z=np.array([DEPTHS[0]]))
  homography = (sample.p2 @ np.linalg.inv(pose))[:, [0, 2, 3]]
  for mode in MODES:
    obs = None if mode == "straight" else observations[mode]
    for z in DEPTHS:
      location = placement(obs, camera, z)
      row = {"key": sample.key, "mode": mode, "z_m": z, "crossed": location is None, "x_m": "", "yaw_deg": ""}
      pixels = None
      if location is not None:
        x, yaw = location
        row.update(x_m=x, yaw_deg=float(np.rad2deg(yaw)))
        pixels = project(footprint(x, z, yaw), homography)
      yield {**row, **score("lane", sample.lane, pixels), **score("road", sample.road, pixels)}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("archive", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.exists() and any(args.csv.samefile(p) for p in (args.archive, args.cache)):
    parser.error("The output must differ from the inputs")
  cache = read_cache(args.cache)
  rows = []
  for key, sample in zip(UM, islice(load(args.archive), len(UM)), strict=True):
    if sample.key != key:
      raise ValueError("Unexpected training order")
    rows.extend(evaluate(sample, cache[key]))
  args.csv.parent.mkdir(parents=True, exist_ok=True)
  write(args.csv, rows)


if __name__ == "__main__":
  main()
