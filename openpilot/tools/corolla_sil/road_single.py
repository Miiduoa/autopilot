"""Offline paired comparison of static KITTI Road footprints with one confident lane line.

The three policies agree for two or zero qualifying lines. With only one,
strict abstains, mean still uses both lines and single assumes a 3.50 m
horizontal width. The images do not describe a maneuver or vehicle motion.
"""
import argparse
from collections.abc import Iterator
from itertools import islice
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import road_footprint as body
from openpilot.tools.corolla_sil.road_data import Sample, load
from openpilot.tools.corolla_sil.road_eval import Observation, grid, intervals, read_cache, sample_mask, write

MODES = ("aligned", "repeat6")
Pose = tuple[float, float] | str


def proposals(obs: Observation, camera: np.ndarray, z: float) -> tuple[str, Pose, Pose]:
  """Return support, mean and single poses (X, yaw in radians) or reasons for no output."""
  left, right = obs.probs[1:3] >= .5
  if not left and not right:
    return "neither", "abstain", "abstain"
  mean = body.placement(obs, camera, z) or "crossed"
  if left and right:
    return "both", mean, mean
  # The offset applies at fixed road Z. Neither the position nor the slope
  # uses the rejected side, even if the mean failed the crossed-pair test.
  bounds = intervals(obs, camera, "lane", np.array([z - 1., z, z + 1.]))
  before, x, after = bounds[:, 0] + 1.75 if left else bounds[:, 1] - 1.75
  single = float(x), float(np.arctan2(after - before, 2.))
  return "left" if left else "right", mean, single


def measure(location: Pose, z: float, homography: np.ndarray, lane: np.ndarray, road: np.ndarray) -> dict:
  """Only this stage reads labels. Keep no estimate distinct from an unscorable estimate."""
  if isinstance(location, str):
    return {"x_m": "", "yaw_deg": "", "lane": location, "road": location}
  x, yaw = location
  pixels = body.project(body.footprint(x, z, yaw), homography)
  return {"x_m": x, "yaw_deg": float(np.rad2deg(yaw)),
          "lane": body.status(sample_mask(lane, pixels, 0)), "road": body.status(sample_mask(road, pixels, 0))}


def evaluate(sample: Sample, observations: dict[str, Observation]) -> Iterator[dict]:
  if sample.lane is None or not sample.key.startswith("um_"):
    raise ValueError("Expected an annotated um image")
  pose = sample.rect_to_road
  _, camera = grid(sample.p2, pose, x=np.array([0.]), z=np.array([body.DEPTHS[0]]))
  homography = (sample.p2 @ np.linalg.inv(pose))[:, [0, 2, 3]]
  for mode in MODES:
    obs = observations[mode]
    for z in body.DEPTHS:
      support, mean, single = proposals(obs, camera, z)
      a = measure(mean, z, homography, sample.lane, sample.road)
      b = measure(single, z, homography, sample.lane, sample.road) if support in ("left", "right") else a
      # Where strict has a pose it is identical to mean. Avoid duplicate coordinates.
      yield {
        "key": sample.key, "mode": mode, "z_m": z, "left_p": float(obs.probs[1]), "right_p": float(obs.probs[2]), "support": support,
        "strict_lane": a["lane"] if support == "both" else "abstain", "strict_road": a["road"] if support == "both" else "abstain",
        **{f"mean_{k}": v for k, v in a.items()}, **{f"single_{k}": v for k, v in b.items()},
      }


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
  for key, sample in zip(body.UM, islice(load(args.archive), len(body.UM)), strict=True):
    if sample.key != key:
      raise ValueError("Unexpected training order")
    rows.extend(evaluate(sample, cache[key]))
  args.csv.parent.mkdir(parents=True, exist_ok=True)
  write(args.csv, rows)


if __name__ == "__main__":
  main()
