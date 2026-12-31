"""Exploratory sensitivity of offline KITTI crossing forecasts to monocular scale and lateral speed.

Reuse the same 19 Regionlets clips, capture-local axes and truth as crossing_other.
Vary the assumed height before fitting either speed, then scale both clipped
velocity estimates together and reapply the cap. These are deterministic
stress cases, not calibrated sensor error distributions. The run 111 probe
uses a separate detector and fixed starting axes, before any depth or car gate.
No controller or simulation is invoked.
"""
import argparse
from collections import Counter
import csv
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import crossing_forecast as cf
from openpilot.tools.corolla_sil import crossing_other, kitti_labels, kitti_motion, kitti_moving, kitti_regionlets
from openpilot.tools.corolla_sil.kitti_occupancy import LAG
from openpilot.tools.corolla_sil.moving_eval import owners, reference
from openpilot.tools.corolla_sil.moving_projection import points
from openpilot.tools.corolla_sil.road_eval import write

HEIGHTS = (1.50, 1.70, 1.90)
SCALES = (.75, 1., 1.25)
NOMINAL = (1.70, 1.)
REPORTS = Path(__file__).resolve().parents[3] / "docs/altis/research"


def resize(captures: np.ndarray, p2: np.ndarray, height: float) -> np.ndarray:
  """Keep box foot pixels fixed. Scale XYZ from P2's optical center, not the camera-0 origin."""
  if not np.isfinite(height) or height <= 0. or p2.shape != (3, 4) or not np.isfinite(p2).all():
    raise ValueError("Expected a positive assumed height and a camera projection")
  result = captures.astype(float, copy=True)
  if height != NOMINAL[0]:
    center = np.linalg.solve(p2[:, :3], -p2[:, 3])
    result[:, 2:] = center + (height / NOMINAL[0]) * (result[:, 2:] - center)
  return result


def adjust(pred: cf.Forecast, scale: float, eligible: np.ndarray) -> cf.Forecast:
  """Use the same perturbed velocity for the 1.7 s branch and its 3.2 s extension."""
  if not np.isfinite(scale) or scale <= 0. or eligible.shape != pred.x.shape or eligible.dtype != bool:
    raise ValueError("Expected a positive speed scale and an aligned eligibility mask")
  vx, slope = (np.clip(v * scale, -2.5, 2.5) for v in (pred.vx, pred.slope))
  ordinary = eligible & cf.crosses(pred.x, vx, cf.HORIZON)
  extra = eligible & (pred.count >= 3) & cf.crosses(pred.x, vx, cf.EXTENDED) & cf.crosses(pred.x, slope, cf.EXTENDED)
  result = replace(pred, vx=vx, slope=slope, original=ordinary, proposed=ordinary | extra)
  if scale == 1. and (not np.array_equal(result.original, pred.original) or not np.array_equal(result.proposed, pred.proposed)):
    raise ValueError("Nominal forecast not reproduced")
  return result


def variants(captures: np.ndarray, p2: np.ndarray, motion: kitti_motion.Motion, start: int | None = None):
  eligible = captures[:, 0] >= (0 if start is None else start)
  for height in HEIGHTS:
    cloud = resize(captures, p2, height)
    pred = cf.forecast(cloud, motion, start)
    for scale in SCALES:
      yield (height, scale), cloud, adjust(pred, scale, eligible)


def selected(cloud: np.ndarray, pred: cf.Forecast) -> np.ndarray:
  return pred.proposed & (cloud[:, 4] > 0.) & (cloud[:, 4] <= 35.)


def outcomes(metrics: dict) -> dict:
  """Classify a set of selected detections against both 1.7 and 3.2 s of labels."""
  return {"warnings": metrics["warnings"], "hits": metrics["hits"], "negative_warn": metrics["negative_warn"],
          "unknown_warn": metrics["unknown_warn"], "unmatched_warn": metrics["unmatched_warn"],
          "hits_32": metrics["hits"] + metrics["later_hits"], "negative_warn_32": metrics["extended_negative_warn"],
          "unknown_warn_32": metrics["extended_unknown_warn"]}


def compare(seq: kitti_labels.Sequence, motion: kitti_motion.Motion, raw: np.ndarray, saved: dict):
  obs = reference(seq, raw)
  trials = {params: (cloud, pred) for params, cloud, pred in variants(points(seq.p2, obs), seq.p2, motion)}
  base, default = trials[NOMINAL]
  reference_mask = selected(base, default)
  # Only after all predictions are frozen, assign the same capture-time owners
  # and same ground-truth windows to every height and speed setting.
  owner = owners(seq, obs)
  early = crossing_other.first_inside(seq, motion)
  later = crossing_other.first_inside(seq, motion, crossing_other.EXTENDED)

  def score(cloud, mask, other):
    return crossing_other.score(seq, cloud, owner, early, later, mask, other)

  for params, (cloud, pred) in trials.items():
    metrics = score(cloud, pred.proposed, pred.original)
    if params == NOMINAL and any(str(v) != saved[k] for k, v in metrics.items()):
      raise ValueError("Nominal 3.2 s report differs from crossing_other")
    current = selected(cloud, pred)
    # Depth can cross 35 m independently of the lateral test. Each difference
    # uses the cloud whose depth admitted the corresponding warning.
    lost = score(base, reference_mask & ~current, current)
    gained = score(cloud, current & ~reference_mask, reference_mask)
    yield params, {
      **{k: metrics[k] for k in ("frames", "labels", "positive", "negative", "unknown", "captures", "matched",
                                "lateral", "warning_frames", "extra_frames", "future_hits")},
      "positive_32": int((later >= 0).sum()), "negative_32": int((later == crossing_other.CLEAR).sum()),
      "unknown_32": int((later == crossing_other.UNKNOWN).sum()), **outcomes(metrics),
      **{"lost_" + k: v for k, v in outcomes(lost).items()},
      **{"added_" + k: v for k, v in outcomes(gained).items()},
    }


def probe(seq: kitti_labels.Sequence, motion: kitti_motion.Motion, cache: Path) -> dict:
  """Run 111's unmatched frame-34 track 2 and earliest raw reports with 0.2 s delivery.

  Z is from the window start. Even reports too far to influence a stop
  can arrive here. Extra means proposed but outside the ordinary mask.
  """
  obs = kitti_moving.track(cache, 15, "faster")
  captures = points(seq.p2, obs)
  start, end = 30, 165
  frames = captures[:, 0].astype(int)
  i, = np.flatnonzero((frames == 34) & (captures[:, 1] == 2))

  def first(mask):
    hits = frames[mask & (frames + LAG <= end)]
    return None if not len(hits) else (int(hits[0]) - start + LAG) / 10.

  rows = {}
  for params, cloud, pred in variants(captures, seq.p2, motion, start):
    confirmed = cf.confirmed(cloud, pred)
    other = pred.z[(frames == 34) & pred.original & (captures[:, 1] != 2)]
    rows[params] = {
      "probe111_x_m": float(pred.x[i]), "probe111_z_m": float(pred.z[i]), "probe111_vx": float(pred.vx[i]),
      "probe111_slope": float(pred.slope[i]), "probe111_original": bool(pred.original[i]),
      "probe111_proposed": bool(pred.proposed[i]), "probe111_confirmed": bool(confirmed[i]),
      "probe111_other_min_z_m": float(other.min()) if len(other) else None,
      "first111_raw_original_s": first(pred.original), "first111_raw_proposed_s": first(pred.proposed),
      "first111_raw_confirmed_s": first(confirmed), "first111_raw_extra_s": first(pred.proposed & ~pred.original),
    }
  if owners(seq, obs)[i] != -1:
    raise ValueError("Unexpected owner of run 111's first extra candidate")
  return rows


def evaluate(directory: Path, cache: Path) -> list[dict]:
  labels = kitti_labels.load(directory)
  motion = kitti_motion.load(directory, keys=(*crossing_other.KEYS, 15))
  raw = kitti_regionlets.load(directory)
  with (REPORTS / "crossing_other.csv").open(newline="") as f:
    saved = {int(r["seq"]): r for r in csv.DictReader(f) if r["method"] == "proposed"}
  totals: dict[tuple, Counter] = {key: Counter() for key in product(HEIGHTS, SCALES)}
  for key in crossing_other.KEYS:
    for params, counts in compare(labels[key], motion[key], raw[key], saved[key]):
      totals[params].update(counts)
  probe_rows = probe(labels[15], motion[15], cache)
  rows = []
  for params, counts in totals.items():
    matched_warn = counts["warnings"] - counts["unmatched_warn"]
    rows.append({
      "height_m": params[0], "speed_scale": params[1], **counts, "matched_warn": matched_warn,
      "matched_warn_rate": matched_warn / counts["matched"],
      "unmatched_warn_rate": counts["unmatched_warn"] / (counts["captures"] - counts["matched"]),
      "hit_rate_32": counts["hits_32"] / counts["positive_32"],
      "negative_rate_32": counts["negative_warn_32"] / counts["negative_32"], **probe_rows[params],
    })
  return rows


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or args.csv.resolve() in {(REPORTS / f).resolve() for f in ("crossing_other.csv", "crossing_counterexample.csv")}:
    parser.error("Expected separate CSV output")
  rows = evaluate(args.directory, args.cache)
  args.csv.parent.mkdir(parents=True, exist_ok=True)
  write(args.csv, rows)


if __name__ == "__main__":
  main()
