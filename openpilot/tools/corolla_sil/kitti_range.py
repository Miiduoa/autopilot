"""Measure detection and monocular localization separately. No vehicle or simulator dependencies."""
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import kitti_labels, kitti_regionlets
from openpilot.tools.corolla_sil.kitti_detect import SAMPLES, cached, squares
from openpilot.tools.corolla_sil.kitti_labels import Sequence
from openpilot.tools.corolla_sil.video_eval import associate

# Exclude entire image sequences, not just the frames selected for inference.
HOLDOUT = frozenset(SAMPLES)
MODELS = ("fixed", "fitted", "ground", "blend")
THRESHOLDS = {"full": (.5, .25), "small": (.5, .25), "square": (.5, .25), "regionlets": (1., 2.)}


def fit_height(data: dict[int, Sequence]) -> float:
  """Median effective height within track, then within sequence, then across sequences."""
  estimates = []
  for key, seq in data.items():
    if key in HOLDOUT:
      continue
    a = seq.people
    clear = a[(a[:, 9:] == 0).all(axis=1) & (a[:, 8] >= 5.) & (a[:, 8] <= 40.)]
    if len(clear):
      heights = (clear[:, 5] - clear[:, 3]) * (clear[:, 8] + seq.p2[2, 3]) / seq.p2[1, 1]
      estimates.append(np.median([np.median(heights[clear[:, 1] == pid]) for pid in np.unique(clear[:, 1])]))
  if not estimates:
    raise ValueError("No eligible development sequences")
  return float(np.median(estimates))


def locate(p2: np.ndarray, boxes: np.ndarray, fitted: float, method: str) -> np.ndarray:
  """Estimate (x,z) in the reference camera frame. Non-physical intersections are unavailable."""
  if method not in MODELS or not np.isfinite(fitted) or fitted <= 0.:
    raise ValueError("Invalid height or method")
  fx, _, cx, tx = p2[0]
  _, fy, cy, ty = p2[1]
  tz = p2[2, 3]
  u0, v0, u1, v1 = boxes.T
  z = fy * (1.70 if method == "fixed" else fitted) / (v1 - v0) - tz
  if method in ("ground", "blend"):
    # Flat road, camera Y axis down. Projection uses all three translation terms.
    road = np.divide(fy * 1.65 + ty - v1 * tz, v1 - cy, where=v1 > cy, out=np.full_like(z, np.nan))
    if method == "ground":
      z = road
    else:
      # Bounded influence of the ground estimate on inverse depth. Fall back above the horizon.
      ratio = np.divide(z, road, where=road > 0, out=np.ones_like(z))
      z = z / (.75 + .25 * np.clip(ratio, .5, 1.5))
  z = np.where((z > 0) & np.isfinite(z), z, np.nan)
  x = (.5 * (u0 + u1) * (z + tz) - cx * z - tx) / fx
  return np.column_stack((x, z))


@dataclass(frozen=True)
class Matched:
  gt: np.ndarray  # one row per annotated pedestrian, including misses
  boxes: np.ndarray  # prediction coordinates or NaNs at unmatched rows
  outputs: int
  empty_outputs: int
  frames: int
  empty_frames: int


def match(seq: Sequence, frames: tuple[int, ...], detections: np.ndarray, threshold: float) -> Matched:
  gt = seq.people[np.isin(seq.people[:, 0], frames)]
  pred = detections[np.isin(detections[:, 0], frames) & (detections[:, 5] >= threshold)]
  boxes = np.full((len(gt), 4), np.nan)
  empty_frames = empty_outputs = 0
  # The pinned readers sort frames and preserve candidate order within a frame.
  starts = np.searchsorted(gt[:, 0], frames + (seq.frames,))
  offsets = np.searchsorted(pred[:, 0], frames + (seq.frames,))
  for i in range(len(frames)):
    a, b = starts[i:i + 2]
    obs = pred[offsets[i]:offsets[i + 1]]
    if a == b:
      empty_frames += 1
      empty_outputs += len(obs)
    elif len(obs):
      ids = associate(obs[:, 1:5], obs[:, 5], np.arange(1, len(obs) + 1), gt[a:b, 2:6])
      hit = np.flatnonzero(ids > 0)
      boxes[a + hit] = obs[ids[hit] - 1, 1:5]
  return Matched(gt, boxes, len(pred), empty_outputs, len(frames), empty_frames)


def diagnostics(gt: np.ndarray, boxes: np.ndarray, xz: np.ndarray) -> dict:
  seen = np.isfinite(boxes[:, 0])
  valid = np.isfinite(xz).all(axis=1)
  x, z = xz[valid].T
  dx = x - gt[valid, 6]
  dz = z - gt[valid, 8]
  return {
    "labels": len(gt), "hits": int(seen.sum()), "located": len(x),
    "z_mae": np.mean(np.abs(dz)) if len(z) else None,
    "z_bias": np.mean(dz) if len(z) else None,
    "z_abs_p95": np.percentile(np.abs(dz), 95) if len(z) else None,
    "z_over_2m": int(np.sum(dz > 2.)), "z_under_2m": int(np.sum(dz < -2.)),
    "x_mae": np.mean(np.abs(dx)) if len(x) else None,
    "x_abs_p95": np.percentile(np.abs(dx), 95) if len(x) else None,
    "x_off_1m": int(np.sum(np.abs(dx) > 1.)),
    "joint_1m_2m": int(np.sum((np.abs(dx) <= 1.) & (np.abs(dz) <= 2.))),
  }


def breakdown(gt: np.ndarray) -> dict[str, np.ndarray]:
  z = gt[:, 8]
  return {"all": np.ones(len(z), dtype=bool), "lt10": z < 10, "10to20": (z >= 10) & (z < 20),
          "20to40": (z >= 20) & (z < 40), "ge40": z >= 40, "clear": (gt[:, 9:] == 0).all(axis=1),
          "truncated": gt[:, 9] > 0, "occluded": np.isin(gt[:, 10], (1, 2)), "unknown": gt[:, 10] == 3}


def seam(key: int, gt: np.ndarray) -> np.ndarray:
  """Annotation cannot fit at native extent within any accepted horizontal crop."""
  sample = SAMPLES[key]
  fits = np.zeros(len(gt), dtype=bool)
  for x0, _, x1, _ in squares(sample.width, sample.height):
    fits |= ((x0 == 0) | (gt[:, 2] > x0 + 2)) & ((x1 == sample.width) | (gt[:, 4] < x1 - 2))
  return ~fits


def windows(key: int, mode: str, gt: np.ndarray, xz: np.ndarray) -> dict[str, np.ndarray]:
  """First 80 consecutive frames of every eligible track, even if never matched."""
  traces = {}
  for pid in np.unique(gt[:, 1]):
    indices = np.flatnonzero(gt[:, 1] == pid)[:80]
    if len(indices) < 80:
      continue
    if not np.all(np.diff(gt[indices, 0]) == 1):
      raise ValueError("No interpolation across missing labels")
    x, z = xz[indices].T
    valid = np.isfinite(x) & np.isfinite(z)
    trace = np.zeros((80, 3))
    trace[valid] = np.column_stack((np.ones(valid.sum()), z[valid] / gt[indices[valid], 8], x[valid] - gt[indices[valid], 6]))
    traces[f"{key:04d}-{int(pid):02d}-{mode}"] = trace
  return traces


def evaluate(sequences: dict[int, Sequence], regionlets: dict[int, np.ndarray], cache: Path, *, faster: bool = False):
  fitted = fit_height(sequences)
  print(f"Development effective height {fitted:.8f} m")
  rows, counts, traces = [], [], {}
  scopes = ("sample",) if faster else ("sample", "complete", "development")
  for scope in scopes:
    keys = set(sequences) - HOLDOUT if scope == "development" else HOLDOUT
    sources = ["annotation", "regionlets"] if scope != "sample" else ["annotation", *THRESHOLDS]
    if faster:
      sources = ["faster"]
    for source in sources:
      thresholds = (.5, .25) if faster else THRESHOLDS.get(source, (0.,))
      for threshold in thresholds:
        matches = {}
        for key in sorted(keys):
          seq = sequences[key]
          frames = tuple(range(seq.frames)) if scope != "sample" else SAMPLES[key].frames
          if source == "annotation":
            gt = seq.people[np.isin(seq.people[:, 0], frames)]
            matches[key] = Matched(gt, gt[:, 2:6], len(gt), 0, len(frames), len(frames) - len(np.unique(gt[:, 0])))
          else:
            raw = regionlets[key] if source == "regionlets" else cached(cache, key, source)
            matches[key] = match(seq, frames, raw, threshold)
        base = {"scope": scope, "source": source, "threshold": threshold}
        for key, m in matches.items():
          hits = int(np.isfinite(m.boxes[:, 0]).sum())
          counts.append({**base, "seq": key, "frames": m.frames, "labels": len(m.gt), "hits": hits, "misses": len(m.gt) - hits,
                         "outputs": m.outputs, "unmatched": m.outputs - hits, "empty_frames": m.empty_frames, "empty_outputs": m.empty_outputs})
        gt = np.concatenate([m.gt for m in matches.values()])
        boxes = np.concatenate([m.boxes for m in matches.values()])
        for model in MODELS:
          estimates = {k: locate(sequences[k].p2, m.boxes, fitted, model) for k, m in matches.items()}
          xz = np.concatenate(list(estimates.values()))
          groups = breakdown(gt)
          if scope == "sample":
            groups["seam"] = np.concatenate([seam(k, m.gt) for k, m in matches.items()])
          for name, mask in groups.items():
            rows.append({**base, "model": model, "group": name, **diagnostics(gt[mask], boxes[mask], xz[mask])})
          # Keep detection timing paired between the two square-window range estimates.
          if scope == "sample" and threshold == .5 and (model == "fixed" or (model == "blend" and source == "square")):
            mode = source if model == "fixed" else model
            for key in (16, 17):
              traces.update(windows(key, mode, matches[key].gt, estimates[key]))
  return counts, rows, traces


def trace_stats(traces: dict[str, np.ndarray]) -> list[dict]:
  stats = []
  for name, a in traces.items():
    selected = np.flatnonzero(a[:, 0])
    ratio, dx = a[selected, 1:].T
    gaps = np.diff(np.r_[-1, selected, len(a)]) - 1
    stats.append({
      "trace": name, "hits": len(selected), "first_hit": int(selected[0]) if len(selected) else None, "longest_miss": int(gaps.max()),
      "min_ratio": float(ratio.min()) if len(ratio) else None, "max_ratio": float(ratio.max()) if len(ratio) else None,
      "max_abs_dx": float(np.abs(dx).max()) if len(dx) else None,
    })
  return stats


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path, help="KITTI label, calibration and Regionlets archives")
  parser.add_argument("cache", type=Path)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--faster", action="store_true", help="only the separate Faster R-CNN comparison, use a new output directory")
  args = parser.parse_args()
  regionlets = {} if args.faster else kitti_regionlets.load(args.directory)
  counts, rows, traces = evaluate(kitti_labels.load(args.directory), regionlets, args.cache, faster=args.faster)
  modes = ("faster",) if args.faster else ("full", "small", "square", "blend")
  cohort = {16: [12, 13, 15, 16, *range(19, 28)], 17: [5, 6, 7, 8]}
  if set(traces) != {f"{k:04d}-{pid:02d}-{m}" for k, people in cohort.items() for pid in people for m in modes}:
    raise ValueError("Unexpected evaluation cohort")
  args.out.mkdir(exist_ok=True, parents=True)
  np.savez(args.out / "traces.npz", **traces)
  for name, data in (("range_counts", counts), ("range_errors", rows), ("range_windows", trace_stats(traces))):
    with (args.out / f"{name}.csv").open("w", newline="") as f:
      writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
      writer.writeheader()
      writer.writerows({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()} for row in data)
  print(f"{len(traces)} eight-second traces")


if __name__ == "__main__":
  main()
