"""Offline KITTI Road cross sections. Do not use these diagnostics as driving inputs.

Grid positions are meters in the dataset road plane: X right, Z forward.
This is a fixed-depth diagnostic, not the KITTI official pixel benchmark.
"""
import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.tools.corolla_sil.road_data import KEYS, Sample, load
from openpilot.tools.corolla_sil.road_model import MODEL_SHA, MODES

X = (np.arange(200) - 99.5) / 10.
Z = np.array([8., 12., 16., 20., 25., 30., 35., 40.])
HALF = .90  # lateral cross section only, not a swept vehicle footprint


@dataclass(frozen=True)
class Observation:
  # Four lane lines, then the two road edges. Distances are camera-relative.
  lines: np.ndarray
  stds: np.ndarray
  probs: np.ndarray
  outside: np.ndarray


def read_cache(cache: Path) -> dict[str, dict[str, Observation]]:
  expected = [(k, m) for k in KEYS for m in (MODES if k.startswith("um_") else MODES[:2])]
  with np.load(cache, allow_pickle=False) as f:
    if f["model"].item() != MODEL_SHA or list(zip(f["keys"].tolist(), f["modes"].tolist(), strict=True)) != expected:
      raise ValueError("Unrecognized model or camera grid")
    lines, stds, probs, outside = (f[k] for k in ("lines", "stds", "probs", "outside"))
  n = len(expected)
  if (lines.shape != (n, 6, 33) or stds.shape != lines.shape or probs.shape != (n, 4) or outside.shape != (n, 2)
      or any(not np.isfinite(a).all() for a in (lines, stds, probs, outside)) or (stds < 0.).any()
      or np.any((probs < 0.) | (probs > 1.)) or np.any((outside < 0) | (outside > 512 * 256))):
    raise ValueError("Malformed observations")
  result: dict[str, dict[str, Observation]] = {k: {} for k in KEYS}
  for i, (key, mode) in enumerate(expected):
    result[key][mode] = Observation(lines[i], stds[i], probs[i], outside[i])
  return result


def grid(p2: np.ndarray, rect_to_road: np.ndarray, x: np.ndarray = X, z: np.ndarray = Z) -> tuple[np.ndarray, np.ndarray]:
  """Return native image pixels as (u, v) and the road X,Z of the optical center of camera 2."""
  if p2.shape != (3, 4) or rect_to_road.shape != (4, 4) or not np.isfinite(p2).all() or not np.isfinite(rect_to_road).all():
    raise ValueError("Expected camera projection and rectified camera-to-road pose")
  center = rect_to_road @ np.r_[np.linalg.solve(p2[:, :3], -p2[:, 3]), 1.]
  projection = (p2 @ np.linalg.inv(rect_to_road))[:, [0, 2, 3]]
  xx, zz = np.meshgrid(x, z)
  uvw = np.stack((xx, zz, np.ones_like(xx)), axis=-1) @ projection.T
  if not np.isfinite(uvw).all() or np.any(uvw[:, :, 2] <= 0.):
    raise ValueError("Expected road points in front of the lens")
  return uvw[:, :, :2] / uvw[:, :, 2:], center[[0, 2]]


def sample_mask(mask: np.ndarray, pixels: np.ndarray, offset: int) -> np.ndarray:
  """The two scoring conventions differ by one original pixel, on both axes."""
  if offset not in (0, -1) or mask.ndim != 2 or pixels.ndim != 3 or pixels.shape[-1] != 2:
    raise ValueError("Bad sampling configuration")
  u, v = np.moveaxis(np.rint(pixels).astype(int) + offset, 2, 0)
  valid = (u >= 0) & (u < mask.shape[1]) & (v >= 0) & (v < mask.shape[0])
  result = np.full(u.shape, -1, dtype=np.int8)
  result[valid] = mask[v[valid], u[valid]]
  return result


def intervals(obs: Observation | None, center: np.ndarray, kind: str, z: np.ndarray = Z) -> np.ndarray:
  """No mask access. Return (left, right) per distance, in the original road frame."""
  if kind not in ("lane", "road"):
    raise ValueError("Unknown region")
  if obs is None:
    half = 1.75 if kind == "lane" else 3.50
    return np.tile(np.array([-half, half]), (len(z), 1))
  distance = z - center[1]
  if distance.min() < 0. or distance.max() > ModelConstants.X_IDXS[-1]:
    raise ValueError("Extrapolation outside model support")
  idx = (1, 2) if kind == "lane" else (4, 5)
  return center[0] + np.column_stack([np.interp(distance, ModelConstants.X_IDXS, obs.lines[i]) for i in idx])


def span(row: np.ndarray, x: np.ndarray = X) -> tuple[float, float] | None:
  """Only score center error for one uninterrupted run with a known negative on each side."""
  idx = np.flatnonzero(row == 1)
  if not len(idx) or idx[0] == 0 or idx[-1] == len(row) - 1 or idx[-1] - idx[0] + 1 != len(idx):
    return None
  a, b = idx[0], idx[-1]
  if row[a - 1] != 0 or row[b + 1] != 0:
    return None
  return float((x[a - 1] + x[a]) * .5), float((x[b] + x[b + 1]) * .5)


def score(row: np.ndarray, bounds: np.ndarray, x: np.ndarray = X) -> dict:
  """Ignore invalid labels in the confusion counts. Never sort a crossed pair into a valid corridor."""
  left, right = map(float, bounds)
  pred = (left <= x) & (x <= right) & (right > left)
  truth = span(row, x)
  error = miss = outside = narrow = None
  if truth is not None:
    a, b = truth
    narrow = b - a < 2. * HALF - 1e-9
    mid = (left + right) / 2.
    if left < right:
      error = mid - (a + b) / 2.
      miss = mid < a or mid > b
      outside = mid - HALF < a - 1e-9 or mid + HALF > b + 1e-9
  return {
    "tp": int(np.count_nonzero(pred & (row == 1))), "fp": int(np.count_nonzero(pred & (row == 0))),
    "fn": int(np.count_nonzero(~pred & (row == 1))), "tn": int(np.count_nonzero(~pred & (row == 0))),
    "ignored": int(np.count_nonzero(row < 0)), "crossed": left >= right, "complete": truth is not None,
    "narrow": narrow, "error": error, "miss": miss, "outside": outside,
  }


def summarize(scores: list[dict]) -> dict:
  counts = {k: sum(int(s[k]) for s in scores) for k in ("tp", "fp", "fn", "tn", "ignored", "complete", "crossed")}
  union = counts["tp"] + counts["fp"] + counts["fn"]
  errors = [abs(s["error"]) for s in scores if s["error"] is not None]
  return {
    "sections": len(scores), **counts, "iou": counts["tp"] / union if union else None,
    "scored_centers": len(errors), "center_mae_m": float(np.mean(errors)) if errors else None,
    "center_p95_m": float(np.percentile(errors, 95)) if errors else None,
    "center_misses": sum(bool(s["miss"]) for s in scores), "bars_outside": sum(bool(s["outside"]) for s in scores),
    "narrow_truth": sum(bool(s["narrow"]) for s in scores),
  }


def screen(obs: Observation, lane: np.ndarray, center: np.ndarray) -> dict:
  """Fixed research screens. Rejecting an estimate is not evidence of a safe fallback."""
  if lane.shape != (len(Z), 2):
    raise ValueError("Expected full diagnostic horizon")
  widths = (lane[:, 1] - lane[:, 0])[Z <= 30.]
  width_ok = bool(np.all((widths >= 2.4) & (widths <= 4.8)))
  p = float(min(obs.probs[1:3]))
  sigma = max(float(np.interp(20. - center[1], ModelConstants.X_IDXS, s)) for s in obs.stds[1:3])
  return {"p_min": p, "max_std_m": sigma, "width_ok": width_ok, "prob_ok": p >= .5,
          "combined": width_ok and p >= .5 and sigma <= .5}


def lane_detail(s: Sample, mode: str, prediction: np.ndarray, lane: np.ndarray, obs: Observation | None,
                center: np.ndarray) -> dict:
  # Fixed 20 m diagnostic. A well-defined lane center needs both visible boundaries.
  i = list(Z).index(20.)
  bounds = prediction[i]
  truth = span(lane[i])
  stats = score(lane[i], bounds)
  middle = float(bounds.mean())
  # Project the midpoint itself. Two independently drawn masks can disagree.
  road_label = lane_label = -1
  if not stats["crossed"] and s.lane is not None:
    pixel, _ = grid(s.p2, s.rect_to_road, np.array([middle]), np.array([Z[i]]))
    road_label = int(sample_mask(s.road, pixel, 0)[0, 0])
    lane_label = int(sample_mask(s.lane, pixel, 0)[0, 0])
  quality = screen(obs, prediction, center) if obs else dict.fromkeys(("p_min", "max_std_m", "width_ok", "prob_ok", "combined"))
  return {
    "key": s.key, "mode": mode, "left_m": float(bounds[0]), "right_m": float(bounds[1]),
    "gt_left_m": truth[0] if truth else None, "gt_right_m": truth[1] if truth else None,
    "center_error_m": stats["error"], "bar_outside": stats["outside"], "center_miss": stats["miss"],
    "lane_at_center": lane_label, "road_at_center": road_label, **quality,
  }


def evaluate(samples, data: dict[str, dict[str, Observation]]) -> tuple[list[dict], list[dict], list[dict]]:
  sections = defaultdict(list)
  details = []
  for s in samples:
    group = s.key.split("_")[0]
    pixels, center = grid(s.p2, s.rect_to_road)
    for offset in (0, -1):
      road = sample_mask(s.road, pixels, offset)
      lane = sample_mask(s.lane, pixels, offset) if s.lane is not None else None
      for mode, obs in [("straight", None), *data[s.key].items()]:
        for kind, mask in (("lane", lane), ("road", road)):
          if mask is None:
            continue
          bounds = intervals(obs, center, kind)
          for z, pred, truth in zip(Z, bounds, mask, strict=True):
            stats = score(truth, pred)
            sections[group, kind, offset, mode, 0].append(stats)
            if offset == 0 and mode in ("straight", "aligned", "repeat6", "identity"):
              sections[group, kind, offset, mode, int(z)].append(stats)
          if kind == "lane" and offset == 0:
            details.append(lane_detail(s, mode, bounds, mask, obs, center))
  summary = [{"group": g, "kind": k, "pixel_offset": offset, "mode": m, "z_m": z, **summarize(values)}
             for (g, k, offset, m, z), values in sections.items()]
  return summary, details, gates(details)


def gates(details: list[dict]) -> list[dict]:
  rows = []
  for mode in MODES:
    cases = [r for r in details if r["mode"] == mode]
    for policy in ("all", "width_ok", "prob_ok", "combined"):
      kept = [r for r in cases if policy == "all" or r[policy]]
      known = [r for r in kept if r["center_error_m"] is not None]
      errors = [abs(r["center_error_m"]) for r in known]
      rows.append({
        "mode": mode, "policy": policy, "images": len(cases), "kept": len(kept), "scored": len(known),
        "mae_m": float(np.mean(errors)) if errors else None,
        "center_misses": sum(bool(r["center_miss"]) for r in known), "bars_outside": sum(bool(r["bar_outside"]) for r in known),
        "bars_inside_rejected": sum(r["bar_outside"] is False and policy != "all" and not r[policy] for r in cases),
        "both_known": sum(min(r["road_at_center"], r["lane_at_center"]) >= 0 for r in kept),
        "on_road_off_lane": sum(r["road_at_center"] == 1 and r["lane_at_center"] == 0 for r in kept),
      })
  return rows


def write(path: Path, rows: list[dict]) -> None:
  with path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
      writer.writerow({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()})


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("archive", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  data = read_cache(args.cache)
  summary, details, checks = evaluate(load(args.archive), data)
  limits = []
  for k, modes in data.items():
    for mode in ("aligned", "identity") if "identity" in modes else ("aligned",):
      outside = modes[mode].outside
      limits.append({"key": k, "mode": mode, "narrow_clipped": int(outside[0]), "wide_clipped": int(outside[1])})
  args.out.mkdir(parents=True, exist_ok=True)
  for name, rows in (("road_summary", summary), ("lane_20m", details), ("lane_screen", checks), ("road_views", limits)):
    write(args.out / f"{name}.csv", rows)
    print(name, len(rows))


if __name__ == "__main__":
  main()
