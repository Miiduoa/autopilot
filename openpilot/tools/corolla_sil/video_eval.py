"""Local MOT17 diagnostics, not the official MOTChallenge evaluation protocol."""
import argparse
import csv
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil.pedestrian_eval import MODEL_SHA, SMALL_HEIGHT
from openpilot.tools.corolla_sil.video_detect import CLIPS, Clip
from openpilot.tools.corolla_sil.video_labels import load
from openpilot.tools.corolla_sil.video_tracker import HIGH, LOW, Tracker, iou_matrix

MODES = {"full": tuple(CLIPS), "small": ("05", "10", "13"), "public": tuple(CLIPS)}
POLICIES = ("greedy", "bridge_high", "bridge", "loose", "guarded")


def detections(directory: Path, key: str, mode: str) -> list[np.ndarray]:
  clip = CLIPS[key]
  with np.load(directory / f"{key}-{mode}.npz", allow_pickle=False) as archive:
    if (archive["frames"].item(), archive["clip"].item(), archive["mode"].item(), archive["model"].item()) != (
        clip.count, clip.digest, mode, MODEL_SHA):
      raise ValueError("Cached run does not match expected video, frame count, mode or model")
    data = archive["data"]
  if data.ndim != 2 or data.shape[1] != 6 or not np.isfinite(data).all():
    raise ValueError("Malformed detections")
  t, b, s = data[:, 0], data[:, 1:5], data[:, 5]
  if np.any((t < 1) | (t > clip.count) | (t != np.floor(t))) or np.any(np.diff(t) < 0):
    raise ValueError("Frame indices must be ordered and in range")
  if np.any((s < LOW) | (s > 1.)) or np.any(b[:, :2] < 0) or np.any(b[:, 2:] > [clip.width, clip.height]) or np.any(b[:, :2] >= b[:, 2:]):
    raise ValueError("Invalid area or score")
  return np.split(data[:, 1:], np.searchsorted(t, np.arange(2, clip.count + 1)))


def associate(boxes: np.ndarray, scores: np.ndarray, ids: np.ndarray, truth: np.ndarray) -> np.ndarray:
  """Assign at most one detected track per target at IoU >= .5, in descending score order."""
  matched = np.full(len(truth), -1, dtype=np.int64)
  if len(truth):
    overlap = iou_matrix(boxes, truth)
    for i in np.argsort(-scores, kind="stable"):
      if ids[i] < 1:
        continue
      j = overlap[i].argmax()
      if overlap[i, j] >= .5:
        matched[j] = ids[i]
        overlap[:, j] = 0.
  return matched


@dataclass
class History:
  first: int
  ids: list[int]  # one predicted track ID or -1 per annotated frame, including complete occlusion


def score(truth: dict[int, np.ndarray], observations: list[np.ndarray], policy: str, clip: Clip) -> tuple[dict, dict[int, History]]:
  if policy not in POLICIES or set(truth) != set(range(1, len(observations) + 1)):
    raise ValueError("Unknown method or inconsistent timeline")
  fps = clip.fps
  tracker = Tracker({"bridge_high": "bridge", "loose": "greedy"}.get(policy, policy), fps)
  histories: dict[int, History] = {}
  owner: dict[int, int] = {}
  outputs = hits = labels = handoffs = low_vis = low_hits = small = small_hits = 0
  hidden = hidden_hits = unobstructed = unobstructed_hits = 0
  for frame, obs in enumerate(observations, 1):
    boxes, scores = obs[:, :4], obs[:, 4]
    if policy == "loose":
      # Admit all cached detections down to .25, including new tracks.
      gate_scores = np.where(scores >= LOW, 1., 0.)
    elif policy == "bridge_high":
      gate_scores = np.where(scores >= HIGH, scores, 0.)
    else:
      gate_scores = scores
    ids = tracker.update(frame, boxes, gate_scores)
    gt = truth[frame]
    matched = associate(boxes, scores, ids, gt[:, 1:5])
    seen = matched > 0
    outputs += int(np.sum(ids > 0))
    labels += len(gt)
    hits += int(seen.sum())
    limited = gt[:, 5] < .5
    short = gt[:, 4] - gt[:, 2] < SMALL_HEIGHT
    inside = (gt[:, 1:3] >= 0.).all(axis=1) & (gt[:, 3:5] <= [clip.width, clip.height]).all(axis=1)
    clear = inside & (gt[:, 5] >= .9)
    hidden += int(np.sum(gt[:, 5] == 0.))
    hidden_hits += int(np.sum(seen & (gt[:, 5] == 0.)))
    unobstructed += int(clear.sum())
    unobstructed_hits += int(np.sum(seen & clear))
    low_vis += int(limited.sum())
    low_hits += int(np.sum(limited & seen))
    small += int(short.sum())
    small_hits += int(np.sum(short & seen))
    for person, assigned in zip(gt[:, 0].astype(int).tolist(), matched.tolist(), strict=True):
      log = histories.setdefault(person, History(frame, []))
      if log.first + len(log.ids) != frame:
        raise ValueError("Cannot count unlabeled frames as misses")
      log.ids.append(assigned)
      if assigned > 0:
        handoffs += int(assigned in owner and owner[assigned] != person)
        owner[assigned] = person

  never = breaks = changes = immediate = long_breaks = longest = 0
  for log in histories.values():
    idx = [i for i, identity in enumerate(log.ids) if identity > 0]
    if not idx:
      never += 1
      continue
    for i, j in pairwise(idx):
      gap = j - i - 1
      breaks += int(gap > 0)
      longest = max(longest, gap)
      long_breaks += int(2 * gap >= fps)
      if log.ids[i] != log.ids[j]:
        changes += 1
        immediate += int(gap == 0)
  return {
    "frames": len(observations), "fps": fps, "targets": len(histories), "never_matched": never,
    "labels": labels, "matches": hits, "misses": labels - hits, "unmatched_outputs": outputs - hits,
    "low_visibility": low_vis, "low_visibility_hits": low_hits, "small": small, "small_hits": small_hits,
    "zero_visibility": hidden, "zero_visibility_hits": hidden_hits,
    "in_frame_vis90": unobstructed, "in_frame_vis90_hits": unobstructed_hits,
    "gaps": breaks, "gaps_ge_half_sec": long_breaks, "longest_internal_gap_s": round(longest / fps, 4),
    "track_changes": changes, "adjacent_changes": immediate, "owner_changes": handoffs,
  }, histories


def evaluate(archive: Path, cache: Path, key: str, mode: str):
  truth = load(archive, key)
  if mode == "public":
    from openpilot.tools.corolla_sil.video_public import public_boxes
    observations = public_boxes(archive, key)
  else:
    observations = detections(cache, key, mode)
  for method in POLICIES:
    metrics, histories = score(truth, observations, method, CLIPS[key])
    yield {"clip": "MOT17-" + key, "mode": mode, "policy": method, **metrics}, histories


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("archive", type=Path)
  parser.add_argument("cache", type=Path)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--mode", choices=MODES, required=True)
  args = parser.parse_args()
  with args.csv.open("w", newline="") as f:
    writer = None
    for key in MODES[args.mode]:
      for row, _ in evaluate(args.archive, args.cache, key, args.mode):
        if writer is None:
          writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
          writer.writeheader()
        writer.writerow(row)
      f.flush()


if __name__ == "__main__":
  main()
