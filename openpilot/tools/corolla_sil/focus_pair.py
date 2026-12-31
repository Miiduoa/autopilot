"""Keep the original reports. Offer nonduplicate alerts from a separate crop tracker in desktop replays."""
from dataclasses import dataclass

import numpy as np

from openpilot.tools.corolla_sil import crossing_forecast, edge_support, kitti_tracks, moving_projection, video_tracker

MODES = ("prior", "extra", "confirmed", "late")


@dataclass(frozen=True)
class Stream:
  frames: np.ndarray
  tracks: np.ndarray
  boxes: np.ndarray
  score: np.ndarray
  points: np.ndarray


@dataclass(frozen=True)
class Selection:
  prior: np.ndarray
  focus: np.ndarray
  duplicate: np.ndarray
  confirmed: np.ndarray
  primary_z: np.ndarray
  focus_z: np.ndarray

  @property
  def new(self):
    return self.focus & ~self.duplicate


def track(raw, count, p2):
  """A different track namespace for each input. Never join histories across scale."""
  if (raw.ndim != 2 or raw.shape[1] != 6 or not np.isfinite(raw).all() or (raw[:, 0] < 0.).any()
      or (raw[:, 0] >= count).any() or (raw[:, 0] != np.floor(raw[:, 0])).any() or (np.diff(raw[:, 0]) < 0.).any()):
    raise ValueError("Expected ordered frame-indexed detections")
  obs = kitti_tracks.track_detections(video_tracker.Tracker("guarded", kitti_tracks.FPS), raw, count)
  cloud = moving_projection.points(p2, obs)
  frames, tracks = moving_projection.capture_ids(cloud, count)
  rows = np.concatenate(obs)
  return Stream(frames, tracks, rows[:, 1:5], rows[:, 5], cloud), obs


def duplicate_mask(a, b, mask):
  """Suppress only supplemental boxes overlapping an already warned primary at this capture."""
  duplicate = np.zeros(len(b.frames), dtype=bool)
  indices = np.flatnonzero(mask)
  for f in np.unique(a.frames[indices]):
    p = indices[a.frames[indices] == f]
    q = np.flatnonzero(b.frames == f)
    if q.size:
      duplicate[q] = (video_tracker.iou_matrix(a.boxes[p], b.boxes[q]) >= .5).any(axis=0)
  return duplicate


def supported(b):
  """Three consecutive samples. The current one and either previous one must be high-scoring."""
  good = b.score >= video_tracker.HIGH
  confirmed = np.zeros(len(good), dtype=bool)
  for i, history in enumerate(crossing_forecast.histories(b.frames, b.tracks)):
    if len(history) >= 3:
      confirmed[i] = good[i] and (good[history[-2]] or good[history[-3]])
  return confirmed


def select(a, b, motion, p2, start=None):
  primary = edge_support.predict(a.points, motion, p2, start)
  focus = edge_support.predict(b.points, motion, p2, start)
  duplicate = duplicate_mask(a, b, primary.selected)
  return Selection(primary.selected, focus.selected, duplicate, focus.selected & ~duplicate & supported(b),
                   primary.base.reference.z, focus.base.reference.z)


def deliveries(stream, mask, z, start, end, delay):
  if (mask.shape != stream.frames.shape or mask.dtype != bool or z.shape != mask.shape or not np.isfinite(z).all()
      or not 0 <= start < end or type(delay) is not int or delay not in (2, 3, 4, 5, 6)):
    raise ValueError("Invalid capture clock, alert or depth")
  slots: list[list[float]] = [[] for _ in range(end-start+1)]
  for i in np.flatnonzero(mask & (stream.frames >= start) & (stream.frames+delay <= end)):
    slots[stream.frames[i]+delay-start].append(float(z[i]))
  return tuple(tuple(sorted(r)) for r in slots)


def schedules(a, b, decision, start, end, delay):
  if delay not in (2, 3, 5):
    raise ValueError("Unknown primary delay")
  base = deliveries(a, decision.prior, decision.primary_z, start, end, delay)
  plans = {"prior": base}
  for mode in MODES[1:]:
    mask = decision.new if mode == "extra" else decision.confirmed
    extra = deliveries(b, mask, decision.focus_z, start, end, delay+int(mode == "late"))
    plans[mode] = tuple(tuple(sorted(x+y)) for x, y in zip(base, extra, strict=True))
  return plans
