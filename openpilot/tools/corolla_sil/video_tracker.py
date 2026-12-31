"""Offline, causal association of anonymous detections in one fixed pixel coordinate system.

IDs are local to a single sequence. The only outputs are labels on current detections.
No appearance features, ground truth, image synthesis, camera calibration or vehicle inputs.
"""
from dataclasses import dataclass
import math

import numpy as np

METHODS = ("greedy", "bridge", "guarded")
HIGH = .50
LOW = .25
MIN_IOU = .30
GAP_SECONDS = .25
GUARD_IOU = .50
GUARD_MARGIN = .10


def _boxes(boxes: np.ndarray) -> np.ndarray:
  boxes = np.asarray(boxes, dtype=float)
  if boxes.shape == (0,):
    return boxes.reshape(0, 4)
  if boxes.ndim != 2 or boxes.shape[1] != 4 or not np.isfinite(boxes).all() or np.any(boxes[:, 2:] < boxes[:, :2]):
    raise ValueError("Expected finite N x 4 xyxy boxes with ordered corners")
  return boxes


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  """Pairwise IoU of half-open xyxy rectangles, shape (len(a), len(b)). Empty area scores zero."""
  a, b = _boxes(a), _boxes(b)
  size = np.minimum(a[:, None, 2:], b[:, 2:]) - np.maximum(a[:, None, :2], b[:, :2])
  intersection = np.maximum(size, 0.).prod(axis=2)
  union = (a[:, 2:] - a[:, :2]).prod(axis=1)[:, None] + (b[:, 2:] - b[:, :2]).prod(axis=1) - intersection
  return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0.)


@dataclass
class _Track:
  frame: int
  box: np.ndarray
  last_high: int
  high_count: int = 1
  velocity: np.ndarray | None = None  # center displacement in pixels per frame

  def predict(self, frame: int) -> np.ndarray:
    if self.velocity is None:
      return self.box
    return self.box + np.tile(self.velocity, 2) * (frame - self.frame)

  def observe(self, frame: int, box: np.ndarray, high: bool) -> None:
    step = (box - self.box).reshape(2, 2).mean(axis=0) / (frame - self.frame)
    self.velocity = step if self.velocity is None else (self.velocity + step) * .5
    self.frame, self.box = frame, box.copy()
    if high:
      self.high_count += 1
      self.last_high = frame


def _unambiguous(overlap: np.ndarray, scores: np.ndarray) -> np.ndarray:
  """Check raw IoU against every live track and every usable box before either pass."""
  values = np.where(scores >= LOW, overlap, 0.)
  keep = values >= GUARD_IOU
  # Only a unique maximum can beat the runner-up by a positive margin.
  # Tolerate floating-point roundoff at exactly 0.10.
  if values.shape[1] > 1:
    other_box = np.partition(values, -2, axis=1)[:, -2]
    keep &= values - other_box[:, None] >= GUARD_MARGIN - 1e-12
  if values.shape[0] > 1:
    other_track = np.partition(values, -2, axis=0)[-2, :]
    keep &= values - other_track >= GUARD_MARGIN - 1e-12
  return keep


class Tracker:
  def __init__(self, method: str, fps: float):
    if method not in METHODS or not math.isfinite(fps) or fps <= 0.:
      raise ValueError("Expected a supported method and positive finite frame rate")
    self.method = method
    self.max_missing = math.floor(GAP_SECONDS * fps) if method != "greedy" else 0
    self.frame = 0
    self.next_id = 1
    self.tracks: dict[int, _Track] = {}

  def update(self, frame: int, boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Call for every frame starting at one. Return IDs in detection order, -1 when unused."""
    if not isinstance(frame, (int, np.integer)) or isinstance(frame, bool) or frame != self.frame + 1:
      raise ValueError("Expected consecutive frames starting at 1, including empty frames")
    boxes = _boxes(boxes)
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(boxes),) or not np.isfinite(scores).all() or np.any(boxes[:, 2:] == boxes[:, :2]):
      raise ValueError("Expected positive-area detections with one finite score each")
    self.frame = int(frame)
    self.tracks = {k: tr for k, tr in self.tracks.items() if self.frame - tr.frame - 1 <= self.max_missing}
    ids = np.full(len(boxes), -1, dtype=np.int64)
    high = scores >= HIGH
    if self.tracks and len(boxes):
      keys = sorted(self.tracks)
      tracks = [self.tracks[k] for k in keys]
      overlap = iou_matrix(np.stack([tr.box for tr in tracks]), boxes)
      priority = overlap
      stages = [high]
      if self.method != "greedy":
        prediction = iou_matrix(np.stack([tr.predict(self.frame) for tr in tracks]), boxes)
        missed = np.array([self.frame - tr.frame - 1 for tr in tracks])
        # Either location can qualify. Prefer predicted overlap and more recent tracks.
        priority = np.maximum(prediction, .9 * overlap) / (1. + .1 * missed[:, None])
        overlap = np.maximum(overlap, prediction)
        stages.append((scores >= LOW) & ~high)
        if self.method == "guarded":
          # Consecutive high-scoring associations keep the bridge rule. A weak box
          # cannot refresh the clock or count toward the two required high scores.
          confirmed = np.array([tr.high_count >= 2 and self.frame - tr.last_high <= self.max_missing for tr in tracks])
          allow = high & (missed[:, None] == 0)
          allow |= _unambiguous(overlap, scores) & (high | confirmed[:, None])
          overlap = np.where(allow, overlap, 0.)

      available = np.ones(len(keys), dtype=bool)
      for stage in stages:
        rows, cols = np.nonzero((overlap >= MIN_IOU) & stage & available[:, None])
        # Stable row-major ties prefer lower track IDs, then earlier input detections.
        for index in np.argsort(-priority[rows, cols], kind="stable"):
          i, j = rows[index], cols[index]
          if available[i] and ids[j] == -1:
            ids[j] = keys[i]
            available[i] = False
            tracks[i].observe(self.frame, boxes[j], bool(high[j]))

    # Start tracks only after both passes. No low score can seed a track.
    for j in np.flatnonzero(high & (ids == -1)):
      ids[j] = self.next_id
      self.tracks[self.next_id] = _Track(self.frame, boxes[j].copy(), last_high=self.frame)
      self.next_id += 1
    return ids
