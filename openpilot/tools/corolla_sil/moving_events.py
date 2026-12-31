"""Offline, frame-level occupancy and alert timing for one nominal 10 Hz clip.

The inputs aggregate all actors. An active alert during occupancy counts as
coverage even if a different object triggered it. This measures timing only.
"""
import numpy as np


def _boolean(values: np.ndarray) -> np.ndarray:
  if np.ma.is_masked(values):
    raise ValueError("Expected a valid observation at every frame")
  values = np.asarray(values)
  if values.ndim != 1 or values.dtype.kind != "b":
    raise ValueError("Expected a boolean vector")
  return values


def extend(alerts: np.ndarray, hold: int) -> np.ndarray:
  """An alert at i activates frames i through i + hold inclusive, clipped to the recording."""
  alerts = _boolean(alerts)
  if isinstance(hold, bool) or not isinstance(hold, int | np.integer) or hold < 0:
    raise ValueError("Expected a nonnegative integer hold in frames")
  frames = np.arange(len(alerts))
  latest = np.maximum.accumulate(np.where(alerts, frames, -1))
  return (latest >= 0) & (frames - latest <= int(hold))


def summarize(truth: np.ndarray, alerts: np.ndarray, speed: np.ndarray, hold: int) -> tuple[dict, list[dict]]:
  """Score contiguous occupied intervals and observed active-to-inactive edges.

  Event start, end and first coverage are zero-based inclusive frame indices.
  Lag is measured from the first occupied frame visible in this clip. Events
  meeting a clip boundary are flagged and included in the counts.

  A release is scored at the first inactive frame. If clear there, occupancy
  on any of the next five frames counts as early, even if alerts resume.
  Future truth enters only this retrospective classification.
  """
  truth = _boolean(truth)
  active = extend(alerts, hold)
  if np.ma.is_masked(speed):
    raise ValueError("Expected a speed at every frame")
  speed = np.asarray(speed)
  if (active.shape != truth.shape or speed.shape != truth.shape or speed.dtype.kind not in "iuf" or
      not np.isfinite(speed).all() or np.any(speed < 0.)):
    raise ValueError("Expected aligned frames and finite nonnegative speed in m/s")

  events: list[dict] = []
  edges = np.flatnonzero(np.diff(truth, prepend=False, append=False))
  for start, stop in edges.reshape(-1, 2).tolist():
    length = stop - start
    hits = np.flatnonzero(active[start:stop])
    lag = int(hits[0]) if hits.size else None
    # Sentinels include leading, trailing and completely missed intervals.
    longest = int(np.diff(np.r_[-1, hits, length]).max()) - 1
    events.append({
      "start": start, "end": stop - 1, "frames": length,
      "left_censored": int(start == 0), "right_censored": int(stop == len(truth)),
      "first": None if lag is None else start + lag, "lag": lag,
      "covered": len(hits), "missed": length - len(hits), "longest_miss": longest,
    })

  releases = np.flatnonzero(active[:-1] & ~active[1:]) + 1
  occupied = early = censored = clear = 0
  for i in releases:
    if truth[i]:
      occupied += 1
    elif truth[i + 1:i + 6].any():
      early += 1
    elif i + 5 >= len(truth):
      censored += 1
    else:
      clear += 1

  missed, extra = truth & ~active, active & ~truth
  summary = {
    "frames": len(truth), "hold": int(hold), "alerts": int(np.count_nonzero(alerts)),
    "occupied": int(truth.sum()), "active": int(active.sum()), "covered": int((truth & active).sum()),
    "missed": int(missed.sum()), "extra": int(extra.sum()),
    "events": len(events), "missed_events": sum(e["lag"] is None for e in events),
    "late_events": sum(e["lag"] is not None and e["lag"] > 0 for e in events),
    "longest_miss": max((e["longest_miss"] for e in events), default=0),
    "releases": len(releases), "occupied_releases": occupied, "early_releases": early,
    "censored_releases": censored, "clear_releases": clear,
  }
  for group, mask in (("nearstop", speed < .1), ("slow", (.1 <= speed) & (speed < .5)), ("moving", speed >= .5)):
    summary[group + "_frames"] = int(mask.sum())
    summary[group + "_occupied"] = int((mask & truth).sum())
    summary[group + "_missed"] = int((mask & missed).sum())
    summary[group + "_extra"] = int((mask & extra).sum())
  return summary, events
