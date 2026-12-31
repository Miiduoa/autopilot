"""Offline ground-truth scoring for up to two crossing actors on the straight approach."""
import numpy as np

from openpilot.tools.corolla_sil.junction import LINE, at_station
from openpilot.tools.corolla_sil.junction_conflicts import ACTORS
from openpilot.tools.corolla_sil.route_turns import VEHICLE_WIDTH
from openpilot.tools.corolla_sil.sim import Result
from openpilot.tools.corolla_sil.yield_trials import first_contact
from openpilot.tools.corolla_sil.yielding import Motion

EPS = 1e-10  # same contact-time tolerance as first_contact
EDGE_EPS = 1e-8  # meters, as in first_contact's corner check


def _first(t: np.ndarray, mask: np.ndarray) -> float | None:
  ticks = np.flatnonzero(mask)
  return float(t[ticks[0]]) if ticks.size else None


def _after_stop(motion: Motion | None, stop: float | None, end: float, result: Result) -> tuple[float | None, float | None, float | None]:
  """Post-stop exposure while the actor overlaps laterally and the ego front is still short of its near edge."""
  if motion is None or stop is None or (motion.stop is not None and motion.stop > (VEHICLE_WIDTH + motion.actor.length) / 2.):
    return None, None, None
  start = max(stop, motion.center - motion.actor.half_time)
  finish = min(end, motion.center + motion.actor.half_time) if motion.stop is None else end
  if finish <= stop or start > finish:
    return None, None, None

  c, t = result.cols, result.t
  x, near = c["x"], motion.actor.bounds[0]
  initial = float(np.interp(start, t, x))
  if initial >= near - EDGE_EPS:
    return None, None, None
  # Include lateral boundary touches. The first contact caps travel even between samples.
  window = (t > stop) & (t >= start - EPS) & (t <= finish + EPS) & (t <= end) & (x < near - EDGE_EPS)
  move = _first(t, window & (c["v_true"] > 0.))
  command = _first(t, window & (c["acc_sent"] > 0.) & (c["cancel_req"] == 0.) & (c["pcm_cmd"] > 0.))
  distance = min(near, float(np.interp(finish, t, x))) - initial
  return move, command, distance


def score(truth: tuple[Motion, ...], result: Result, *, duration: float = 20.) -> dict:
  """Use a forward 100 Hz replay. Contact ties retain A+B and distinct contact types in that order.

  Times are absolute seconds. For each actor, move_s and command_s are first qualifying
  samples, including a car already moving on entry. move_m interpolates both endpoints
  of the observation interval. None means no applicable interval, 0 means no travel.
  """
  if len(truth) > 2:
    raise ValueError("Expected at most two actors")
  c, t = result.cols, result.t
  x, v = c["x"], c["v_true"]
  if duration < .5 or not t.size or not np.isclose(t[-1], duration - .01):
    raise ValueError("Incomplete simulation horizon")

  contacts = []
  for i, motion in enumerate(truth):
    when, kind = first_contact(t, x, motion)
    if when is not None:
      assert kind is not None
      contacts.append((float(when), "AB"[i], kind))
  hit = min((when for when, _, _ in contacts), default=None)
  end = hit if hit is not None else float(t[-1])
  tied = [(name, kind) for when, name, kind in contacts if when <= end + EPS]
  keep = t <= end
  stop = _first(t, keep & (v == 0.))
  restart = _first(t, keep & (t > stop) & (v > 0.)) if stop is not None else None
  crossing, kph = at_station(t, x, v, LINE)
  if crossing is not None and crossing > end:
    crossing = kph = None
  a_move, a_command, a_distance = _after_stop(truth[0] if truth else None, stop, end, result)
  b_move, b_command, b_distance = _after_stop(truth[1] if len(truth) == 2 else None, stop, end, result)
  return {
    "contact_s": hit, "contact_actor": "+".join(name for name, _ in tied) or None,
    "contact_type": "+".join(dict.fromkeys(kind for _, kind in tied)) or None,
    "impact_kph": 3.6 * float(np.interp(end, t, v)) if hit is not None else None,
    "stop_s": stop, "first_stop_gap_m": float(LINE - np.interp(stop, t, x)) if stop is not None else None,
    "restart_s": restart, "crossing_s": crossing, "crossing_kph": kph,
    "peak_decel": float((-c["a_true"][keep & (v > .3)]).max(initial=0.)),
    "terminal_stop": bool(np.all(v[t >= duration - .5] == 0.)) if hit is None else None,
    "cleared_zone": bool(x[-1] > max(actor.bounds[1] for actor in ACTORS)) if hit is None else None,
    "a_move_s": a_move, "a_command_s": a_command, "a_move_m": a_distance,
    "b_move_s": b_move, "b_command_s": b_command, "b_move_m": b_distance,
  }
