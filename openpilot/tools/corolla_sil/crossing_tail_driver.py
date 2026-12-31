"""Offline rear motion. All positions and histories originate at the first SIL tick."""
from itertools import product
import math

import numpy as np

from openpilot.tools.corolla_sil import rebound_follow as rear

REACTIONS = (.5, 1., 1.5, 2.)
CAPS = (1., 1.5, 2.5, 4.)
GAPS = (3., 6., 9., 12., 13.5, 15., 16., 18.)
DRIVERS = ("speed", "spacing")
JAM = 1.5
GAIN = .30


def grid():
  return product(DRIVERS, REACTIONS, CAPS, GAPS)


def follow(lead, driver, lag, cap, initial):
  if driver not in DRIVERS or lag not in REACTIONS or cap not in CAPS or initial not in GAPS:
    raise ValueError("Unknown rear driver")
  if lead.ndim != 1 or not len(lead) or not np.isfinite(lead).all() or np.any(lead < 0.) or lead[0] <= 0.:
    raise ValueError("Nonnegative movement with a positive starting speed required")
  if driver == "speed":
    return rear.follow(lead, lag, cap)
  # Force initial equilibrium for every gap. The delayed correction vanishes there.
  headway = (initial-JAM)/lead[0]
  ticks = round(lag/rear.DT)
  v = np.zeros(len(lead))
  diff = np.zeros_like(v)
  v[0] = lead[0]
  for i in range(1, len(v)):
    j = max(0, i-ticks)
    error = diff[j] - headway*(v[j]-v[0])
    wanted = lead[j]+GAIN*error
    v[i] = min(v[i-1]+rear.DT*rear.ACCEL, max(0., v[i-1]-rear.DT*cap, wanted))
    diff[i] = diff[i-1]+.5*rear.DT*(lead[i-1]+lead[i]-v[i-1]-v[i])
  return v


def distance(speed):
  return np.r_[0., np.cumsum(.5*rear.DT*(speed[1:]+speed[:-1]))]


def segment(lead, trail, gaps, start, end):
  """First contact or closest approach from a tick through an exact, possibly fractional endpoint."""
  last = math.floor(end/rear.DT+1e-10)
  if not (0 <= start <= last < len(lead) and end <= (len(lead)-1)*rear.DT+1e-10 and gaps[start] > 0.):
    raise ValueError("Incomplete history or prior collision")
  full = rear.measure(lead[start:last+1], trail[start:last+1], gaps[start])
  near, tick, closing = full["min_gap_m"], start*rear.DT+full["min_s"], full["closing_kph"]
  fraction = end/rear.DT-last
  if not full["contact"] and fraction > 1e-10:
    # Pack the final fraction into a full tick by scaling both speeds by its duration ratio.
    def short(v):
      return fraction*np.array([v[last], v[last]+fraction*(v[last+1]-v[last])])
    residual = rear.measure(short(lead), short(trail), gaps[last])
    if residual["min_gap_m"] < near:
      near = residual["min_gap_m"]
      tick = last*rear.DT+fraction*residual["min_s"]
      if residual["contact"]:
        closing = residual["closing_kph"]/fraction
  # Independent reconstruction from absolute positions at the selected extremum.
  i = min(math.floor(tick/rear.DT+1e-10), len(lead)-2)
  h = tick-i*rear.DT
  rel = lead[i]-trail[i]
  rate = rel+h*(lead[i+1]-trail[i+1]-rel)/rear.DT
  if abs(gaps[i]+.5*h*(rel+rate)-near) > 1e-9 or (closing is not None and abs(closing+3.6*rate) > 1e-6):
    raise ValueError("Inconsistent first contact or minimum")
  return near, tick, closing


def score(pair, first_move, activation, common, horizon):
  if not 0 < first_move < activation < common < horizon:
    raise ValueError("Unexpected timeline")
  choice = round(activation/rear.DT)
  first = round(first_move/rear.DT)
  base, add = pair
  np.testing.assert_array_equal(base[:choice+1], add[:choice+1])
  for driver, lag, cap, gap in grid():
    a, b = [follow(v, driver, lag, cap, gap) for v in pair]
    delay = round(lag/rear.DT)
    np.testing.assert_array_equal(a[:choice+delay+1], b[:choice+delay+1])
    ga, gb = [gap+distance(v)-distance(w) for v, w in ((base, a), (add, b))]
    np.testing.assert_array_equal(ga[:choice+1], gb[:choice+1])
    early, early_s, speed = segment(base, a, ga, 0, activation)
    shared = {"driver": driver, "lag_s": lag, "cap_mps2": cap, "initial_m": gap,
              "pre_min_m": early, "pre_time_s": early_s, "pre_kph": speed,
              "move_gap_m": ga[first] if speed is None or early_s > first_move else None,
              "add_gap_m": ga[choice] if speed is None else None}
    left = right = future = (None, None, None)
    change = "early"
    if speed is None:
      left = segment(base, a, ga, choice, common)
      right = segment(add, b, gb, choice, common)
      future = segment(add, b, gb, choice, horizon)
      if (right[2] is not None and right != future) or future[0] > right[0]+1e-10:
        raise ValueError("Post-contact measurement")
      change = {(False, False): "neither", (True, False): "original", (True, True): "both", (False, True): "add"}[
        left[2] is not None, right[2] is not None]
    row = {**shared, "event": change}
    for key, (minimum, time, closing) in (("base", left), ("add", right), ("extended", future)):
      row.update({key+"_min_m": minimum, key+"_time_s": time, key+"_kph": closing})
    yield row
