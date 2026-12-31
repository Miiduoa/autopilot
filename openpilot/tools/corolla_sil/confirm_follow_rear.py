"""Offline 100 Hz rear histories paired to two fixed SIL trajectories."""
from itertools import product
import math

import numpy as np

from openpilot.tools.corolla_sil import pace_follow_rear as old

DT = old.DT
EPS = 1e-9
END = 35.
NAMES = ("margin", "confirm")
# The existing rear comparison calls its first and second trajectories roll and close.
ALIASES = ("roll", "close")


def designs(cm):
  for group, lags, caps, gaps, targets in (
    ("standard", old.driver.REACTIONS, old.driver.CAPS, old.driver.GAPS, (0., 1.5)),
    ("gentle", (.5, 1.), (.65, .75), old.driver.GAPS, (0., 1.5)),
    ("late", (2.5, 2.75, 3.), (1.5, 2.5), (12., 13.5, 15., 16., 18., 20.), (0., 1.5, .5)),
  ):
    if group != "late" or cm == 900:
      for config in product(lags, caps, gaps, targets):
        yield group, *config


def curves(lead, settings):
  """Batch independent followers across columns. A zero target selects speed copying without gap feedback."""
  if lead.ndim != 1 or not len(lead) or not np.isfinite(lead).all() or min(lead) < 0. or lead[0] <= 0. or not settings:
    raise ValueError("Expected forward travel with a positive initial speed and at least one rear configuration")
  lag, cap, initial, target = np.asarray([r[1:] for r in settings], dtype=float).T
  ticks = np.rint(lag/DT).astype(int)
  if (not np.isfinite((lag, cap, initial, target)).all() or min(ticks) < 1 or np.max(np.abs(ticks*DT-lag)) > EPS
      or min(cap) <= 0. or min(target) < 0. or min(initial-target) <= 0.):
    raise ValueError("Invalid delay, deceleration limit or gap")
  gain = old.driver.GAIN*(target > 0.)
  headway = (initial-target)/lead[0]
  columns = np.arange(len(settings))
  speed = np.empty((len(lead), len(settings)))
  gaps = np.empty_like(speed)
  speed[0], gaps[0] = lead[0], initial
  for i in range(1, len(lead)):
    j = np.maximum(0, i-ticks)
    desired = target+headway*speed[j, columns]
    wanted = lead[j]+gain*(gaps[j, columns]-desired)
    speed[i] = np.minimum(speed[i-1]+DT*old.driver.rear.ACCEL, np.maximum(0., np.maximum(speed[i-1]-DT*cap, wanted)))
    gaps[i] = gaps[i-1]+.5*DT*(lead[i]+lead[i-1]-speed[i]-speed[i-1])
  return speed.T, gaps.T


def cost(speed, start, end):
  """Only integrals up to end, including a possible fractional last interval. Stops require reaching zero."""
  last = math.floor(end/DT+1e-10)
  if not 0 <= start <= last < len(speed) or end > (len(speed)-1)*DT+EPS:
    raise ValueError("Incomplete observation of follower")
  v = speed[start:last+1]
  loss = np.maximum(0., -np.diff(v))
  total = float(loss.sum())
  peak = float(loss.max(initial=0.)/DT)
  braking = float((loss >= .5*DT-1e-12).sum())*DT
  stops = np.flatnonzero((v[:-1] > 0.) & (v[1:] == 0.))
  remain = end-last*DT
  if remain > 1e-12:
    decel = max(0., float((speed[last]-speed[last+1])/DT))
    total += decel*remain
    peak = max(peak, decel)
    braking += remain if decel >= .5-1e-10 else 0.
  return {"peak": peak, "loss": total, "brake_s": braking, "stops": len(stops),
          "stop_s": (start+1+int(stops[0]))*DT if len(stops) else None}


def score(records, change, setting):
  group, lag, cap, gap, target = setting
  # One prefix from t=0. For gap and brake costs, synchronize at the earliest contact in either arm.
  info = old.compare(records, change, END, lag)
  prior = info["pre_kph"] is not None
  event = "+".join(name for name, alias in zip(NAMES, ALIASES, strict=True) if info[alias+"_hit_s"] is not None)
  tick = round(change/DT)
  result = {"group": group, "lag_s": lag, "cap": cap, "initial_m": gap, "target_m": target,
            "event": "early" if prior else event or "clear", "pre_min_m": info["pre_min_m"], "pre_s": info["pre_s"],
            "pre_kph": info["pre_kph"], "change_m": info["use_m"], "rear_mps": info["rear_mps"], "cut_s": info["cut_s"]}
  for name, alias in zip(NAMES, ALIASES, strict=True):
    _, speed, _ = records[alias]
    for suffix in ("hit_s", "kph", "min_m", "end_m"):
      result[f"{name}_{suffix}"] = info[f"{alias}_{suffix}"]
    effort = cost(speed, tick, info["cut_s"]) if not prior else {}
    for key in ("peak", "loss", "brake_s", "stops", "stop_s"):
      result[f"{name}_{key}"] = effort.get(key)
  return result


def project(leads, change, cm):
  settings = list(designs(cm))
  traces = [curves(v, settings) for v in leads]
  for i, setting in enumerate(settings):
    records = {alias: (v, s[i], g[i]) for alias, v, (s, g) in zip(ALIASES, leads, traces, strict=True)}
    yield setting, score(records, change, setting), records


def check(records, setting, change, expected):
  """Independently replay selected examples through the previous scalar follower and contact scorer."""
  _, lag, cap, gap, target = setting
  leads = {alias: values[0] for alias, values in records.items()}
  scalar = old.histories(leads, "spacing" if target else "speed", lag, cap, gap, target or None)
  for alias, (_, speed, gaps) in scalar.items():
    np.testing.assert_allclose(speed, records[alias][1], atol=1e-10, rtol=0.)
    np.testing.assert_allclose(gaps, records[alias][2], atol=1e-9, rtol=0.)
  for field, value in score(scalar, change, setting).items():
    if isinstance(value, float):
      if abs(value-expected[field]) > 1e-8:
        raise ValueError(f"Different scalar rear metric {field}")
    elif value != expected[field]:
      raise ValueError(f"Different scalar rear event {field}")
