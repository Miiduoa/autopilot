"""Continuous, matched rear-driver projections. No state resets after either stop."""
import math

import numpy as np

from openpilot.tools.corolla_sil import crossing_tail_driver as driver

DT = driver.rear.DT
EPS = 1e-9


def at(lead, rear, gaps, t):
  """Trapezoid through the last partial interval, consistent with the rear contact oracle."""
  i = min(math.floor(t/DT+1e-10), len(lead)-2)
  if i < 0 or t > (len(lead)-1)*DT+EPS:
    raise ValueError("Gap requested beyond observation")
  h = t-i*DT
  v = lead[i]-rear[i]
  a = (lead[i+1]-rear[i+1]-v)/DT
  return float(gaps[i]+h*(v+.5*a*h))


def event(a, b):
  return {(False, False): "clear", (True, False): "spread", (False, True): "guard", (True, True): "both"}[
    a[2] is not None, b[2] is not None]


def window(records, change, ends):
  """Start from absolute time zero. Compare minimum gaps through the earliest contact on either side."""
  begin = round(change/DT)
  shared = min(ends)
  if (len(records) != 2 or len(ends) != 2 or not 0. < change < shared or
      abs(change-begin*DT) > EPS or not np.isfinite(ends).all()):
    raise ValueError("Invalid synchronization")
  histories = []
  for (lead, rear, gaps), end in zip(records, ends, strict=True):
    if (len(lead)-1)*DT < end-EPS or len(lead) != len(rear) or len(lead) != len(gaps):
      raise ValueError("Incomplete driver history")
    histories.append((lead, rear, gaps))
  pre = driver.segment(*histories[0], 0, change)
  fields = {"pre_min_m": pre[0], "pre_time_s": pre[1], "pre_kph": pre[2], "change_m": None, "event": "early"}
  if pre[2] is not None:
    return fields
  fields["change_m"] = histories[0][2][begin]
  # Per-arm first event by the earlier front deadline. Each arm stops at its own first contact.
  own = [driver.segment(*r, begin, shared) for r in histories]
  fields["event"] = event(*own)
  # Synchronized minimum and endpoint: stop BOTH comparisons as soon as any front or rear contact occurs.
  cutoff = min([shared]+[time for _, time, kph in own if kph is not None])
  fields["paired_end_s"] = cutoff
  for name, r, end, value in zip(("spread", "guard"), histories, ends, own, strict=True):
    _, time, kph = value
    hit = time if kph is not None else None
    closest = value if cutoff == shared or hit == cutoff else driver.segment(*r, begin, cutoff)
    final = at(*r, cutoff)
    if (final < -EPS or closest[0] > final+EPS or
        (hit is not None and (hit > shared+EPS or abs(at(*r, hit)) > EPS))):
      raise ValueError("Invalid contact or shared endpoint")
    fields.update({name+"_hit_s": hit, name+"_kph": kph, name+"_min_m": closest[0],
                   name+"_min_s": closest[1], name+"_end_m": max(0., final)})
    # The longer observation is descriptive only. No comparison after the common front deadline.
    if end > shared+EPS and hit is None:
      later = driver.segment(*r, begin, end)
      if later[0] > value[0]+EPS or (later[2] is not None and later[1] <= shared):
        raise ValueError("Mismatched unpaired continuation")
      fields.update({"longer": name, "full_min_m": later[0], "full_time_s": later[1], "full_kph": later[2]})
  fields["loss_m"] = fields["spread_min_m"]-fields["guard_min_m"]
  return fields


def rows(speeds, change, ends):
  """Use only through the first front contact, including the tick required for interpolation."""
  leads = [v[:math.ceil(end/DT-1e-10)+1] for v, end in zip(speeds, ends, strict=True)]
  x = [driver.distance(v) for v in leads]
  split = round(change/DT)
  np.testing.assert_array_equal(leads[0][:split+1], leads[1][:split+1])
  for method, lag, cap, gap in driver.grid():
    histories = []
    for v, front in zip(leads, x, strict=True):
      speed = driver.follow(v, method, lag, cap, gap)
      histories.append((v, speed, gap+front-driver.distance(speed)))
    a, b = histories
    n = min(len(a[1]), len(b[1]), split+round(lag/DT)+1)
    if not np.array_equal(a[1][:n], b[1][:n]) or not np.array_equal(a[2][:split+1], b[2][:split+1]):
      raise ValueError("Rear motion diverged before seeing a change")
    yield {"driver": method, "lag_s": lag, "cap": cap, "initial_m": gap, **window(histories, change, ends)}
