"""Continuous following from t=0, with exact initial-gap thresholds for delayed speed copying only."""
from itertools import product
import math

import numpy as np

from openpilot.tools.corolla_sil import crossing_tail_driver as driver, inward_tail_driver as prior

DT = prior.DT
NAMES = ("static", "roll", "close")


def spacing(lead, lag, cap, initial, jam):
  """Change the assumed distance at rest while retaining equilibrium at the initial speed and gap."""
  ticks = round(lag/DT)
  if (not all(math.isfinite(v) for v in (lag, cap, initial, jam)) or not 0. < jam < initial or cap <= 0.
      or ticks < 1 or abs(ticks*DT-lag) > 1e-10 or not len(lead) or lead[0] <= 0.):
    raise ValueError("Invalid following parameters")
  v = np.empty_like(lead, dtype=float)
  gap = np.empty_like(v)
  v[0], gap[0] = lead[0], initial
  headway = (initial-jam)/v[0]
  for i in range(1, len(v)):
    j = max(0, i-ticks)
    desired = jam+headway*v[j]
    target = lead[j]+driver.GAIN*(gap[j]-desired)
    v[i] = min(v[i-1]+DT*driver.rear.ACCEL, max(0., v[i-1]-DT*cap, target))
    gap[i] = gap[i-1]+.5*DT*(lead[i]+lead[i-1]-v[i]-v[i-1])
  return v


def histories(leads, method, lag, cap, initial, jam=None):
  records = {}
  for name, v in leads.items():
    if method == "speed":
      rear = driver.rear.follow(v, lag, cap)
    elif method == "spacing" and jam is not None:
      rear = spacing(v, lag, cap, initial, jam)
    else:
      rear = driver.follow(v, method, lag, cap, initial)
    records[name] = (v, rear, initial+driver.distance(v)-driver.distance(rear))
  return records


def compare(records, use, end, lag):
  """One common prefix. Each arm can have one event. Cross-arm minima share the earliest event deadline."""
  split = round(use/DT)
  if (set(records) not in (set(NAMES), {"roll", "close"}) or abs(use-split*DT) > 1e-9 or not 0. < use < end):
    raise ValueError("Invalid comparison")
  lead, rear, gaps = records["roll"]
  delay = round(lag/DT)
  for v, w, g in records.values():
    if (len(v) != len(w) or len(v) != len(g) or end > (len(v)-1)*DT+1e-9
        or not np.array_equal(v[:split+1], lead[:split+1]) or not np.array_equal(w[:split+delay+1], rear[:split+delay+1])
        or not np.array_equal(g[:split+1], gaps[:split+1])):
      raise ValueError("Divergence before the change or incomplete history")
  pre, early, kph = driver.segment(lead, rear, gaps, 0, use)
  fields = {"pre_min_m": pre, "pre_s": early, "pre_kph": kph, "use_m": None, "rear_mps": None, "cut_s": None}
  for name in NAMES:
    fields.update({name+suffix: None for suffix in ("_hit_s", "_kph", "_min_m", "_min_s", "_end_m")})
  if kph is not None:
    return fields
  after = {name: driver.segment(*history, split, end) for name, history in records.items()}
  cut = min([end]+[t for _, t, speed in after.values() if speed is not None])
  fields.update({"use_m": float(gaps[split]), "rear_mps": float(rear[split]), "cut_s": cut})
  for name, history in records.items():
    event = after[name]
    hit = event[1] if event[2] is not None else None
    closest = event if hit == cut or end == cut else driver.segment(*history, split, cut)
    gap = prior.at(*history, cut)
    if gap < -1e-9 or closest[0] > gap+1e-9 or (hit is not None and abs(prior.at(*history, hit)) > 1e-9):
      raise ValueError("Invalid synchronized minimum")
    fields.update({name+"_hit_s": hit, name+"_kph": event[2], name+"_min_m": closest[0], name+"_min_s": closest[1],
                   name+"_end_m": max(0., gap)})
  return fields


def bounds(leads, lag, cap, use, end):
  """Only for speed copying. Absolute positions shift without changing either velocity history."""
  reference = 1.+max((len(v)*DT*(v[0]+driver.rear.ACCEL*end)) for v in leads.values())
  traces = histories(leads, "speed", lag, cap, reference)
  pre = driver.segment(*traces["roll"], 0, use)
  if pre[2] is not None:
    raise ValueError("Insufficient reference shift")
  need = {"pre_m": reference-pre[0], "static_m": None}
  for name, history in traces.items():
    minimum, _, closing = driver.segment(*history, 0, end)
    if closing is not None or minimum > pre[0]+1e-9:
      raise ValueError("Invalid velocity-only projection")
    need[name+"_m"] = reference-minimum
  lower = max(need["pre_m"], need["roll_m"], need["static_m"] or 0.)
  need["width_m"] = max(0., need["close_m"]-lower)
  return need


def sample(leads, key, method, lag, cap, initial, jam=None):
  record = histories(leads, method, lag, cap, initial, jam)
  return {"driver": method, "lag_s": lag, "cap": cap, "initial_m": initial,
          "jam_m": (driver.JAM if jam is None else jam) if method == "spacing" else None,
          **compare(record, key["use_s"], key["end_s"], lag)}


def summary(rows, method):
  group = [r for r in rows if r["driver"] == method]
  valid = [r for r in group if r["pre_kph"] is None]
  if not valid:
    raise ValueError("No comparable histories")
  result = {"driver": method, "early": len(group)-len(valid), "eligible": len(valid),
            "min_use_m": min(r["use_m"] for r in valid), "max_use_m": max(r["use_m"] for r in valid)}
  for name in NAMES:
    present = valid[0][name+"_min_m"] is not None
    result[name+"_hits"] = sum(r[name+"_hit_s"] is not None for r in valid) if present else None
    result[name+"_min_m"] = min(r[name+"_min_m"] for r in valid) if present else None
  for a, b in (("roll", "close"), ("static", "roll"), ("static", "close")):
    tag = a+"_"+b
    losses = [r[a+"_min_m"]-r[b+"_min_m"] for r in valid if r[a+"_min_m"] is not None]
    result[tag+"_loss_cm1"] = sum(v >= .01 for v in losses) if losses else None
    result[tag+"_max_m"] = max(losses, default=None)
  return result


def analyse(key, speeds, tables):
  end = key["end_s"]
  leads = {k: v[:math.ceil(end/DT-1e-10)+1] for k, v in speeds.items()}
  grid = [sample(leads, key, *config) for config in driver.grid()]
  for method in driver.DRIVERS:
    tables["grid"].append({**key, **summary(grid, method)})
    allowed = [r for r in grid if r["driver"] == method and r["pre_kph"] is None]
    worst = min(allowed, key=lambda r: r["close_min_m"])
    tables["examples"].append({**key, "series": "grid", **worst})
  for lag, cap in product(driver.REACTIONS, driver.CAPS):
    needs = bounds(leads, lag, cap, key["use_s"], end)
    tables["bounds"].append({**key, "lag_s": lag, "cap": cap, **needs})
    if needs["width_m"] > 1e-8:
      initial = needs["close_m"]-.5*needs["width_m"]
      point = sample(leads, key, "speed", lag, cap, initial)
      if (point["pre_kph"] is not None or point["roll_hit_s"] is not None or
          point["static_hit_s"] is not None or point["close_hit_s"] is None):
        raise ValueError("Witness contradicts the contact interval")
      tables["examples"].append({**key, "series": "mid", **point})
  if key["cm"] == 240:
    for gap in (7.18, 7.20, 7.25, 7.33, 7.34):
      tables["examples"].append({**key, "series": "gap", **sample(leads, key, "speed", .5, 1., gap)})
    for jam in (.25, .30, .35, .40, .50, 1., 1.5):
      tables["examples"].append({**key, "series": "jam", **sample(leads, key, "spacing", 2., 2.5, 9., jam)})
    if not key["mps"]:
      tables["examples"].extend(perturb(key, leads))


def perturb(key, leads):
  """Hold the initial gap fixed for the 20.4 m glitch while changing one reaction parameter at a time."""
  for lag, cap in ((.4, 1.), (.6, 1.), (.5, .95), (.5, 1.05)):
    yield {**key, "series": "reaction", **sample(leads, key, "speed", lag, cap, 7.25)}
