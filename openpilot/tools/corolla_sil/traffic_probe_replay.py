"""All-lane US-101 scoring and delayed observations for the desktop lateral probe."""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import ngsim, traffic, traffic_delay, traffic_probe_launch, traffic_release
from openpilot.tools.corolla_sil import traffic_probe as probe
from openpilot.tools.corolla_sil.road_eval import write
from openpilot.tools.corolla_sil.traffic import FT
from openpilot.tools.corolla_sil.traffic_intrusion import WIDTH as SPACING

MARGINS = {"base": (0., 0.), "narrow": (-.61, -1.22), "wide": (.61, 1.22)}
START = 5  # 10 Hz step from blinker to launch
DT = probe.DT


def observed(data, order, offsets, event, timing, step):
  """Relative longitudinal motion uses two delivered snapshots. No future samples, speed fields or lane labels."""
  sample = traffic_delay.clock(START+step, timing)
  i = event.anchor-20+sample.latest
  frame = int(data[i, 1])
  rows = order[offsets[frame]:offsets[frame+1]]
  rows = rows[data[rows, 0] != data[i, 0]]
  gap = sample.latest-sample.older
  old = np.maximum(rows-gap, 0)
  known = (rows >= gap) & (data[old, 0] == data[rows, 0])
  if i < gap or data[i-gap, 0] != data[i, 0]:
    raise ValueError("Missing ego history")
  xy = data[rows, 4:6]*FT - [0., data[i, 5]*FT]
  past = data[old[known], 4:6]*FT - [0., data[i-gap, 5]*FT]
  v = np.zeros_like(xy)
  v[known] = (xy[known]-past)/(gap*DT)
  # Keep the full simultaneous lane geometry, including vehicles outside both indicated lanes.
  k = np.repeat(np.arange(20), len(rows))
  origin = np.tile(np.arange(len(rows)), 20)
  projected = xy[origin]+v[origin]*(sample.age+DT*k[:, None])
  ids = rows[origin]
  return probe.Tracks(k, data[ids, 0].astype(int), *projected.T, *v[origin].T,
                      data[ids, 9]*FT, data[ids, 8]*FT, np.full(len(k), DT))


def scoring(data, order, offsets, event):
  """For scoring only. Include endpoints of new or ending tracks, never bridge different IDs."""
  start = event.anchor-20+START
  end = start+probe.STEPS
  if end >= len(data) or data[start, 0] != data[end, 0]:
    raise ValueError("Incomplete longitudinal path")
  frame = int(data[start, 1])
  rows = order[offsets[frame]:offsets[frame+probe.STEPS+1]]
  rows = rows[data[rows, 0] != data[start, 0]]
  k = data[rows, 1].astype(int)-frame
  next_row = np.minimum(rows+1, len(data)-1)
  paired = (k < probe.STEPS) & (rows < len(data)-1) & (data[next_row, 0] == data[rows, 0])
  newer = rows + paired
  x = data[rows, 4]*FT
  y = (data[rows, 5]-data[start+k, 5])*FT
  vx = (data[newer, 4]*FT-x)/DT
  vy = ((data[newer, 5]-data[start+k+paired, 5])*FT-y)/DT
  y_ego = data[start:end+1, 5]*FT
  interior = bool(np.all((y_ego >= 90.) & (y_ego <= 530.)))
  return probe.Tracks(k, data[rows, 0].astype(int), x, y, vx, vy, data[rows, 9]*FT, data[rows, 8]*FT, paired*DT), interior


@dataclass(frozen=True)
class Result:
  trace: probe.Trace
  hits: dict[str, probe.Hit | None]
  finish: str


def assess(trace, truth, origin, target):
  hits = {key: probe.overlap(trace, truth, *margins) for key, margins in MARGINS.items()}
  narrow, base, wide = (float("inf") if (hit := hits[k]) is None else hit.time for k in ("narrow", "base", "wide"))
  if narrow+1e-8 < base or base+1e-8 < wide:
    raise ValueError("Broken contact containment")
  finish = "contact" if hits["base"] else ("target" if probe.settled(trace, target) else
                                          "origin" if probe.settled(trace, origin) else "unfinished")
  return Result(trace, hits, finish)


def switched(outcome):
  tick = outcome.trace.switch
  hit = outcome.hits["base"]
  if tick is None or (hit is not None and hit.time <= tick*DT+probe.EPS):
    return None
  return (START+tick)*DT


def compare(current, baseline):
  step = current.trace.switch
  n = probe.STEPS+1 if step is None else step+1
  for attr in ("x", "vx", "ax"):
    length = n if attr != "ax" else n-1
    if not np.array_equal(getattr(current.trace, attr)[:length], getattr(baseline.trace, attr)[:length]):
      raise ValueError("Changed prefix before the return")
  if switched(current) is None and current.hits["base"] != baseline.hits["base"]:
    raise ValueError("Post-contact change in first contact")


def example(number, kind, timing, status, gap, x0, origin, target, late, outcomes, observe):
  row = {"case": number, "kind": kind, "timing": timing, "scope": status, "old_gap_m": gap,
         "initial_offset_m": x0-origin, "late_s": late}
  commit = outcomes["commit"]
  row["initial_vx_mps"] = float(commit.trace.vx[0])
  progress = latest = toward = back = None
  if late is not None and (commit.hits["base"] is None or commit.hits["base"].time > late-START*DT+probe.EPS):
    step = round(late/DT)-START
    latest = traffic_delay.clock(step+START, timing).latest*DT
    x, v = commit.trace.x[step], commit.trace.vx[step]
    progress = float((x-origin)/(target-origin))
    packet = observe(step)
    toward, back = (probe.overlap(probe.predict(x, v, goal, 20), packet, .25, 1.) is not None for goal in (target, origin))
  row.update(sample_s=latest, progress=progress, target_risk=toward, origin_risk=back)
  for mode, result in outcomes.items():
    h = result.hits["base"]
    if mode not in ("stay", "commit"):
      row[mode+"_s"] = switched(result)
    row.update({mode+"_hit_s": h.time+START*DT if h else None, mode+"_id": "|".join(map(str, h.ids)) if h else None,
                mode+"_end": result.finish})
  return row


def stats(outcomes, gap, late):
  base = outcomes["commit"].hits["base"]
  staying = outcomes["stay"].hits["base"]
  for name, r in outcomes.items():
    hit = r.hits["base"]
    change = switched(r)
    yield name, Counter(requests=1, old_close=int(gap <= 2.), late=int(late is not None),
                        switched=int(change is not None), contact=int(bool(hit)),
                        narrow=int(bool(r.hits["narrow"])), wide=int(bool(r.hits["wide"])),
                        hit_after_old_window=int(hit is not None and hit.time > 2.+probe.EPS),
                        hit_despite_gap=int(hit is not None and gap > 2.),
                        avoided_vs_commit=int(base is not None and hit is None), added_vs_commit=int(base is None and hit is not None),
                        added_vs_stay=int(staying is None and hit is not None), avoided_vs_stay=int(staying is not None and hit is None),
                        target=int(r.finish == "target"), origin=int(r.finish == "origin"), unfinished=int(r.finish == "unfinished"))


def read(path):
  with path.open(newline="") as f:
    return list(csv.DictReader(f))


def run(data, launches, *, measured=False):
  order, offsets = traffic_probe_launch.index(data)
  old = traffic_delay.saved("traffic.csv")
  summary = {}
  examples = []
  for number, (event, row) in enumerate(zip(traffic.events(data), launches, strict=True), 1):
    ref = old[number, "absent"]
    if (int(row["case"]) != number or event.kind != row["kind"] or ref["kind"] != row["kind"] or
        row["eligible"] != str(bool(ref["request_s"]))):
      raise ValueError("Invalid event mapping")
    origin, target = ((k-.5)*SPACING for k in (event.lane, event.target))
    x0 = float(data[event.anchor-20+START, 4]*FT)
    earlier = data[event.anchor-20, 4]*FT
    velocity = float(np.clip((x0-earlier)/.5, -1.5, 1.5)) if measured else 0.
    gap = float(ref["gap_min"])
    shared: dict[str, Result] = {}
    truth, interior = scoring(data, order, offsets, event)
    for timing in traffic_delay.TIMING:
      bits = int(row[timing+"_mask"], 16)
      held = tuple(bool(bits & (1 << (n//2))) for n in range(41))
      issued = row["eligible"] == "True" and not held[2*START]
      warning = held[2*START::2]
      late = next(((j+START)/10. for j, used in enumerate(warning) if j and issued and used), None)
      if (traffic_probe_launch.mask(held) != row[timing+"_mask"] or str(issued) != row[timing]
          or row[timing+"_late_s"] != (str(late) if late is not None else "")):
        raise ValueError("Launch or later warnings changed")
      if not issued:
        continue

      def observe(j, e=event, t=timing):
        return observed(data, order, offsets, e, t, j)

      # Two timing-independent reference paths. Truth never enters the trajectory generator.
      if not shared:
        for m in ("stay", "commit"):
          shared[m] = assess(probe.feedback(x0, origin, target, m, warning, observe, v0=velocity), truth, origin, target)
      outcomes = shared.copy()
      for m in ("return", "clear", "checked"):
        path = probe.feedback(x0, origin, target, m, warning, observe, v0=velocity)
        outcomes[m] = assess(path, truth, origin, target) if path.switch is not None else shared["commit"]
        compare(outcomes[m], shared["commit"])
      hit = shared["commit"].hits["base"]
      status = ("edge" if not interior else "offset" if abs(x0-origin) >= SPACING/2 else
                "initial" if hit is not None and hit.time <= probe.EPS else "interior")
      for mode, counts in stats(outcomes, gap, late):
        for scope in ("all", status):
          summary.setdefault((event.kind, timing, scope, mode), Counter()).update(counts)
      if (number in traffic_release.EXAMPLES or late is not None or any(v.hits["base"] is not None for v in outcomes.values())):
        examples.append(example(number, event.kind, timing, status, gap, x0, origin, target, late, outcomes, observe))
    if number % 100 == 0:
      print(number, len(examples), flush=True)
  rows = [{"kind": k, "timing": t, "scope": s, "mode": m, **v} for (k, t, s, m), v in sorted(summary.items())]
  return rows, examples


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("path", type=Path)
  parser.add_argument("--launch", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  data, launches = ngsim.load(args.path), read(args.launch)
  for suffix in ("", "_velocity"):
    rows, examples = run(data, launches, measured=bool(suffix))
    write(args.out / f"traffic_probe{suffix}.csv", rows)
    write(args.out / f"traffic_probe{suffix}_cases.csv", examples)


if __name__ == "__main__":
  main()
