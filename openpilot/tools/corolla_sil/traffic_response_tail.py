"""Different responses to a braking neighbor. Also inspect recorded neighbor trajectories for two extra seconds."""
import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import ngsim, traffic, traffic_delay, traffic_probe_launch
from openpilot.tools.corolla_sil import traffic_gap as gap
from openpilot.tools.corolla_sil import traffic_gap_follow as follow
from openpilot.tools.corolla_sil import traffic_gap_replay as replay
from openpilot.tools.corolla_sil import traffic_probe as probe
from openpilot.tools.corolla_sil import traffic_response as model
from openpilot.tools.corolla_sil import traffic_response_replay as study
from openpilot.tools.corolla_sil.road_eval import write
from openpilot.tools.corolla_sil.traffic_gap_story import first_touch
from openpilot.tools.corolla_sil.traffic_probe_replay import read

END = gap.COUNT+20


def move(world, alarms, parents, delay, strength):
  """Direct followers use the old .3 s full pulse. Only responses to other neighbors differ."""
  primary = {uid: t for uid, t in alarms.items() if uid not in parents}
  other = {uid: t for uid, t in alarms.items() if uid in parents}
  changed, active = follow.shift(world, primary, 3)
  if not other:
    return changed, active
  affected, extra = follow.shift(changed, other, delay)
  if strength != 1.:
    affected = replace(affected, y=changed.y+strength*(affected.y-changed.y), vy=changed.vy+strength*(affected.vy-changed.vy))
  return affected, active | extra


def heterogeneous(args, world, base, direct, delay, strength):
  ref, previous = direct, 0
  for n in range(1, gap.COUNT//4+3):
    direct_triggers = follow.triggers(world, ref.trial)
    alarms, parents = model.cascade(world, ref.world, ref.actions, direct_triggers)
    old = {(t, uid, uid in ref.parents) for uid, t in ref.alarms.items()}
    new = {(t, uid, uid in parents) for uid, t in alarms.items()}
    if old == new:
      return replace(ref, parents=parents)
    first = min(t for t, _, _ in old ^ new)
    if first < previous+4:
      raise ValueError("Feedback affected the past")
    previous = first
    changed, active = move(world, alarms, parents, delay, strength)
    packets, seen = model.update(args[0], world, changed)
    trial = base if seen is None else gap.simulate(packets, *args[1:], "quiet", "guard")
    model.verify_prefix(trial, base, seen, 3)
    ref = model.Exchange(trial, changed, alarms, active, parents, n, seen)
  raise ValueError("Unresolved response")


def extended(data, order, offsets, event):
  """Neighbor tracks only. No ego path or new responses beyond 6.5 s."""
  uid, t0 = data[event.anchor-15, :2]
  frame = int(t0)
  if frame+END+1 >= len(offsets):
    return None
  rows = order[offsets[frame]:offsets[frame+END+1]]
  rows = rows[data[rows, 0] != uid]
  k = data[rows, 1].astype(int)-frame
  right = np.minimum(rows+1, len(data)-1)
  paired = (k < END) & (right != rows) & (data[right, 0] == data[rows, 0])
  vx, vy = ((data[rows+paired, 4:6]-data[rows, 4:6])*traffic.FT/gap.DT).T
  return probe.Tracks(k, data[rows, 0].astype(int), data[rows, 4]*traffic.FT, data[rows, 5]*traffic.FT, vx, vy,
                      data[rows, 9]*traffic.FT, data[rows, 8]*traffic.FT, paired*gap.DT)


def tail(extended_world, out, delay, pulse):
  """Only already active interventions persist. Stop a clip at its first known conflict."""
  if out.conflict or not out.active:
    return {}, False
  if extended_world is None:
    return {}, True
  e = out.exchange
  alarms = {uid: e.alarms[uid] for uid in out.active}
  modified, _ = move(extended_world, alarms, e.parents, delay, pulse)
  k = modified.frame <= gap.COUNT
  if not np.array_equal(modified.y[k], e.world.y):
    raise ValueError("Extended scoring rewrote an earlier sample")
  missing = False
  pairs = set()
  for uid in alarms:
    missing |= int(modified.frame[modified.ids == uid][-1]) < END
    pairs.update(follow.secondary(modified, uid, 8.)-follow.secondary(extended_world, uid, 8.))
  times = {}
  for a, b in sorted(pairs):
    hit = first_touch(modified, a, b, 8.)
    if hit is None or hit <= 6.5:
      raise ValueError("Replay does not match the shared prefix")
    times[a, b] = hit
  return times, missing


def encode(pairs, offset):
  return "|".join(f"{a}-{b}@{t+offset:.5f}" for (a, b), t in pairs.items())


def run(data, reports):
  index = traffic_probe_launch.index(data)
  requests = read(reports/"traffic_probe_launch.csv")
  totals, examples = {}, []
  for number, (event, row) in enumerate(zip(traffic.events(data), requests, strict=True), 1):
    window = None
    for timing in traffic_delay.TIMING:
      if row[timing] != "True":
        continue
      args, _, world = replay.scenario(data, *index, event, timing)
      base = gap.simulate(*args, "quiet", "guard")
      original = replay.score(base, world, *args[-2:])
      _, direct, chain = model.solve(args, world, base, "guard", 3)
      if window is None and direct.actions:
        window = extended(data, *index, event)
      ref = study.assess(world, direct, args, original)
      cache = {}
      for mode, delay, pulse in (("coupled", 3, 1.), ("chain", 3, 1.), ("late", 8, 1.), ("weak", 3, .5), ("both", 8, .5)):
        if mode == "coupled" or not chain.parents:
          e = direct
        elif mode == "chain":
          e = chain
        else:
          e = heterogeneous(args, world, base, direct, delay, pulse)
        # Cases with no additional reaction have identical trajectories throughout the extension.
        key = mode if e.parents else "direct"
        if key not in cache:
          out = study.assess(world, e, args, original)
          late, missing = tail(window, out, delay, pulse)
          cache[key] = out, late, missing
        out, late, missing = cache[key]
        totals.setdefault((event.kind, mode), Counter()).update(
          requests=1, contact=int(bool(out.score.hit)), extra=int(bool(out.extra)), union=int(out.conflict),
          indirect=int(any(uid in e.parents and tick*.1 < out.end-probe.EPS for uid, tick in out.active.items())),
          changed_ego=int(out.score.hit != ref.score.hit), before=int(out.conflict and ref.conflict and out.end < ref.end-probe.EPS),
          after=int(out.conflict and ref.conflict and out.end > ref.end+probe.EPS), added=int(out.conflict and not ref.conflict),
          removed=int(not out.conflict and ref.conflict), extended=int(not out.conflict and bool(out.active)),
          truncated=int(missing), late=int(bool(late)), late_complete=int(bool(late) and not missing))
        if ref.extra or out.extra or late or out.score.hit != ref.score.hit:
          examples.append({"case": number, "timing": timing, "mode": mode, "ego": out.score.text(),
                           "extra": encode(out.extra, .5), "later": encode(late, 0.), "truncated": int(missing),
                           "indirect": "|".join(f"{uid}<{e.parents[uid]}@{(t+5)/10.}" for uid, t in sorted(out.active.items()) if uid in e.parents)})
    if number % 100 == 0:
      print(number, len(examples), flush=True)
  return [{"kind": k, "mode": m, **values} for (k, m), values in sorted(totals.items())], examples


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("path", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  summary, cases = run(ngsim.load(args.path), args.reports)
  write(args.out/"traffic_response_tail.csv", summary)
  write(args.out/"traffic_response_tail_cases.csv", cases)


if __name__ == "__main__":
  main()
