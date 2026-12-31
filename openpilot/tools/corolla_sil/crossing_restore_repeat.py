"""Adversarial fault patterns for the R44 desktop experiment. Ground truth only enters scoring."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from openpilot.tools.corolla_sil import crossing_passage_score, crossing_restore as sim, crossing_restore_score as score
from openpilot.tools.corolla_sil import moving_trace, recovery_single

PATTERNS = {"stale": 0, "single": 2, "double": 3}


def overlay(current, held):
  """Repeat the previous registered estimate. The synthetic stereo stream is still current."""
  a, b = current.original, held.original
  frame = replace(a.original, buffer=b.original.buffer, short=b.original.short, long=b.original.long)
  return sim.Packet(replace(a, original=frame, corners=b.corners), held.patches, True)


class Source:
  def __init__(self, source, name):
    self.source, self.scene = source, source.scene
    self.period = PATTERNS[name]
    self.held = None

  def capture(self, i, travel):
    reading = self.source.capture(i, travel)
    if i < sim.CUT:
      self.held = reading
    elif not self.period:
      if self.held is None:
        raise ValueError("Need the pre-interruption observation")
      return overlay(reading, self.held)
    elif (i-sim.CUT) % self.period == 0:
      lost = sim.loss.remove(reading)
      return sim.Packet(lost.original, lost.patches, False)
    return sim.Packet(reading.original, reading.patches, True)


def designs():
  for name in PATTERNS:
    for cm in sim.study.CM if name == "stale" else (240,):
      for kind in ("still", *sim.study.WALK):
        for mode in (("guard",) if name == "stale" else ("base", "guard")):
          yield name, cm, kind, mode


def batch(pair, root):
  archive, records, cache = {"base": [], "guard": []}, {}, {}
  refs = sim.references(pair, root)
  for name, cm, kind, mode in designs():
    start = 0 if kind == "still" else round(10*float(refs[cm, kind, "lost"]["start"]))
    source = Source(sim.study.scene(cm, start, kind, cache), name)
    forecast = sim.cautious if mode == "guard" else sim.close.combined
    idx, live = sim.margin.obtain(source, pair, archive[mode], forecast=forecast, observer=sim.Live)
    records[name, cm, kind, mode] = start, idx, live.frames, live.sent
    print(*pair, name, cm, kind, mode, idx, flush=True)
  return pair, archive, records


def audit(pair, mode, name, trace, frames, sent, source, end):
  result, inputs = trace
  delay = pair[1]
  _, motion = sim.close.compare.check(trace, pair, "margin", frames, sent)
  expected_loss = {"stale": set(), "single": set(range(150, 351, 2)), "double": set(range(150, 351, 3))}[name]
  for i, packet in enumerate(frames):
    raw = source.capture(i, result.cols["x"][10*i])
    fresh = sim.Packet(raw.original, raw.patches, True)
    if name == "stale" and i >= 150:
      before, after = frames[149], packet.original.original
      if (not packet.valid or packet.patches != before.patches or packet.original.corners != before.original.corners
          or packet.original.optical != raw.original.optical
          or replace(after, buffer=0, short=0., long=0.) != sim.loss.remove(raw).original.original
          or any(getattr(after, k) != getattr(before.original.original, k) for k in ("buffer", "short", "long"))):
        raise ValueError("Unexpected frozen data")
    elif i in expected_loss:
      missing = sim.loss.remove(raw)
      if packet != sim.Packet(missing.original, missing.patches, False):
        raise ValueError("Unexpected data in missing slot")
    elif packet != fresh:
      raise ValueError("Changed the recovered packet")
  changes, active = [], []
  for j, item in enumerate(inputs):
    n = j//2-delay
    if item.degraded != (n in expected_loss or n-1 in expected_loss):
      raise ValueError("Unexpected state at receipt")
    state = [result.cols[k][5*j] for k in ("x", "vEgo", "aEgo")]
    normal, stop = sim.close.combined(item, *state)
    guarded, flag = sim.cautious(item, *state)
    if stop != flag or guarded > normal:
      raise ValueError("Forecast exceeded baseline")
    if item.degraded and j/20. <= end+1e-9:
      active.append(j)
    if mode == "guard" and normal != guarded:
      changes.append(j)
  first = changes[0] if changes else None
  info = {"gated": len(active), "change_s": first/20. if first is not None and first/20. <= end+1e-9 else None,
          "modified": sum(j/20. <= end+1e-9 for j in changes), "motion_s": sim.study.prior.old.first(motion, end)}
  return info, first


def table(data):
  pair, archive, cases = data
  cache, rows = {}, []
  if set(cases) != set(designs()):
    raise ValueError("Incomplete challenges")
  for name, cm, kind, mode in designs():
    start, idx, frames, sent = cases[name, cm, kind, mode]
    trace = archive[mode][idx]
    result, steps = trace
    source = sim.study.scene(cm, start, kind, cache)
    stats = crossing_passage_score.timing(trace, source.scene.gt, cm, start, kind)
    end = float(stats["contact_s"] or 35.)
    info, change = audit(pair, mode, name, trace, frames, sent, source, end)
    if name != "stale" and mode == "guard":
      base = archive["base"][cases[name, cm, kind, "base"][1]]
      score.match(base, trace, change)
    _, number, old, choices = cases[name, cm, "still", mode]
    control, inputs = archive[mode][number]
    same = None
    if kind != "still":
      until = start+1+pair[1]
      recovery_single.check_prefix(result, control, until/10.)
      if frames[:start+1] != old[:start+1] or sent[:until] != choices[:until] or steps[:2*until] != inputs[:2*until]:
        raise ValueError("Anticipated a person moving")
      n = int(end*20.+1e-8)+1
      same = int(steps[:n] == inputs[:n])
    held = min(frames[sim.CUT-1].patches, key=lambda p: p.line, default=None)
    rows.append({"plant": pair[0], "delay": pair[1], "cm": cm, "kind": kind, "start": start/10., "fault": name,
                 "mode": mode, "run": idx+1, "same_inputs": same,
                 "last_patch_m": held.line if held else None, "last_radius_m": held.radius if held else None, **info, **stats})
  return rows


def run(pair, root):
  return table(batch(pair, root))


def write(out, groups):
  rows = []
  for pair, group in zip(sim.study.PAIRS, groups, strict=True):
    if len(group) != 21 or any((r["plant"], r["delay"]) != pair for r in group):
      raise ValueError("Incomplete paired tests")
    rows.extend(group)
  out.mkdir(parents=True, exist_ok=True)
  moving_trace.write(out/"crossing_restore_repeat.csv", rows)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  with ProcessPoolExecutor(args.jobs) as pool:
    futures = [pool.submit(run, pair, args.reports) for pair in sim.study.PAIRS]
    write(args.out, (f.result() for f in futures))


if __name__ == "__main__":
  main()
