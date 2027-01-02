"""Reconstruct temporary and confirmed reactions independently on the delayed receipt timeline."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from openpilot.tools.corolla_sil import bound_report, crossing_fresh_pause_score as prior, crossing_fresh_window as test
from openpilot.tools.corolla_sil import crossing_restore as sim, crossing_restore_score as check, moving_trace


def events(frames):
  surfaces = [{p.key: p.radius for p in f.patches} for f in frames]
  gone, confirmed = [], []
  for i, f in enumerate(frames):
    if not i or not f.valid or not frames[i-1].valid:
      continue
    if any(100*k[1] > f.header.registered_cm for k in surfaces[i-1].keys()-surfaces[i].keys()):
      gone.append(i)
    if i < 4 or not frames[i-2].valid:
      continue
    for key in surfaces[i].keys() & surfaces[i-1].keys() & surfaces[i-2].keys():
      if key in surfaces[i-3] or any(key[1]*100 <= h.header.registered_cm for h in frames[i-2:i+1]):
        continue
      start = next((j for j in (i-4, i-5) if j >= 0 and key in surfaces[j]), None)
      if start is None or not all(x.valid for x in frames[start:i+1]):
        continue
      before = surfaces[start][key]
      if before-surfaces[i-2][key] <= .5*(i-2-start) and all(before-s[key] >= .1-1e-9 for s in surfaces[i-2:i+1]):
        confirmed.append(i)
        break
  return gone, prior.triggers(frames), confirmed


def schedule(mode, gone, returned, confirmed):
  spans = {"early": ((gone, 2), (returned, 10)), "confirm": ((confirmed, 10),), "return": ((returned, 10),), "hidden": ()}
  return {i for steps, length in spans[mode] for start in steps for i in range(start, start+length)}


def table(data, root):
  pair, archive, cases = data
  refs = {(int(r["cm"]), r["mode"], r["kind"]): r for r in bound_report.read(root/"crossing_fresh_pause.csv")
          if (r["plant"], int(r["delay"])) == pair}
  rows, cache = [], {}
  for key in product(sim.study.CM, test.MODES, test.KINDS):
    cm, mode, kind = key
    start, idx, frames, sent = cases[key]
    source = test.scene(cm, start, kind, cache)
    if kind == "three":
      clean = test.scene(cm, start, "false", cache)
      prior.truth(clean, start, "false", True)
      k = start+5
      if (not (source.scene.gt == clean.scene.gt).all() or source.geometry[:k] != clean.geometry[:k]
          or source.geometry[k+1:] != clean.geometry[k+1:] or source.geometry[k][0] != clean.geometry[k][0]
          or source.geometry[k][1] != clean.geometry[k-1][1]):
        raise ValueError("Unexpected three-frame shift")
    else:
      prior.truth(source, start, kind, True)
    trace = archive[idx]
    result, inputs = trace
    stats = prior.score.timing(trace, source.scene.gt, cm, start+10, kind)
    end = float(stats["contact_s"] or 35.)
    prior.wheel.evidence(frames, result, pair[1], test.pause.TRIAL, end, source)
    times = events(frames)
    hold = schedule(mode, *times)
    info = prior.checks.audit(pair, trace, frames, sent, end, hold=hold)
    base = archive[cases[cm, "hidden", kind][1]]
    first = None
    for j, item in enumerate(inputs):
      if j//2-pair[1] in hold:
        state = [result.cols[k][5*j] for k in ("x", "vEgo", "aEgo")]
        if sim.cautious(item, *state) != sim.close.combined(item, *state):
          first = j
          break
    check.match(base, trace, first)
    if kind != "still":
      check.prefix(data, key, (cm, mode, "still"), start+3)
    if kind in ("false", "three"):
      check.prefix(data, key, (cm, mode, "walk"), start+(5 if kind == "false" else 6))
    last = int(10*end+1e-8)-pair[1]
    markers = [(steps[0]+pair[1])/10. if steps and steps[0] <= last else None for steps in times]
    changed = first/20. if first is not None and first/20. <= end+1e-9 else None
    row = {"plant": pair[0], "delay": pair[1], "cm": cm, "kind": kind, "mode": mode, "start": start/10.,
           "gone_s": markers[0], "cue_s": markers[1], "confirm_s": markers[2], "change_s": changed,
           "motion_s": info["motion_s"], **stats}
    if mode in ("hidden", "return") and kind != "three":
      moving_trace.verify({k: v for k, v in row.items() if k not in ("gone_s", "confirm_s")}, refs[key])
    rows.append(row)
  return rows


def run(pair, root):
  return table(test.batch(pair), root)


def write(out, groups):
  rows = []
  for pair, group in zip(sim.study.PAIRS, groups, strict=True):
    if len(group) != 60 or any((r["plant"], r["delay"]) != pair for r in group):
      raise ValueError("Incomplete window trials")
    rows.extend(group)
  out.mkdir(exist_ok=True, parents=True)
  moving_trace.write(out/"crossing_fresh_window.csv", rows)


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
