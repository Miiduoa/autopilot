"""Move a 1 s loss to the first exposure with lateral displacement in the R43 late crossings."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from openpilot.tools.corolla_sil import crossing_passage_score as score, crossing_restore as sim, crossing_restore_score as checks
from openpilot.tools.corolla_sil import moving_trace, recovery_single

MODES = ("full", "base", "guard")


def batch(pair):
  cache, records, archives = {}, {}, {m: [] for m in MODES}
  for cm, near in zip(sim.study.CM, sim.study.NEAR[sim.study.PAIRS.index(pair)], strict=True):
    cut = near+11
    for kind in ("still", *sim.study.WALK):
      start = 0 if kind == "still" else cut-1
      for mode in MODES:
        source = sim.Status(sim.study.scene(cm, start, kind, cache), 0 if mode == "full" else 10, cut=cut)
        forecast = sim.cautious if mode == "guard" else sim.close.combined
        idx, live = sim.margin.obtain(source, pair, archives[mode], forecast=forecast, observer=sim.Live)
        records[cm, kind, mode] = cut, start, idx, live.frames, live.sent
    print(*pair, cm, {k: len(v) for k, v in archives.items()}, flush=True)
  return pair, archives, records


def table(data, root):
  pair, archives, cases = data
  rows, cache = [], {}
  reference = {(int(r["cm"]), r["kind"]): r for r in sim.bound_report.read(root/"crossing_passage_close.csv")
               if (r["plant"], int(r["delay"])) == pair and r["kind"] in sim.study.WALK and r["mode"] == "combined" and r["group"] == "later"}
  still = checks.stationary_references(pair, root)
  for (cm, kind, mode), (cut, start, idx, frames, sent) in cases.items():
    source = sim.study.scene(cm, start, kind, cache)
    trace = archives[mode][idx]
    result, steps = trace
    received = cut+pair[1]
    motion, changes = checks.audit(trace, pair, frames, sent, source, 0 if mode == "full" else 10,
                                   mode == "guard", cut=cut, monitor=True)
    for other, channel in ((kind, "full"), ("still", mode)):
      _, _, number, old, choices = cases[cm, other, channel]
      ref, inputs = archives[channel][number]
      recovery_single.check_prefix(result, ref, received/10.)
      if frames[:cut] != old[:cut] or sent[:received] != choices[:received] or steps[:2*received] != inputs[:2*received]:
        raise ValueError("Anticipated late challenge")
    if mode == "guard":
      base = archives["base"][cases[cm, kind, "base"][2]]
      checks.match(base, trace, changes[0] if changes else None)
    stats = score.timing(trace, source.scene.gt, cm, start, kind)
    if mode == "full":
      prior = still[cm, "still", "full"] if kind == "still" else reference.pop((cm, kind))
      moving_trace.verify({"start": start/10., **stats}, prior)
    end = float(stats["contact_s"] or 35.)
    t0 = changes[0]/20. if changes and changes[0]/20. <= end+1e-8 else None
    if mode == "guard" and t0 != received/10.:
      raise ValueError("Unexpected first change")
    rows.append({"plant": pair[0], "delay": pair[1], "cm": cm, "kind": kind, "start": start/10., "mode": mode, "run": idx+1,
                 "scheduled_s": cut/10., "receipt_s": received/10., "receipt_room_m": 18.+cm/100.-float(result.cols["x"][10*received]),
                 "change_s": t0, "motion_s": sim.study.prior.old.first(motion, end), **stats})
  if reference or len(rows) != 27:
    raise ValueError("Missing late case")
  return rows


def run(pair, root):
  return table(batch(pair), root)


def write(out, groups):
  rows = []
  for pair, group in zip(sim.study.PAIRS, groups, strict=True):
    if len(group) != 27 or any((r["plant"], r["delay"]) != pair for r in group):
      raise ValueError("Incomplete late comparison")
    rows.extend(group)
  out.mkdir(parents=True, exist_ok=True)
  moving_trace.write(out/"crossing_restore_late.csv", rows)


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
