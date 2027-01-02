"""Desktop longitudinal packet attribution and paired synthetic predictions. Never connects to a car."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import crossing_restore as sim, moving_trace, recovery_single
from openpilot.tools.corolla_sil import restore_pcm_audit as audit, restore_pcm_loop as loop, restore_pcm_stages as stages


def challenges(pair):
  """Fixed R44 representative histories with positive packets, plus matched healthy stationary controls."""
  for cm in {("slow", 2): (900,), ("slow", 5): (240, 900)}.get(pair, ()):
    kinds = ("still", *sim.study.WALK) if (pair[1], cm) == (5, 900) else ("still",)
    for kind in kinds:
      yield audit.LENGTH, cm, kind
    yield 0, cm, "still"


def compare(pair, key, start, guard, release, observe):
  n, cm, kind = key
  gt = sim.study.scene(cm, start, kind, {}).scene.gt
  k = (sim.CUT+pair[1])*10
  end = k+10*(audit.LENGTH+1)
  rows = []
  for mode in loop.MODES:
    if mode == "deep" and n == 0:
      continue
    if mode == "guard":
      result = guard
    else:
      result, _, split = observe(pair, cm, kind, start, n, mode)
      if split is None or split != release or split >= k/100.:
        raise ValueError("Different first release")
      recovery_single.check_prefix(result, guard, k/100. if mode == "deep" else split)
    motion = audit.motion(result, gt, cm)
    stop = min(float(motion["contact_s"] or 35.), float(rows[0]["contact_s"] or 35.) if rows else 35.)
    if stop < end/100.:
      raise ValueError("Early contact during the comparison")
    c = result.cols
    valid = int(stop*100+1e-8)+1
    new = c["acc_sent"] > 0.
    if not np.array_equal(new[:valid], guard.cols["acc_sent"][:valid] > 0.):
      raise ValueError("Different packet timing")
    negative = stages.first(new & (c["pcm_cmd"] < 0.), k, end)
    decel = stages.first(c["a_true"] < 0., k, end)
    cmd = stages.first(new & (c["pcm_cmd"] != guard.cols["pcm_cmd"]), 0, valid)
    diff = stages.first(np.abs(c["v_true"]-guard.cols["v_true"]) > 1e-8, 0, valid)
    v0 = float(c["v_true"][k])
    rows.append({"plant": pair[0], "delay": pair[1], "cm": cm, "kind": kind, "start": start/10., "lost_frames": n,
                 "mode": mode, "release_s": release, "probe_s": k/100., "cmd_diff_s": None if cmd is None else cmd/100.,
                 "speed_diff_s": None if diff is None else diff/100., "at_kph": v0*3.6, "target": float(c["a_target"][k]),
                 "positive": int((new & (c["pcm_cmd"] > 0.))[k:end].sum()) if n else None,
                 "negative_s": None if not n or negative is None else negative/100.,
                 "decel_s": None if not n or decel is None else decel/100.,
                 "gain_kph": (float(c["v_true"][k:end].max())-v0)*3.6 if n else None,
                 "travel_m": float(c["x"][end]-c["x"][k]), **motion})
  return rows


def run(pair, original, guarded, root, observe=loop.run):
  counts = audit.audit(pair, original, guarded, root)
  summary, detail, trials, releases = [], [], [], {}
  for cm in audit.HISTORIES:
    key = audit.key_for(cm)
    probe = observe(pair, cm, "still", 0, audit.LENGTH, "guard", end=170)
    audit.compare(probe, audit.trajectory(guarded, key))
    releases[cm] = probe[2]
    baseline = audit.trajectory(original, key)[0]
    row, steps = stages.inspect(pair, cm, probe[0], baseline, counts[cm])
    summary.append(row)
    detail.extend(steps)
  for key in challenges(pair):
    start = guarded[2][key][0]
    guard = audit.trajectory(guarded, key)[0]
    trials.extend(compare(pair, key, start, guard, releases[key[1]], observe))
  return summary, detail, trials


def write(out, batches):
  data = ([], [], [])
  for expected, (pair, batch) in zip(sim.study.PAIRS, batches, strict=True):
    if pair != expected:
      raise ValueError("Batches out of order")
    for rows, group in zip(data, batch, strict=True):
      rows.extend(group)
  out.mkdir(parents=True, exist_ok=True)
  for suffix, rows in zip(("", "_stages", "_trials"), data, strict=True):
    moving_trace.write(out/("restore_pcm"+suffix+".csv"), rows)


def example(root, out):
  """Short reproduction of the largest pulse without regenerating the complete R44 matrix."""
  pair = "slow", 5
  key = audit.key_for(900)
  result, _, split = loop.run(pair, 900, "still", 0, audit.LENGTH, "guard")
  rows = compare(pair, key, 0, result, split, loop.run)
  reference = audit.reference(root, "_guard", pair)[key]
  base = rows[0]
  moving_trace.verify({k: v for k, v in base.items() if k in reference}, reference)
  moving_trace.verify({"guard": base["result"], "fault_s": base["probe_s"], "start_kph": base["at_kph"],
                       "peak_gain_kph": base["gain_kph"], "positive": base["positive"], "negative_s": base["negative_s"]},
                      audit.reference(root, "_response", pair)[key])
  out.mkdir(parents=True, exist_ok=True)
  moving_trace.write(out/"restore_pcm_example.csv", rows)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--example", action="store_true", help=example.__doc__)
  args = parser.parse_args()
  if args.example:
    example(args.reports, args.out)
  else:
    def full():
      for pair in sim.study.PAIRS:
        original = sim.batch(pair, args.reports)
        guarded = sim.batch(pair, args.reports, guarded=True)
        yield pair, run(pair, original, guarded, args.reports)
    write(args.out, full())


if __name__ == "__main__":
  main()
