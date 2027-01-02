"""Reconstruct visibility, independent labels, reappearance decisions and motion after the pause."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import crossing_fresh_pause as study, crossing_fresh_score as checks
from openpilot.tools.corolla_sil import crossing_fresh_wheel_score as wheel, crossing_passage_score as score
from openpilot.tools.corolla_sil import crossing_restore as sim, crossing_restore_score, moving_trace, recovery_single


def triggers(frames):
  samples = [{p.key: p.radius for p in f.patches} for f in frames]
  out = []
  for i, packet in enumerate(frames):
    if i < 2 or not packet.valid:
      continue
    for key, radius in samples[i].items():
      if key in samples[i-1] or key[1]*100 <= packet.header.registered_cm:
        continue
      j = next((k for k in (i-2, i-3) if k >= 0 and key in samples[k]), None)
      if j is None or not all(p.valid for p in frames[j:i]):
        continue
      change = samples[j][key]-radius
      if .1-1e-9 <= change <= .5*(i-j):
        out.append(i)
        break
  return out


def truth(source, start, kind, hidden):
  gt = source.scene.gt
  other = gt[gt[:, 1] == 2]
  elapsed = np.arange(len(other))-start
  steps = np.minimum(np.maximum(elapsed, 0), 2)+np.maximum(0, elapsed-12)
  stride = {"walk": .15, "run": .3}.get(kind, 0.)
  expected = np.minimum(0., -4.8+stride*steps)
  np.testing.assert_allclose(expected, other[:, 6], atol=1e-10)
  np.testing.assert_array_equal(gt, source.scene.gps_gt)
  for j, frame in enumerate(source.geometry):
    if hidden and j-start in (1, 2):
      if len(frame) != 1:
        raise ValueError("Expected gap in observations")
    else:
      x = expected[j]+(.30 if kind == "false" and j-start in (3, 4) else 0.)
      if len(frame) != 2 or abs(frame[1].left-x+.30) > 1e-9 or abs(frame[1].right-x-.30) > 1e-9:
        raise ValueError("Different motion from script")


def table(data):
  pair, archive, cases = data
  cache, rows = {}, []
  delay = pair[1]
  for key, (start, idx, frames, sent) in cases.items():
    cm, mode, kind = key
    source = study.scene(cm, start, kind, mode != "visible", cache)
    truth(source, start, kind, mode != "visible")
    trace = archive[idx]
    result, inputs = trace
    stats = score.timing(trace, source.scene.gt, cm, start+10, kind)
    end = float(stats["contact_s"] or 35.)
    wheel.evidence(frames, result, delay, study.TRIAL, end, source)
    pulses = triggers(frames)
    hold = {k for i in pulses for k in range(i, i+10)} if mode == "return" else set()
    info = checks.audit(pair, trace, frames, sent, end, hold=hold)
    if mode == "return":
      ref = archive[cases[cm, "hidden", kind][1]]
      first = None
      for j, item in enumerate(inputs):
        state = [result.cols[k][5*j] for k in ("x", "vEgo", "aEgo")]
        if j//2-delay in hold and sim.cautious(item, *state) != sim.close.combined(item, *state):
          first = j
          break
      crossing_restore_score.match(ref, trace, first)
    else:
      first = None
    if mode != "visible" and kind != "false":
      crossing_restore_score.prefix(data, key, (cm, "visible", kind), start+1)
    if kind != "still":
      control = cm, mode, "still"
      crossing_restore_score.prefix(data, key, control, start+(1 if mode == "visible" else 3))
    if kind == "false":
      # Two reappearing positions exactly match the paused walk before the false signal ends.
      crossing_restore_score.prefix(data, key, (cm, mode, "walk"), start+5)
    if mode == "hidden":
      control = archive[cases[cm, "visible", "still"][1]]
      recovery_single.check_prefix(result, control[0], (start+1+delay)/10.)
    cue = (pulses[0]+delay)/10. if pulses and (pulses[0]+delay)/10. <= end+1e-8 else None
    changed = first/20. if first is not None and first/20. <= end+1e-8 else None
    rows.append({"plant": pair[0], "delay": delay, "cm": cm, "kind": kind, "mode": mode, "start": start/10., "run": idx+1,
                 "return_s": (start+3+delay)/10. if mode != "visible" else None, "cue_s": cue, "change_s": changed,
                 "motion_s": info["motion_s"], **stats})
  return rows


def run(pair):
  return table(study.batch(pair))


def write(out, groups):
  rows = []
  for pair, group in zip(sim.study.PAIRS, groups, strict=True):
    if len(group) != 33 or any((r["plant"], r["delay"]) != pair for r in group):
      raise ValueError("Incomplete group")
    rows.extend(group)
  out.mkdir(exist_ok=True, parents=True)
  moving_trace.write(out/"crossing_fresh_pause.csv", rows)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  with ProcessPoolExecutor(args.jobs) as pool:
    write(args.out, pool.map(run, sim.study.PAIRS))


if __name__ == "__main__":
  main()
