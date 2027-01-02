"""Audit speed integrations and every registration reset separately from the simulation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import crossing_fresh_score as checks, crossing_fresh_wheel as test
from openpilot.tools.corolla_sil import crossing_passage_score as score, crossing_restore as sim, crossing_restore_score, moving_trace


def verify(frames, reset):
  """Reconstruct admission and reset from the full list of as-yet delivered inputs."""
  accepted, resets, errors = [], [], []
  offsets = [p.header.registered_cm-p.wheel_cm for p in frames]
  times = [p.header.counter == i % 16 and 100*i-25 <= p.header.time_ms <= 100*i+25 for i, p in enumerate(frames)]
  for i, frame in enumerate(frames):
    previous = accepted[-5:]
    reason = "" if times[i] else "time"
    if previous and not reason:
      error = abs(offsets[i]-offsets[previous[0]])
      errors.append(error)
      if error > 12:
        reason = "pose"
        if reset and i >= 5 and all(times[i-5:i+1]):
          a, b = frames[i-5], frames[i]
          stable = all(abs(offsets[k]-offsets[m]) <= 12 for k in range(i-5, i+1) for m in range(i-5, k))
          if b.header.registered_cm-a.header.registered_cm > 12 and b.wheel_cm-a.wheel_cm > 12 and stable:
            accepted = []
            resets.append(i)
            reason = ""
    if not reason:
      accepted.append(i)
    if (frame.valid, frame.cause) != (not reason, reason):
      raise ValueError("Different registration recovery")
  return resets, errors


def odometer(result, scale):
  speed = result.cols["vEgo"][::5]
  samples = np.cumsum(np.r_[0., (speed[:-1]+speed[1:])*.025*scale])[::2]
  return np.rint(samples*100.).astype(int)


def evidence(frames, result, delay, trial, end, source):
  _, fault, length, reset, scale = trial
  until = 150+length if length is not None else len(frames)
  wheel = odometer(result, scale)
  checks.projection(frames, source, result, fault, 150, until, odometer=wheel)
  resets, _ = verify(frames, reset)
  metrics = checks.receipts(frames, delay, end, fault, 150, until)
  last = int(end*10.+1e-8)-delay
  seen = [i for i in resets if i <= last]
  post = [i for i in range(150, last+1) if not frames[i].valid]
  extra = sum(i >= until or fault == "clean" for i in post)
  first_good = next((i for i in range(1, last+1) if frames[i].valid and not frames[i-1].valid), None)
  state = {"first_valid_s": (first_good+delay)/10. if first_good is not None else None,
           "first_reset_s": (seen[0]+delay)/10. if seen else None, "resets": len(seen),
           "post_bad": len(post), "post_false": extra,
           "post_s": (post[0]+delay)/10. if post else None, "last_bad": int(not frames[last].valid)}
  return {**metrics, **state}


def table(batch, trials=test.TRIALS):
  pair, archive, cases = batch
  spec = {t[0]: t for t in trials}
  cache, rows = {}, []
  for key, (start, idx, frames, sent) in cases.items():
    name, cm, kind = key
    trace = archive[idx]
    result, inputs = trace
    source = sim.study.scene(cm, start, kind, cache)
    stats = score.timing(trace, source.scene.gt, cm, start, kind)
    end = float(stats["contact_s"] or 35.)
    info = checks.audit(pair, trace, frames, sent, end)
    health = evidence(frames, result, pair[1], spec[name], end, source)
    if spec[name][1] != "clean":
      crossing_restore_score.prefix(batch, key, ("sync", cm, kind), 150)
    same = None
    if kind != "still":
      control = name, cm, "still"
      crossing_restore_score.prefix(batch, key, control, start+1)
      n = int(end*20.+1e-8)+1
      same = int(inputs[:n] == archive[cases[control][1]][1][:n])
    rows.append({"plant": pair[0], "delay": pair[1], "case": name, "cm": cm, "kind": kind, "start": start/10.,
                 "run": idx+1, "same_inputs": same, **health, **info, **stats})
  return rows


def run(pair, root):
  return table(test.batch(pair, root))


def write(out, groups):
  rows = []
  for pair, group in zip(sim.study.PAIRS, groups, strict=True):
    if len(group) != 72 or any((r["plant"], r["delay"]) != pair for r in group):
      raise ValueError("Incomplete wheel tests")
    rows.extend(group)
  out.mkdir(exist_ok=True, parents=True)
  moving_trace.write(out/"crossing_fresh_wheel.csv", rows)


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
