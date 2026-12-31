"""Choose new challenges from the stationary path after loss, outside any model inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import crossing_passage as study, crossing_passage_close as close, crossing_passage_loss as loss
from openpilot.tools.corolla_sil import crossing_passage_margin as margin, crossing_passage_score as score
from openpilot.tools.corolla_sil import moving_trace, recovery_single


def schedule(front, tail, kind):
  if kind not in study.WALK or not 15. < front < tail < 35.:
    raise ValueError("Invalid retiming control")
  duration = 24 if kind == "walk" else 12
  start = max(loss.CUTS["lost"], round(5*(front+tail))-duration)
  if not front < (start+duration)/10. < tail:
    raise ValueError("Selected time outside the observed interval")
  return start


def table(data, waits, store=()):
  pair, mode, traces, records = data
  if mode != "lost":
    raise ValueError("Need the time-limited observation")
  archives = {"lost": list(traces), "full": list(store)}
  output, cache = [], {}
  for cm in study.CM:
    idx = records[cm, "still", 0, "still"][0]
    control = traces[idx]
    static = study.scene(cm, 0, "still", cache)
    timing = score.timing(control, static.scene.gt, cm, 0, "still")
    for kind in study.WALK:
      start = schedule(timing["front_s"], timing["tail_s"], kind)
      source = study.scene(cm, start, kind, cache)
      received = start+1+pair[1]
      loss_tick = loss.CUTS["lost"]+pair[1]
      first = None
      for channel in ("full", "lost"):
        sample = source if channel == "full" else loss.Missing(source, "lost")
        number, live = margin.obtain(sample, pair, archives[channel], forecast=close.combined)
        trace = archives[channel][number]
        result, inputs = trace
        close.compare.check(trace, pair, "margin", live.frames, live.sent)
        wait, steps = waits[cm] if channel == "full" else control
        recovery_single.check_prefix(result, wait, received/10.)
        if inputs[:2*received] != steps[:2*received]:
          raise ValueError("Anticipated motion on retimed drive")
        if first is None:
          first = result, inputs, live.frames, live.sent
        else:
          recovery_single.check_prefix(result, first[0], loss_tick/10.)
          if (inputs[:2*loss_tick] != first[1][:2*loss_tick] or live.frames[:150] != first[2][:150] or
              live.sent[:loss_tick] != first[3][:loss_tick]):
            raise ValueError("Anticipated loss")
          loss.audit(live.frames, source, result.cols["x"], 150, 350)
        stats = score.timing(trace, source.scene.gt, cm, start, kind)
        last = float(stats["contact_s"] or 35.)
        end = int(last*20.+1e-8)+1
        identical = inputs[:end] == steps[:end]
        if identical:
          np.testing.assert_array_equal(result.cols["x"][:end*5], wait.cols["x"][:end*5])
        output.append({"plant": pair[0], "delay": pair[1], "cm": cm, "kind": kind, "start": start/10.,
                       "mode": channel, "control_front": timing["front_s"], "control_tail": timing["tail_s"],
                       "same_inputs": int(identical), "receipt_s": received/10., **stats})
        print(*pair, cm, kind, channel, start, stats["result"], flush=True)
  return output


def run(pair, root):
  return table(loss.batch(pair, root, "lost"), margin.controls(pair))


def write(out, batches):
  rows = []
  for p, group in zip(study.PAIRS, batches, strict=True):
    if len(group) != 12 or any((r["plant"], r["delay"]) != p for r in group):
      raise ValueError("Unexpected retiming group")
    rows.extend(group)
  out.mkdir(exist_ok=True, parents=True)
  moving_trace.write(out/"crossing_passage_retime.csv", rows)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  with ProcessPoolExecutor(args.jobs) as pool:
    batches = [pool.submit(run, pair, args.reports) for pair in study.PAIRS]
    write(args.out, (job.result() for job in batches))


if __name__ == "__main__":
  main()
