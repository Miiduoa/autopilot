"""Ablate all corner-derived observations in the R43 desktop scenarios. No physical car link."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from openpilot.tools.corolla_sil import bound_report, crossing_passage as study, crossing_passage_close as close
from openpilot.tools.corolla_sil import crossing_passage_margin as margin, crossing_passage_score as score
from openpilot.tools.corolla_sil import moving_trace, recovery_single

CUTS = {"absent": 0, "lost": 150}


def remove(observation):
  sample = observation.original
  original = replace(sample.original, buffer=0, short=0., long=0.)
  return replace(observation, original=replace(sample, original=original, corners=None), patches=())


class Missing:
  """Keep stereo projections intact. Never interpret a missing range as free space."""
  def __init__(self, source, condition):
    self.source, self.cut = source, CUTS[condition]
    self.scene = source.scene

  def capture(self, i, travel):
    frame = self.source.capture(i, travel)
    return frame if i < self.cut else remove(frame)


def trials(root, pair):
  prior = [r for r in bound_report.read(root/"crossing_passage_close.csv")
           if (r["plant"], int(r["delay"])) == pair and r["mode"] == "combined"]
  for r in bound_report.read(root/"crossing_passage_margin.csv"):
    if (r["plant"], int(r["delay"])) == pair and r["mode"] == "margin" and r["group"] == "still":
      prior.append(r)
  if len(prior) != 30:
    raise ValueError("Incomplete reference")
  return sorted(prior, key=lambda r: (int(r["cm"]), float(r["start"]), r["kind"]))


def batch(pair, root, condition):
  cache, archive, records = {}, [], {}
  for r in trials(root, pair):
    cm, tag, start, kind = int(r["cm"]), r["group"], round(10*float(r["start"])), r["kind"]
    source = Missing(study.scene(cm, start, kind, cache), condition)
    idx, live = margin.obtain(source, pair, archive, forecast=close.combined)
    records[cm, tag, start, kind] = idx, live.frames, live.sent
    if kind == "still" or idx != 0:
      print(*pair, condition, cm, tag, kind, idx+1, len(archive), flush=True)
  if len(records) != 30:
    raise ValueError("Duplicate trial")
  return pair, condition, archive, records


def audit(frames, source, values, cut, last):
  count = 0
  for i, reading in enumerate(frames):
    sample, frame = reading.original, reading.original.original
    original = source.capture(i, values[i*10])
    if i < cut:
      if original != reading:
        raise ValueError("Changed before loss")
    else:
      expected = original.original.original
      if (sample.optical != original.original.optical or frame.camera != expected.camera or
          (frame.image, frame.low) != (expected.image, expected.low)):
        raise ValueError("Changed the camera")
      if (sample.corners is not None or reading.patches or frame.buffer or frame.long or frame.short):
        raise ValueError("Retained an unavailable observation")
      count += int(i <= last and sample.optical is not None)
  return count


def table(data, root):
  pair, mode, traces, records = data
  cut = CUTS[mode]
  rows, cache = [], {}
  for r in trials(root, pair):
    cm, tag, start, kind = int(r["cm"]), r["group"], round(10*float(r["start"])), r["kind"]
    source = study.scene(cm, start, kind, cache)
    idx, frames, sent = records[cm, tag, start, kind]
    result, inputs = traces[idx]
    close.compare.check(traces[idx], pair, "margin", frames, sent)
    waiting, reference, messages = records[cm, "still", 0, "still"]
    before, actions = traces[waiting]
    if start:
      receipt = start+1+pair[1]
      if (frames[:start+1] != reference[:start+1] or sent[:receipt] != messages[:receipt] or
          inputs[:2*receipt] != actions[:2*receipt]):
        raise ValueError("Anticipated lateral motion")
      recovery_single.check_prefix(result, before, receipt/10.)
    stats = score.timing(traces[idx], source.scene.gt, cm, start, kind)
    end = stats["contact_s"] if stats["contact_s"] is not None else 35.
    optical = audit(frames, source, result.cols["x"], cut, int(end*10.+1e-8)-pair[1])
    n = int(end*20.+1e-8)+1
    first = next((j for j, s in enumerate(inputs[:n]) if s.line == 18.), None)
    cleared = next((j/20. for j, s in enumerate(inputs[:n]) if first is not None and j > first and s.line != 18.), None)
    v = result.cols["v_true"]
    stop = moving_trace.first(v == 0., 100)
    go = moving_trace.first((v > 0.) & (result.t > (stop if stop is not None else 36.)), 100)
    if stop is None or stop > end or (go is not None and go > end):
      raise ValueError("Unexpected first departure")
    j = 10*(cut+pair[1])
    rows.append({"plant": pair[0], "delay": pair[1], "cm": cm, "group": tag, "start": start/10.,
                 "kind": kind, "mode": mode, "run": idx+1, "loss_receipt_s": j/100., "loss_m": float(result.cols["x"][j]),
                 "first_stop_s": stop, "release_s": cleared, "restart_s": go,
                 "pace": sum(s.pace for s in inputs[:n]), "optical_total": optical, "full": r["result"], **stats})
  return rows


def write(root, out, batches):
  rows = []
  expected = [(p, m) for m in CUTS for p in study.PAIRS]
  for pair, data in zip(expected, batches, strict=True):
    if data[:2] != pair:
      raise ValueError("Incorrect test order")
    rows.extend(table(data, root))
  out.mkdir(exist_ok=True, parents=True)
  moving_trace.write(out/"crossing_passage_loss.csv", rows)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  with ProcessPoolExecutor(args.jobs) as pool:
    batches = [pool.submit(batch, pair, args.reports, m) for m in CUTS for pair in study.PAIRS]
    write(args.reports, args.out, (job.result() for job in batches))


if __name__ == "__main__":
  main()
