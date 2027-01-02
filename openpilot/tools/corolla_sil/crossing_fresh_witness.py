"""Compare observations shared by a frozen moving case and a healthy stationary control."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from openpilot.tools.corolla_sil import crossing_fresh as study, crossing_passage_score, moving_trace, recovery_single


def signal(frame):
  # Deliberately exclude the injection class and any indication of the underlying fault.
  raw = frame.received
  return frame.header, frame.wheel_cm, raw.original, raw.patches


def first_difference(a, b):
  return next((i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y), None)


def table(data):
  pair, archive, cases = data
  delay = pair[1]
  cache, rows = {}, []
  for rule in ("pose", "copy"):
    for cm in study.sim.study.CM:
      _, index, stationary, choices = cases["clean", rule, cm, "still"]
      before, inputs = archive[index]
      for kind in study.sim.study.WALK:
        start, idx, frames, sent = cases["rebind", rule, cm, kind]
        trace = archive[idx]
        result, steps = trace
        source = study.sim.study.scene(cm, start, kind, cache)
        stats = crossing_passage_score.timing(trace, source.scene.gt, cm, start, kind)
        end = float(stats["contact_s"] or 35.)
        first = first_difference(list(map(signal, stationary)), list(map(signal, frames)))
        received = (first+delay)/10. if first is not None and (first+delay)/10. <= end+1e-9 else None
        n = round(received*10.) if received is not None else int(end*10.+1e-9)+1
        changed = first_difference(steps, inputs)
        if changed is not None:
          if first is None or changed < 2*(first+delay):
            raise ValueError("Action differs before observation")
        recovery_single.check_prefix(result, before, changed/20. if changed is not None else None)
        if sent[:n] != choices[:n] or any(a.cause != b.cause for a, b in zip(frames[:n-delay], stationary[:n-delay], strict=True)):
          raise ValueError("Different decisions for identical reports")
        difference, left, speed = "", None, None
        if received is not None and first is not None:
          a, b = stationary[first], frames[first]
          if (a.header, a.wheel_cm) != (b.header, b.wheel_cm):
            raise ValueError("Vehicle motion changed before sensor content")
          corner = study.values(a.received) != study.values(b.received)
          stereo = study.sim.loss.remove(a.received).original != study.sim.loss.remove(b.received).original
          difference = "both" if corner and stereo else "corner" if corner else "stereo" if stereo else ""
          if not difference:
            raise ValueError("No observable difference")
          left = 18.+cm/100.-float(result.cols["x"][10*n])
          speed = 3.6*float(result.cols["v_true"][10*n])
        rejected = next((i for i in range(delay, n) if not frames[i-delay].valid), None)
        rows.append({"plant": pair[0], "delay": delay, "rule": rule, "cm": cm, "kind": kind, "start": start/10.,
                     "first_s": received, "channel": difference, "room_m": left, "kph": speed,
                     "common_reject_s": rejected/10. if rejected is not None else None,
                     "input_s": changed/20. if changed is not None and changed/20. <= end+1e-9 else None,
                     "entry_s": stats["entry_s"], "front_s": stats["front_s"], "result": stats["result"],
                     "contact_s": stats["contact_s"], "impact_kph": stats["impact_kph"]})
  return rows


def write(out, groups):
  rows = []
  for pair, group in zip(study.sim.study.PAIRS, groups, strict=True):
    if len(group) != 12 or any((r["plant"], r["delay"]) != pair for r in group):
      raise ValueError("Missing control comparison")
    rows.extend(group)
  out.mkdir(exist_ok=True, parents=True)
  moving_trace.write(out/"crossing_fresh_witness.csv", rows)


def run(pair, root):
  cases = tuple((fault, rule) for fault in ("clean", "rebind") for rule in ("pose", "copy"))
  return table(study.batch(pair, root, cases=cases))


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  with ProcessPoolExecutor(args.jobs) as pool:
    tasks = [pool.submit(run, p, args.reports) for p in study.sim.study.PAIRS]
    write(args.out, (f.result() for f in tasks))


if __name__ == "__main__":
  main()
