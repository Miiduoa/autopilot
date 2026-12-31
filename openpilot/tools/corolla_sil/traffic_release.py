"""Desktop-only replay of a measurement-based veto against releasing blind-spot warnings."""
import argparse
from collections import Counter
import csv
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np

from openpilot.tools.corolla_sil import lane_intent, ngsim, traffic
from openpilot.tools.corolla_sil import traffic_delay as td
from openpilot.tools.corolla_sil.road_eval import write

NUDGES = (10, 18)  # 20 Hz, blinker at zero
MODES = ("projected", "aligned", "floor", "held")
EXAMPLES = {*td.EXAMPLES, 79, 82, 364, 365, 428}


def veto(inputs: dict[str, tuple[bool, ...]], timing: str) -> dict[str, tuple[bool, ...]]:
  """Keep a measurement-only veto until two distinct clear packets.

  Latest and previous here refer to distinct packets received since blinker
  onset. A repeated packet during a dropout cannot count as a second clear.
  The veto cannot remove a warning from aligned or latch a forecast alone.
  """
  projected, aligned, observed = (inputs[k] for k in ("projected", "aligned", "current"))
  if any(len(values) != 41 for values in (projected, aligned, observed)):
    raise ValueError("Expected two seconds at 20 Hz")
  previous, last, sample = False, False, None
  held = []
  for i, active in enumerate(observed):
    capture = td.clock(i // 2, timing).latest
    if sample != capture:
      previous, last, sample = last, active, capture
    elif active != last:
      raise ValueError("The same packet changed the observed warning")
    held.append(bool(aligned[i] or last or previous))
  floor = tuple(a or b for a, b in zip(aligned, observed, strict=True))
  return {"projected": projected, "aligned": aligned, "floor": floor, "held": tuple(held)}


def exposure(data: np.ndarray, order: np.ndarray, offsets: np.ndarray, event: traffic.Event, nudge: int) -> tuple[float, float] | None:
  """Score two seconds starting at the nudge. Require the original longitudinal coverage."""
  if nudge not in NUDGES:
    raise ValueError("Unsupported nudge")
  start = event.anchor - 20 + nudge // 2
  end = start + 21
  window = data[start:end]
  if len(window) != 21 or np.any(window[:, 0] != data[event.anchor, 0]):
    raise ValueError("Truncated ego trace")
  y = window[:, 5] * traffic.FT
  if np.any((y < 90.) | (y > 530.)):
    return None
  best = None
  for i in range(start, end):
    frame = int(data[i, 1])
    rows = order[offsets[frame]:offsets[frame + 1]]
    for j in rows[(data[rows, 0] != data[i, 0]) & (data[rows, 13] == event.target)]:
      gap = traffic.gap(float((data[j, 5] - data[i, 5]) * traffic.FT), float(data[j, 8] * traffic.FT))
      if best is None or gap < best[0]:
        best = gap, (i - event.anchor + 20) / 10.
  return best


def replay(speed: float, direction: str, nudge: int, signal: tuple[bool, ...]) -> lane_intent.Intent:
  """Change just the synthetic driver's input instant in this single-process fixture."""
  if nudge not in NUDGES:
    raise ValueError("Unsupported nudge")
  with patch.object(lane_intent, "NUDGE_FRAME", nudge):
    return lane_intent.replay(speed, direction, signal)


def evaluate(data: np.ndarray) -> list[dict]:
  controls = td.saved("traffic.csv")
  simulate = lru_cache(maxsize=None)(replay)
  order = np.argsort(data[:, 1], kind="stable")
  frames = data[order, 1].astype(int)
  offsets = np.searchsorted(frames, np.arange(frames[-1] + 2))
  events = traffic.events(data)
  if len(events) != 482:
    raise ValueError("Changed event selection")
  rows = []
  for number, event in enumerate(events, 1):
    case = traffic.prepare(data, order, offsets, event, number)
    original = controls[number, "absent"]
    inputs = {timing: veto(td.signals(data, order, offsets, event, timing), timing) for timing in td.TIMING}
    for nudge in NUDGES:
      score = exposure(data, order, offsets, event, nudge)
      if nudge == 10 and (score is None or score != (case.gap_min, case.closest_s) or round(score[0], 6) != float(original["gap_min"])):
        raise ValueError("Changed original exposure")
      if score is None:
        continue
      baseline = simulate(case.speed, case.direction, nudge, (False,) * 41)
      eligible = baseline.request_s is not None
      if eligible != bool(original["request_s"]) or (eligible and baseline.request_s != nudge / 20.):
        raise ValueError("Unexpected eligibility with all warnings off")
      for timing, signals in inputs.items():
        for mode, signal in signals.items():
          outcome = simulate(case.speed, case.direction, nudge, signal)
          expected = None if signal[nudge] else baseline.request_s
          if outcome.request_s != expected:
            raise ValueError("Unexpected request in single-nudge replay")
          rows.append({"case": number, "kind": case.kind, "nudge_s": nudge / 20., "timing": timing, "policy": mode,
                       "gap_min": score[0], "closest_s": score[1], "eligible": eligible, "warning_at_nudge": signal[nudge],
                       "request_s": outcome.request_s, "late_warning_s": outcome.late_bsm_s, "persisted": outcome.persisted,
                       "overlap_frames": outcome.overlap_frames})
    if number % 50 == 0:
      print(number, simulate.cache_info(), flush=True)
  print(len(rows), "scores", simulate.cache_info(), flush=True)
  return rows


def summarize(rows: list[dict]) -> tuple[list[dict], list[dict]]:
  lookup = {(r["case"], r["nudge_s"], r["timing"], r["policy"]): r["request_s"] is not None for r in rows}
  totals: dict[tuple, Counter] = {}
  examples = EXAMPLES.copy()
  for r in rows:
    case, nudge, timing, mode = r["case"], r["nudge_s"], r["timing"], r["policy"]
    request, late = r["request_s"] is not None, r["late_warning_s"] is not None
    gap, eligible = r["gap_min"], r["eligible"]
    close = gap <= 2.
    if request and close:
      examples.add(case)
    stats = Counter(cases=1, eligible=int(eligible), eligible_close=int(eligible and close), requests=int(request),
                    overlap=int(request and gap <= 0.), close=int(request and close), near4=int(request and gap <= 4.),
                    extra_blocks=int(eligible and not request and not close), late=int(late), late_close=int(late and close),
                    persisted=int(r["persisted"] is True))
    for other in ("projected", "aligned", "floor"):
      before = lookup[case, nudge, timing, other]
      stats[other + "_avoided_close"] = int(close and before and not request)
      stats[other + "_new_close"] = int(close and not before and request)
      stats[other + "_released_extra"] = int(not close and not before and request)
      stats[other + "_new_extra"] = int(not close and before and not request)
    totals.setdefault((nudge, r["kind"], timing, mode), Counter()).update(stats)
  summary = [{"nudge_s": n, "kind": k, "timing": t, "policy": m, **s} for (n, k, t, m), s in totals.items()]
  with (td.REPORTS / "traffic_delay.csv").open(newline="") as f:
    for old in csv.DictReader(f):
      if old["policy"] in ("projected", "aligned"):
        actual = totals[.5, old["kind"], old["timing"], old["policy"]]
        if any(int(old[k]) != v for k, v in actual.items() if k in old):
          raise ValueError("Changed delayed replay reference")
  return summary, [r for r in rows if r["case"] in examples]


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("path", type=Path)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  summary, cases = summarize(evaluate(ngsim.load(args.path)))
  args.out.mkdir(parents=True, exist_ok=True)
  write(args.out / "traffic_release.csv", summary)
  write(args.out / "traffic_release_cases.csv", cases)


if __name__ == "__main__":
  main()
