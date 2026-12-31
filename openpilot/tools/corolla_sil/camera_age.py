"""Offline metadata alarms on successful synthetic camera pairs only.

Evaluate at pair.ready, before inference. Times are ns in a common synthetic
clock. The 100 ms age and 50 +/- 10 ms cadence screens are study choices.
They do not change pairing, model inputs, logging, or vehicle behavior.
"""
import argparse
import csv
from dataclasses import replace
from pathlib import Path

from openpilot.tools.corolla_sil import camera_pairing as cp

AGE = 100 * cp.MS
STEP_TOL = 10 * cp.MS
RULES = ("log", "log_age", "log_age_id", "log_age_step", "all")


def batch(old: bool = False) -> list[cp.Frame]:
  """Packets 8..10 arrive together. An optional held exposure retains current IDs and SOFs."""
  frames = cp.stream()
  first = cp.FAULT - 1
  for i in range(first, first + 3):
    exposure = frames[first].exposure if old else frames[i].exposure
    frames[i] = replace(frames[i], exposure=exposure, arrival=frames[first + 2].arrival)
  return frames


def controls():
  """Additional synthetic controls, separate from the original 28 cases."""
  def shift(frames, *, ids=0, clock_ms=0):
    return [replace(f, frame_id=f.frame_id + ids, sof=f.sof + clock_ms * cp.MS) for f in frames]

  yield "id_origin", cp.stream(), shift(cp.stream(), ids=1000)
  yield "extra_clock_minus12", cp.stream(), shift(cp.stream(), clock_ms=-12)
  for offset in (8, -100):
    yield f"clock_both_{offset:+d}", shift(cp.stream(), clock_ms=offset), shift(cp.stream(), clock_ms=offset)
  yield "sync_drop", cp.stream(lost=1), cp.stream(lost=1)
  yield "batch_fresh", batch(), batch()
  yield "batch_old_extra", batch(), batch(old=True)
  yield "batch_old_both", batch(old=True), batch(old=True)
  # The same physical offset as main_restamp50, now hidden by a different ID origin.
  yield "restamp_equal_ids", shift(cp.stream(delay=cp.PERIOD, restamp=True), ids=1), cp.stream()


def signals(pair: cp.Pair, previous: cp.Pair | None) -> dict[str, bool]:
  """Only current metadata and the immediately preceding successful pair are observable."""
  ages = (pair.ready - pair.main.sof, pair.ready - pair.extra.sof)
  step = previous is not None and any(abs(now.sof - prior.sof - cp.PERIOD) > STEP_TOL
                                      for now, prior in ((pair.main, previous.main), (pair.extra, previous.extra)))
  return {"logged": pair.logged, "reported_old": max(ages) > AGE, "future": min(ages) < 0,
          "id_diff": pair.main.frame_id != pair.extra.frame_id, "step": step}


def alarms(s: dict[str, bool]) -> dict[str, bool]:
  base = s["logged"] or s["reported_old"] or s["future"]
  return {"log": s["logged"], "log_age": base, "log_age_id": base or s["id_diff"],
          "log_age_step": base or s["step"], "all": base or s["id_diff"] or s["step"]}


def truth(pair: cp.Pair) -> dict[str, bool]:
  """Physical exposure values enter the retrospective scores only."""
  ages = (pair.ready - pair.main.exposure, pair.ready - pair.extra.exposure)
  stale = max(ages) > AGE
  return {"skew": pair.mismatch, "stale": stale, "both_stale": min(ages) > AGE, "fault": pair.mismatch or stale}


def summarize(suite: str, case: str, pairs: list[cp.Pair]):
  """First-event fields are one-based successful pair indices. Empty means no such event."""
  if not pairs:
    raise ValueError("No successful pairs to score")
  observed = [signals(p, pairs[i - 1] if i else None) for i, p in enumerate(pairs)]
  checks = [alarms(s) for s in observed]
  labels = [truth(p) for p in pairs]
  counts = {k: sum(r[k] for r in group) for group in (observed, labels) for k in group[0]}
  # Both exposures older than 100 ms despite fresh-looking, synchronized reports
  # and equal IDs. A cadence gap may still be visible.
  masked = sum(t["both_stale"] and not c["log_age_id"] for t, c in zip(labels, checks, strict=True))
  for rule in RULES:
    events = {"tp": [], "fp": [], "fn": [], "tn": []}
    for i, (t, c) in enumerate(zip(labels, checks, strict=True), 1):
      result = ("tp" if c[rule] else "fn") if t["fault"] else ("fp" if c[rule] else "tn")
      events[result].append(i)
    yield {
      "suite": suite, "case": case, "rule": rule, "nominal": cp.COUNT, "paired": len(pairs), **counts,
      "masked_both": masked, **{k: len(v) for k, v in events.items()},
      **{f"first_{k}": events[k][0] if events[k] else "" for k in ("tp", "fp", "fn")},
    }


def rows():
  for suite, cases in (("original", cp.cases()), ("control", controls())):
    for case, main, extra in cases:
      yield from summarize(suite, case, cp.match(main, extra))


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv":
    parser.error("Expected a .csv output")
  result = list(rows())
  args.csv.parent.mkdir(parents=True, exist_ok=True)
  with args.csv.open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(result[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)


if __name__ == "__main__":
  main()
