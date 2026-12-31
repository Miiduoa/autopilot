"""Run paired offline crossing trials. Reuse a replay only for identical synthetic sensor configurations."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from itertools import product
from pathlib import Path

from openpilot.tools.corolla_sil.group_score import score
from openpilot.tools.corolla_sil.group_yield import METHODS, Event, Pair, Trial, replay, trials
from openpilot.tools.corolla_sil.junction import PLANTS
from openpilot.tools.corolla_sil.junction_conflicts import ACTORS
from openpilot.tools.corolla_sil.sim import Result
from openpilot.tools.corolla_sil.yielding import DURATION


def selected(extended: bool) -> tuple[Trial, ...]:
  if not extended:
    return trials()
  cases = {s.name: s for s in trials()}
  parallel = cases["parallel_swap"]
  a, b = parallel.cameras
  # Independent sensitivity check: increase the inter-detection gap to 600 ms.
  late = replace(parallel, name="parallel_late", cameras=(a, replace(b, blackout=(0, 5850))))
  return cases["second_wave"], cases["phantom"], cases["early_reveal"], late


def summarize(trial: Trial, plant: str, method: str, events: list[Event], result: Result, *, duration: float = DURATION) -> dict:
  if any(m.actor.bounds[1] > max(a.bounds[1] for a in ACTORS) for m in trial.truth):
    raise ValueError("Conflict beyond straight approach")
  metrics = score(trial.truth, result, duration=duration)
  hit = metrics["contact_s"]
  kept = [event for event in events if hit is None or event.ms / 1000. <= hit]
  holds = [event.ms / 1000. for event in kept if event.holds]
  b = [event.ms / 1000. for event in kept if event.visible_b]
  return {
    "scene": trial.name, "plant": plant, "method": method, "people": len(trial.truth),
    "a_delivery_s": next((event.ms / 1000. for event in kept if event.visible_a), None),
    "b_delivery_s": b[0] if b else None, "b_last_s": b[-1] if b else None,
    "first_hold_s": holds[0] if holds else None, "last_hold_s": holds[-1] if holds else None,
    "max_holds": max((event.holds for event in kept), default=0),
    "changed_s": next((event.ms / 1000. for event in kept if event.changed), None),
    **metrics,
  }


def evaluate(cameras: Pair, plant: str, method: str, *, extended: bool = False) -> list[dict]:
  duration = 30. if extended else DURATION
  loop, result = replay(plant, cameras, method, duration=duration)
  return [summarize(s, plant, method, loop.events, result, duration=duration) for s in selected(extended) if s.cameras == cameras]


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", required=True, type=Path)
  parser.add_argument("--jobs", type=int, default=2)
  parser.add_argument("--extended", action="store_true", help="Repeat later arrivals and test a parallel handoff at 600 ms for 30 s")
  args = parser.parse_args()
  tasks = product(dict.fromkeys(trial.cameras for trial in selected(args.extended)), PLANTS, METHODS)
  with ProcessPoolExecutor(args.jobs) as pool, args.csv.open("w", newline="") as f:
    writer = None
    for rows in pool.map(partial(evaluate, extended=args.extended), *zip(*tasks, strict=True)):
      for row in rows:
        if writer is None:
          writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
          writer.writeheader()
        writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
      f.flush()


if __name__ == "__main__":
  main()
