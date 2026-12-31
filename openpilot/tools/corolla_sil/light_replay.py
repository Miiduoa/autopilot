"""Desktop sensitivity of the stop-line replay to persistent errors on cropped signal heads.

Replay every true-state/observation pair, then weight by static image counts.
Repeated predictions are an imposed fault, not an observed video sequence.
"""
import argparse
import csv
from dataclasses import asdict
from itertools import product
from pathlib import Path

from openpilot.tools.corolla_sil.light_color import COLORS, METHODS, OUTPUTS, VIEWS
from openpilot.tools.corolla_sil.signals import PLANTS, Observation, SignalCase, evaluate

PHASES = ("red", "green")
OBSERVATIONS: tuple[Observation, ...] = ("red", "green", "unknown")
POLICIES = ("remember", "confirm")


def case(phase: str, observation: Observation) -> SignalCase:
  if phase not in PHASES or observation not in OBSERVATIONS:
    raise ValueError("Unexpected phase or reported observation")
  # Exact line geometry. Delayed observation remains wrong if the light stays
  # unchanged. Only the red-to-green transition is subsequently observed correctly.
  timeline = ((.2, observation), (10.2, "green")) if phase == "red" else ((.2, observation),)
  return SignalCase(f"{phase}_{observation}", 10. if phase == "red" else 0., timeline)


def simulate() -> list[dict]:
  outcomes = []
  for phase, observation, plant, policy in product(PHASES, OBSERVATIONS, PLANTS, POLICIES):
    sc = case(phase, observation)
    result = evaluate(sc, plant, memory=True, initial_red=policy == "confirm")
    outcomes.append({"truth": phase, "observed": observation, "policy": policy, **asdict(result)})
  return outcomes


def weight(confusion: list[dict], outcomes: list[dict]) -> list[dict]:
  inputs = {(r["view"], r["method"], r["truth"]): r for r in confusion}
  base = {(r["truth"], r["observed"], r["plant"], r["policy"]): r for r in outcomes}
  if (set(inputs) != set(product(VIEWS, METHODS, COLORS)) or len(inputs) != len(confusion) or
      set(base) != set(product(PHASES, OBSERVATIONS, PLANTS, POLICIES)) or len(base) != len(outcomes)):
    raise ValueError("Expected a complete, unique classification and replay matrix")
  rows = []
  # True yellow is not evaluated as a physical scenario. A yellow *prediction*
  # gives no permission to proceed and does not itself constitute a red here.
  for view, method, truth, plant, policy in product(VIEWS, METHODS, PHASES, PLANTS, POLICIES):
    sample = inputs[view, method, truth]
    counts = {k: int(sample[k]) for k in OUTPUTS}
    if min(counts.values()) < 0 or sum(counts.values()) != int(sample["n"]):
      raise ValueError("Invalid confusion row")
    counts["unknown"] += counts.pop("yellow")
    red_entry = crossed = stayed = stopped = 0
    for observation, count in counts.items():
      result = base[truth, observation, plant, policy]
      red_entry += count * int(result["red_entry"])
      crossed += count * int(result["crossed_on_green"])
      stayed += count * int(result["crossing_s"] is None)
      stopped += count * int(result["min_before_line_kph"] == 0.)
    if red_entry + crossed + stayed != int(sample["n"]):
      raise ValueError("Missing or overlapping crossing outcomes")
    rows.append({"view": view, "method": method, "truth": truth, "plant": plant, "policy": policy,
                 "n": int(sample["n"]), "red_entry": red_entry, "crossed_green": crossed, "no_crossing": stayed, "stopped": stopped})
  return rows


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("confusion", type=Path)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  with args.confusion.open(encoding="utf-8", newline="") as f:
    table = list(csv.DictReader(f))
  args.out.mkdir(exist_ok=True, parents=True)
  outcomes = simulate()
  for name, rows in (("light_sil", outcomes), ("light_weighted", weight(table, outcomes))):
    with (args.out / f"{name}.csv").open("w", newline="") as stream:
      writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
      writer.writeheader()
      for row in rows:
        writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
  main()
