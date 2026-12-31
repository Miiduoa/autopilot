"""Compare paired, complete desktop runs of stock vs. light_hold. No controller imports until main()."""
import argparse
import csv
import json
import math
from pathlib import Path

CONFIGS = ("stock", "light_hold")


def paired(results, scenarios, plants) -> list[dict]:
  expected = {(name, plant, cfg) for name in scenarios for plant in plants for cfg in CONFIGS}
  by_key = {(r["scenario"], r["plant"], r["config"]): r for r in results}
  if len(results) != len(by_key) or set(by_key) != expected or not expected:
    raise ValueError("Expected exactly one result per scenario, plant and configuration")
  rows = []
  for scenario, tags in scenarios.items():
    for plant in plants:
      row = {"scenario": scenario, "plant": plant, "recorded": "real" in tags, "beyond_acc": "beyond_acc" in tags}
      for cfg in CONFIGS:
        r = by_key[scenario, plant, cfg]
        impact = r["impact_speed"]
        gap = r["min_gap"]
        if (set(r["tags"]) != set(tags) or not isinstance(r["collision"], bool) or not math.isfinite(impact) or impact < 0
            or (r["collision"] and gap != 0.) or (not r["collision"] and (impact != 0. or gap <= 0.))):
          raise ValueError(f"Inconsistent result for {scenario}, {plant}, {cfg}")
        row[f"{cfg}_contact"] = r["collision"]
        row[f"{cfg}_impact_rel_kph"] = round(impact * 3.6, 3) if r["collision"] else None
        for field in ("min_gap", "stop_gap_min", "launch_delay", "n_stops", "restops"):
          value = r[field]
          if math.isinf(value) or value < 0:
            raise ValueError(f"Invalid {field}")
          row[f"{cfg}_{field}"] = round(value, 4) if math.isfinite(value) else None
      rows.append(row)
  return rows


def main() -> None:
  from openpilot.sunnypilot.tools.altis_sim.run import PLANTS
  from openpilot.sunnypilot.tools.altis_sim.scenarios import all_scenarios

  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("report", type=Path)
  parser.add_argument("csv", type=Path)
  args = parser.parse_args()
  cases = {s.name: s.tags for s in all_scenarios()}
  rows = paired(json.loads(args.report.read_text()), cases, PLANTS)
  with args.csv.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
  for cfg in CONFIGS:
    for beyond in (False, True):
      matches = [r for r in rows if r["beyond_acc"] == beyond]
      print(f"{cfg} beyond_acc={beyond}: {sum(r[f'{cfg}_contact'] for r in matches)}/{len(matches)} contacts")
  for field in ("stop_gap_min", "launch_delay"):
    deltas = [r["light_hold_" + field] - r["stock_" + field] for r in rows
              if not r["stock_contact"] and not r["light_hold_contact"] and r["stock_" + field] is not None and r["light_hold_" + field] is not None]
    if deltas:
      print(f"light_hold - stock {field}, {len(deltas)} pairs: min {min(deltas):.4f}, mean {sum(deltas)/len(deltas):.4f}, max {max(deltas):.4f}")


if __name__ == "__main__":
  main()
