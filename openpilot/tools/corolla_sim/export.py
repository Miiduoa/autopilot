"""Export a full Corolla benchmark with one line per input, including unscored leads."""
import argparse
import csv
import json
import math
from pathlib import Path

from openpilot.tools.corolla_sim.curve_sim import real_curve_scenarios, synthetic_curve_scenarios
from openpilot.tools.corolla_sim.long_sim import CRASH_GAP, real_lead_scenarios, synthetic_scenarios


def records(scenarios, rows, columns, unscored=()):
  data = {row["name"]: row for row in rows}
  skipped = set(unscored)
  if len(data) != len(rows) or len({sc.name for sc in scenarios}) != len(scenarios) or len(skipped) != len(unscored):
    raise ValueError("Duplicate scenario names")
  for sc in scenarios:
    row = data.pop(sc.name, None)
    if row is None:
      if sc.name not in skipped or sc.group == "synthetic":
        raise ValueError(f"Missing required scenario {sc.name}")
      skipped.remove(sc.name)
      yield [sc.name, sc.group, sc.tag, False, *([None] * len(columns))]
      continue
    if row["group"] != sc.group or row["tag"] != sc.tag:
      raise ValueError(f"Scenario mismatch: {sc.name}")
    values = [row[key] for key in columns]
    if any(not math.isfinite(v) for key, v in zip(columns, values, strict=True) if key != "min_gap"):
      raise ValueError(f"Non-finite score: {sc.name}")
    if "crash" in columns and row["crash"] and (row["min_ttc"] != 0. or not 0 <= row["min_gap"] < CRASH_GAP):
      raise ValueError("Rerun the benchmark with first-contact scoring")
    scores = [round(v, 4) if isinstance(v, float) else v for v in values]
    yield [sc.name, sc.group, sc.tag, True, *(v if math.isfinite(v) else None for v in scores)]
  if data or skipped:
    raise ValueError("Unexpected or inconsistent scenario records")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("report", type=Path)
  parser.add_argument("directory", type=Path)
  args = parser.parse_args()
  data = json.loads(args.report.read_text())
  if data["personality"] != "standard" or data["variant"] != "current":
    raise ValueError("Expected current/standard benchmark")
  suites = (("long", synthetic_scenarios() + real_lead_scenarios(), ("crash", "min_gap", "min_ttc", "decel_max")),
            ("curve", synthetic_curve_scenarios() + real_curve_scenarios(), ("over_limit_s", "shortfall_max", "lat_accel_max")))
  args.directory.mkdir(parents=True, exist_ok=True)
  for key, cases, columns in suites:
    rows = list(records(cases, data[key]["rows"], columns, data[key]["unscored"] if key == "long" else ()))
    with (args.directory / f"{key}.csv").open("w", newline="") as out:
      writer = csv.writer(out, lineterminator="\n")
      writer.writerow(("name", "group", "tag", "scored", *columns))
      writer.writerows(rows)
    print(f"{key}: {sum(row[3] for row in rows)}/{len(rows)} scored")


if __name__ == "__main__":
  main()
