"""Compare delayed virtual vehicles on the earlier synthetic lead and follower scripts."""
import argparse
from collections import Counter
from math import ceil
from pathlib import Path

from openpilot.tools.corolla_sil import traffic_bracket as model
from openpilot.tools.corolla_sil import traffic_margin_stress as prior
from openpilot.tools.corolla_sil.road_eval import write
from openpilot.tools.corolla_sil.traffic_probe_replay import read


def trials():
  for family, scene, _ in prior.scenes():
    lags = (3,)
    if family == "offset":
      lags = (3, 4, 5, 6, 8) if scene.delay == 3 else (3, 6)
    yield family, scene, lags


def summary(scores, runs, stops, lag, scene):
  for mode, code in scores.items():
    moving = scene.braking and code == "O" and runs[mode].trial.speed[-1] > .05
    before = scores["watch"]
    yield mode, Counter(requests=1, front=int(code.endswith("n")), rear=int(code.endswith("t")), unsettled=int(moving),
                        conflict=int(code != "O"), added=int(before == "O" and code != "O"), removed=int(code == "O" and before != "O"),
                        switched=int(before != "O" and code != "O" and before[-1] != code[-1]),
                        **model.diagnostics(runs[mode], stops[mode], lag))


def run(reports):
  archived = {(r["family"], int(r["room"]), int(r["lead"]), float(r["onset"]), float(r["rear_lag"]), int(r["age"]), int(r["lag"])): r
              for r in read(reports/"traffic_margin_trials.csv") if r["estimate"] == "3"}
  counts, rows = {}, []
  for family, scene, lags in trials():
    args = prior.synthetic(scene)
    key = (family, scene.room, scene.braking, scene.onset, scene.rear_lag, scene.delay)
    for lag in lags:
      runs = {m: model.drive(args, m, lag) for m in model.MODES}
      scores, stops = {}, {}
      for m, item in runs.items():
        scores[m], stops[m] = prior.outcome(item, scene)
      previous = archived.get((*key, lag))
      if lag in (3, 6) and (previous is None or previous["watch"] != scores["watch"]):
        raise ValueError("Prior fixed-delay watch output mismatch")
      for mode, tally in summary(scores, runs, stops, lag, scene):
        for age in ("all", str(scene.delay)):
          counts.setdefault((family, lag, age, mode), Counter()).update(tally)
      row = dict(zip(("family", "room", "lead", "onset", "rear_lag", "age"), key, strict=True))
      row.update(lag=lag, **scores)
      row["moving"] = "|".join(m for m in model.MODES if scene.braking and scores[m] == "O" and runs[m].trial.speed[-1] > .05)
      for m in ("infer", "pair"):
        item = runs[m]
        row[m+"_lag"] = "|".join(str(k) for k in sorted(set(item.selected[10:ceil((stops[m]-1e-10)*10)])) if k)
      rows.append(row)
    if len(rows) % 50 == 0:
      print(len(rows), flush=True)
  result = [{"family": f, "lag": d, "age": a, "mode": m, **c} for (f, d, a, m), c in sorted(counts.items())]
  return result, rows


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  totals, cases = run(args.reports)
  write(args.out/"traffic_bracket_stress.csv", totals)
  write(args.out/"traffic_bracket_trials.csv", cases)


if __name__ == "__main__":
  main()
