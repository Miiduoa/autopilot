"""Extend the four adjacent late-red pairs in WINDOW through a synthetic right turn, PC only."""
import argparse
import csv
from pathlib import Path

import numpy as np

from opendbc.car import DT_CTRL
from openpilot.common.params import Params
from openpilot.sunnypilot.selfdrive.controls.lib.steer_limit_speed import PARAM
from openpilot.tools.corolla_sil import junction, junction_window_score
from openpilot.tools.corolla_sil.junction_conflicts import RED_END
from openpilot.tools.corolla_sil.junction_nav import JunctionNav
from openpilot.tools.corolla_sil.junction_resume import OBSERVED, ContinueRed
from openpilot.tools.corolla_sil.recovery_single import check_prefix
from openpilot.tools.corolla_sil.sim import isolated_params

CASES = (("nominal", 3600), ("nominal", 3650), ("slow", 3100), ("slow", 3150))
METHODS = ("pace", "continue")
EVIDENCE = Path(__file__).resolve().parents[3] / "docs" / "altis" / "research"


def verify(data: dict, plant: str, ms: int):
  n = round(RED_END / DT_CTRL) + 1
  prior = junction_window_score.score(data["t"][:n], data["x"][:, :n], data["v"][:, :n], float(data["first"]), ms, plant)
  for name, rows in zip(("junction_window", "junction_window_lines"), prior, strict=True):
    with (EVIDENCE / f"{name}.csv").open(newline="") as f:
      expected = [row for row in csv.DictReader(f) if row["plant"] == plant and int(row["onset_ms"]) == ms]
    for row, old in zip(rows, expected, strict=True):
      actual = {k: "" if val is None else str(round(val, 5) if isinstance(val, float) else val) for k, val in row.items()}
      if old != actual:
        raise ValueError(f"Mismatch with {name} for {plant} at {ms} ms")


def pair(plant: str, ms: int) -> dict:
  obs = junction.Inputs("right", "right", ((0., "green"), (ms // 10 * DT_CTRL, "red"), (RED_END, "green")), (0, 0), OBSERVED)
  original, base = junction.replay(obs, plant, "pace")
  with isolated_params(), JunctionNav(obs.route, junction.TURN) as nav:
    Params().put_bool(PARAM, True, block=True)
    changed = ContinueRed(obs, plant, "pace", nav)
    extended = changed.run()
  junction.validate_replay(changed, extended)
  first = changed.extra[0]
  check_prefix(extended, base, first)
  if not np.array_equal(base.t, extended.t) or original.fixes != changed.fixes or original.waits != changed.waits or changed.release != 10.5:
    raise ValueError("Mismatched pre-line observations, clock or unexpected release")
  for loop in (original, changed):
    if loop.sc.curvature != junction.geometry("right") or loop.CP.carFingerprint != original.CP.carFingerprint:
      raise ValueError("Expected the same vehicle and right turn")
  data = {"plant": plant, "ms": ms, "first": first, "fingerprint": original.CP.carFingerprint, "lag": float(original.CP.steerActuatorDelay),
          "t": base.t, "x": np.stack([base.cols["x"], extended.cols["x"]]), "v": np.stack([base.cols["v_true"], extended.cols["v_true"]])}
  verify(data, plant, ms)
  return data


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  for plant, ms in CASES:
    data = pair(plant, ms)
    np.savez(args.out / f"{plant}_{ms}.npz", **data)
    print(plant, ms, data["x"][:, -1], flush=True)


if __name__ == "__main__":
  main()
