"""PC-only late-red sensitivity, paired traces to score against multiple physical stop lines."""
import argparse
from pathlib import Path

import numpy as np

from opendbc.car import DT_CTRL
from openpilot.common.params import Params
from openpilot.sunnypilot.selfdrive.controls.lib.steer_limit_speed import PARAM
from openpilot.tools.corolla_sil import junction
from openpilot.tools.corolla_sil.junction_conflicts import RED_END
from openpilot.tools.corolla_sil.junction_nav import JunctionNav
from openpilot.tools.corolla_sil.junction_resume import OBSERVED, ContinueRed
from openpilot.tools.corolla_sil.recovery_single import check_prefix
from openpilot.tools.corolla_sil.sim import isolated_params

GRID = range(3000, 4001, 100)


def pair(ms: int, plant: str) -> dict:
  onset = (ms // 10) * DT_CTRL
  if ms % 50 or not 3000 <= ms <= 4000:
    raise ValueError("Expected 20 Hz observations in [3,4] seconds")
  obs = junction.Inputs("right", "right", ((0., "green"), (onset, "red"), (RED_END, "green")), (0, 0), OBSERVED)
  original, base = junction.replay(obs, plant, "pace", duration=RED_END + DT_CTRL)
  with isolated_params(), JunctionNav(obs.route, junction.TURN) as nav:
    Params().put_bool(PARAM, True, block=True)
    changed = ContinueRed(obs, plant, "pace", nav)
    changed.sc.duration = RED_END + DT_CTRL
    result = changed.run()
  junction.validate_replay(changed, result)
  if original.fixes != changed.fixes or original.waits != changed.waits or next((t for t in original.waits if t >= 1.), None) != onset:
    raise ValueError("Unexpected onset or pre-line evidence")
  if not np.array_equal(base.t, result.t) or base.t[-1] != RED_END:
    raise ValueError("Mismatched or incomplete clocks")
  first = changed.extra[0]
  check_prefix(result, base, first)
  observed, _ = junction.at_station(base.t, base.cols["x"], base.cols["v_true"], OBSERVED)
  if observed is None or not -1e-10 <= first - observed <= .05 + 1e-10 or changed.release is not None:
    raise ValueError("Unexpected hold interval")
  return {"ms": ms, "plant": plant, "continued_from_s": first, "t": base.t,
          "x": np.stack([base.cols["x"], result.cols["x"]]), "v": np.stack([base.cols["v_true"], result.cols["v_true"]])}


def record(out: Path, ms: int, plant: str) -> bool:
  data = pair(ms, plant)
  np.savez(out / f"{plant}_{ms}.npz", **data)
  t, x, v = data["t"], data["x"][1], data["v"][1]
  cross, _ = junction.at_station(t, x, v, junction.LINE)
  print(plant, ms, float(x[-1]), cross, flush=True)
  return cross is not None and cross < RED_END


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  for plant in junction.PLANTS:
    prior = None
    for ms in GRID:
      current = record(args.out, ms, plant)
      # Refine a changed 36 m grade by one perception tick. No new
      # observations within a tick and no monotonicity assumption.
      if prior is not None and current != prior:
        record(args.out, ms-50, plant)
      prior = current


if __name__ == "__main__":
  main()
