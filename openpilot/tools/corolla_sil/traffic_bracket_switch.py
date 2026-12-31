"""Synthetic plant queue length changes with the exact same unaware inference and scoring."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import traffic_bracket as model
from openpilot.tools.corolla_sil import traffic_margin_stress as prior
from openpilot.tools.corolla_sil.road_eval import write


def run():
  for room, rear_lag in product((16, 22, 28, 34), (0., 2.4)):
    scene = prior.Scene(room, 8, 2.75, rear_lag, 3)
    args = prior.synthetic(scene)
    for initial, final in ((3, 6), (6, 3)):
      for k in (20, 30):
        row = {"room": room, "rear_lag": rear_lag, "start": initial, "end": final, "switch_s": (k+5)/10.}
        moving = []
        for mode in model.MODES:
          trial = model.drive(args, mode, initial, switch=(k, final))
          result, t = prior.outcome(trial, scene)
          row[mode] = result
          if result == "O" and trial.trial.speed[-1] > .05:
            moving.append(mode)
          if mode in ("infer", "pair"):
            mask = (np.arange(len(trial.counts))*.1 < t-1e-10) & (trial.counts == 0)
            failed = np.flatnonzero(mask)
            row[mode+"_at_change"] = int(trial.selected[k])
            row[mode+"_fallback"] = (5+int(failed[0]))/10. if len(failed) else None
        row["moving"] = "|".join(moving)
        yield row


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  write(parser.parse_args().csv, list(run()))


if __name__ == "__main__":
  main()
