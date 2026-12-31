"""Diagnostic reverse stereo on exactly the previously accepted patch receipts. No use for automatic release."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, parallax_clear as pc, parallax_near as near, pixel_depth as pd


def agree(raw, reverse):
  """Reverse disparity is positive and already unmirrored. Compare on the same row in half-scale images."""
  if raw.ndim != 2 or raw.shape != reverse.shape or raw.dtype != np.int16 or reverse.dtype != np.int16:
    raise ValueError("Expected corresponding signed fixed-point disparity images")
  v, u = np.nonzero(raw >= 128)
  d = raw[v, u]
  j = u-(d+8)//16
  if (j < 0).any():
    raise ValueError("Disparity beyond crop")
  other = reverse[v, j]
  keep = (other >= 128) & (abs(other.astype(int)-d) <= 16)
  return v, u, keep


def audit(t, raw, reverse, left, right, values, *, reference):
  if any(str(v) != reference[t][field] for field, v in values.items()):
    raise ValueError("Changed forward result")
  v, u, keep = agree(raw, reverse)
  x, y, z = pd.xyz(2*u+96.5, 2*v+98.5, raw[v, u].astype(float)/8., left, right)
  elevated = (x >= -1.2) & (x < 1.2) & (z >= 2.5) & (z < 8.) & (y >= -.15) & (y < 1.15)
  after = near.cells(x[keep], y[keep], z[keep])
  return {"pixels": int(elevated.sum()), "edge": int((elevated & (raw[v, u] == 71*16)).sum()),
          "kept": int((elevated & keep).sum()), "before": int(values["high"], 16).bit_count(),
          "after": int(after["high"], 16).bit_count(), "visible": int(near.unpack(after["low"])[8:].all())}


def main():
  cli = argparse.ArgumentParser(description=__doc__)
  cli.add_argument("directory", type=Path)
  for field in ("parts", "reports", "data", "out"):
    cli.add_argument("--"+field, type=Path, required=True)
  args = cli.parse_args()
  args.out.mkdir(exist_ok=True, parents=True)
  old = {int(r["seq"]): [r[name].split("|") for name in ("near", "far", "obstruction")]
         for r in bound_report.read(args.reports/"parallax_clear_views.csv")}
  accepted = {int(r["seq"]): r["patch"] for r in bound_report.read(args.reports/"parallax_clear_signals.csv")}
  views = bound_report.read(args.data/"parallax_near_views.csv")
  output = []
  for key, sample in pd.LEFT.items():
    subset = {int(r["t"]): r for r in views if int(r["seq"]) == key and accepted[key][int(r["t"])] == "1"}
    if subset:
      wanted = np.isin(sample.frames, list(subset))
      output.extend(near.views(args.directory, args.parts, key, wanted, old[key], audit=partial(audit, reference=subset)))
  pc.write(args.out/"parallax_near_consistency.csv", output)


if __name__ == "__main__":
  main()
