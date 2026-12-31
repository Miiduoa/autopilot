"""Native vs cropped half-resolution stereo diagnostics. No synthetic upsampling."""
import argparse
from pathlib import Path


from openpilot.tools.corolla_sil import kitti_labels, kitti_motion, moving_trace, pixel_depth as pd, pixel_evidence as pe, view_camera

KEYS = (12, 15)


def compare(key, lag, source, small):
  if len(source) != len(small) or len(source) != len(pd.LEFT[key].frames):
    raise ValueError("Incomplete resolution comparison")
  full = pe.summary(key, lag, "all", "any", source)
  reduced = pe.summary(key, lag, "all", "any", small)
  changes = []
  for a, b in zip(source[1:], small[1:], strict=True):
    if a[:2] != b[:2] or any(a[2][k] != b[2][k] for k in ("people", "positive", "empty")):
      raise ValueError("Scoring labels changed with resolution")
    if a[-1]["any"] != b[-1]["any"]:
      changes.append({"seq": key, "lag": lag, "frame": a[0], "positive": a[2]["positive"], "empty": a[2]["empty"],
                      "full": int(a[-1]["any"]), "half": int(b[-1]["any"])})
  counts = ("alert", "detected", "empty_alert", "support", "aligned", "longest_loss")
  both = ("frames", "positive", "empty", "people")
  return {"seq": key, "lag": lag, **{k: full[k] for k in both}, **{f"full_{k}": full[k] for k in counts},
          **{f"half_{k}": reduced[k] for k in counts}, "added": sum(r["half"] for r in changes),
          "removed": sum(r["full"] for r in changes)}, changes


def run(directory, native, out):
  seqs = kitti_labels.load(directory)
  motion = kitti_motion.load(directory, KEYS)
  totals, diff = [], []
  for key in KEYS:
    seq = seqs[key]
    groups = view_camera.frames(directory, key, seq)
    high = pe.load(native, key, scale=1)
    low = pe.load(out, key)
    for lag, a, b in zip(pd.LAGS, high, low, strict=True):
      row, history = compare(key, lag, *(list(pe.frames(seq, motion[key], groups, g, [])) for g in (a, b)))
      totals.append(row)
      diff.extend(history)
  moving_trace.write(out/"pixel_scale.csv", totals)
  moving_trace.write(out/"pixel_changes.csv", diff)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--native", required=True, type=Path)
  parser.add_argument("--out", required=True, type=Path)
  args = parser.parse_args()
  run(args.directory, args.native, args.out)


if __name__ == "__main__":
  main()
