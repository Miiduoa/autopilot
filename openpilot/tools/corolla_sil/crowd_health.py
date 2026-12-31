"""Post-hoc diagnostic only. Measure how often a busy scene abruptly loses all outputs.

Only an exact match of the ENTIRE input stream permits reuse of a previous
SIL run. The detector's true health is unavailable in the recorded data.
"""
from collections import deque
import csv
from pathlib import Path
import argparse

from openpilot.tools.corolla_sil.crowd import Frame, Stream, project
from openpilot.tools.corolla_sil.kitti_labels import load
from openpilot.tools.corolla_sil.kitti_tracks import FRAMES, SOURCES, track

HISTORY = 5
MIN_TRACKS = 3
START = 30


def watch(stream: Stream) -> Stream:
  """Encode an abrupt total loss after five busy frames as an outage until a new observation."""
  recent: deque[int] = deque(maxlen=HISTORY)
  output: list[Frame] = []
  suspect = False
  for frame in stream:
    if frame is None:
      recent.clear()
    elif frame:
      suspect = False
      recent.append(len(frame))
    else:
      suspect |= len(recent) == HISTORY and min(recent) >= MIN_TRACKS
      recent.append(0)
    output.append(None if suspect else frame)
  return tuple(output)


def audit(stream: Stream) -> dict:
  n = len(stream)
  if n < START + 14 or None in stream:
    raise ValueError("Expected a complete detector timeline through the test window")
  baseline = watch(stream)
  starts = range(HISTORY, n - 13)  # 12 delivered captures required, final two arrive beyond the sequence
  flagged = 0
  partial = 0
  bystander = ((999999, 5., 10.),)
  for i in starts:
    # No ground truth. The harmful effect of a fault depends on the scene and vehicle state.
    prefix = stream[:i]
    flagged += int(watch(prefix + ((),) * 12)[i:] == (None,) * 12)
    partial += int(None in watch(prefix + (bystander,) * 12)[i:])
  forced = stream[:START] + (None,) * (n - START)
  silent = stream[:START] + ((),) * (n - START)
  return {
    "frames": n, "empty": stream.count(()), "marked": baseline.count(None),
    "onsets": len(starts), "all_lost_flagged": flagged, "one_left_flagged": partial,
    "same_as_baseline": baseline == stream, "same_as_outage_3s": watch(silent) == forced,
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("cache", type=Path)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  seq = load(args.directory)
  rows = []
  for key in FRAMES:
    for source in SOURCES:
      stream = project(seq[key].p2, track(args.cache, key, source, "guarded"))
      rows.append({"seq": key, "source": source, **audit(stream)})
  with args.csv.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
  main()
