"""Post-hoc isolated occluder tests on persistent geometric KITTI blind spots."""
import argparse
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from openpilot.tools.corolla_sil import bound_report, camera_stereo, kitti_labels, moving_trace, parallax_side as side, view_camera
from openpilot.tools.corolla_sil.pedestrian_eval import verified


def blockers(boxes, pid, left, right):
  """Keep a single neighbouring annotation at a time. Multiple sufficient occluders can coexist."""
  target = boxes[pid]
  if not target[-1]:
    raise ValueError("Expected a pedestrian")
  p = [0., pid, 0., 0., 0., 0., *target[:3]]
  result = []
  for other, row in sorted(boxes.items()):
    if other == pid or row[2]-max(row[3:6]) > target[2]+max(target[3:6]):
      continue
    pair = view_camera.actors([row, target])
    i = side.identify(pair, p)
    if all(side.assess(pair, i, left, right, n, compare=False).stage == "H" for n in (5, 10)):
      result.append(other)
  return result


def run(directory, reports):
  records = bound_report.read(reports/"parallax_side_windows.csv")
  source = verified(directory/"data_tracking_label_2.zip", kitti_labels.LABELS_SHA)
  with ZipFile(BytesIO(source)) as archive:
    for key in sorted({int(row["seq"]) for row in records}):
      left, right = camera_stereo.projections(directory/"data_tracking_calib.zip", key)
      groups, types = defaultdict(dict), {}
      for line in archive.read(f"training/label_02/{key:04d}.txt").decode("ascii").splitlines():
        fields = line.split()
        t, pid = map(int, fields[:2])
        if fields[2] == "DontCare":
          continue
        h, w, length, x, y, z, yaw = map(float, fields[10:])
        groups[t][pid] = (x, y, z, h, w, length, yaw, fields[2] == "Pedestrian")
        types[t, pid] = fields[2]
      for row in records:
        if int(row["seq"]) != key:
          continue
        pid = int(row["id"])
        for j, (a, b) in enumerate(zip(row["stage"], row["dense"], strict=True)):
          if a != "H" or b != "H":
            continue
          t = int(row["start"])+j
          others = blockers(groups[t], pid, left, right)
          yield {"seq": key, "id": pid, "frame": t, "z": groups[t][pid][2], "occ": row["occlusion"][j],
                 "peak": row["peak"][j], "eyes": row["eyes"][j], "sufficient": len(others),
                 "occluders": "|".join(f"{types[t, i]}#{i}" for i in others),
                 "occluder_z": "|".join(str(groups[t][i][2]) for i in others)}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(exist_ok=True, parents=True)
  moving_trace.write(args.out/"parallax_side_blockers.csv", list(run(args.directory, args.reports)))


if __name__ == "__main__":
  main()
