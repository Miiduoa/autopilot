"""Window, blind-interval and warning timing ledgers. Never select predictions using future labels."""
import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, kitti_labels, moving_trace, parallax_side as side
from openpilot.tools.corolla_sil import parallax_side_observe as obs, pixel_depth as pd


def intervals(mask):
  edges = np.diff(np.r_[False, mask, False].astype(int))
  return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)-1, strict=True)


def first(signal, start, allow):
  return next((start+i for i, x in enumerate(signal) if x in allow), None)


def entry(row):
  start, end = int(row["start"]), int(row["end"])
  predicted = first(row["peak"], start, "2")
  return {"seq": row["seq"], "id": row["id"], "side": row["side"], "start": start, "enter": end+1, "prev": row["before"],
          "first_joint": first(row["stage"], start, "V"), "first_peak": first(row["peak"], start, "12"),
          "forecast": predicted, "lead": end+1-predicted if predicted is not None else None,
          "early2": int(predicted is not None and predicted+2 < end+1), "early5": int(predicted is not None and predicted+5 < end+1),
          "first_any": first(row["alarm"], start, "1"), "mid_end": end+len(row["mid_peak"]),
          "mid_peak": first(row["mid_peak"], end+1, "12"), "mid_alarm": first(row["mid_alarm"], end+1, "1")}


def outages(row, poses):
  start = int(row["start"])
  coarse, dense = row["stage"], row["dense"]
  for kind, chars in (("blind", "XLRBMDH"), ("hidden", "H"), ("unpaired", "0")):
    mask = [v == "0" for v in row["peak"]] if kind == "unpaired" else [x in chars and y in chars for x, y in zip(coarse, dense, strict=True)]
    for i, j in intervals(mask):
      section = slice(i, j+1)
      x, z = poses[i, 6], poses[i, 8]
      x1, z1 = poses[j, 6], poses[j, 8]
      yield {"seq": row["seq"], "id": row["id"], "side": row["side"], "kind": kind,
             "start": start+int(i), "end": start+int(j), "frames": int(j-i+1),
             "prev": coarse[i-1] if i else row["before"], "next": coarse[j+1] if j+1 < len(mask) else row["after"],
             "x0": round(float(x), 3), "z0": round(float(z), 3), "x1": round(float(x1), 3), "z1": round(float(z1), 3),
             "pair": sum(c in "12" for c in row["peak"][section]), "seen": coarse[section].count("V"),
             "occ12": sum(c in "12" for c in row["occlusion"][section]),
             "ox_wide": sum(bool(int(c, 16) & 2) for c in row["device"][section])}


def counts(row, poses):
  n = len(row["stage"])
  if (n != len(poses) or n != int(row["end"])-int(row["start"])+1 or len(row["percent"]) != 2*n
      or any(obs.zone(p) != row["side"] for p in poses)):
    raise ValueError("Geometry outside the side window")
  c = Counter(episodes=1, frames=n, from_mid=int(row["before"] == "mid"), to_mid=int(row["after"] == "mid"))
  for (a, b, eyes, occ, device, peak, alarm), p in zip(zip(*(row[k] for k in ("stage", "dense", "eyes", "occlusion", "device", "peak", "alarm")),
                                                          strict=True), poses, strict=True):
    use = peak != "-"
    if (a not in side.CODES or b not in side.CODES or use != (int(row["seq"]) in pd.LEFT and p[0] > 0)
        or (alarm != "-") != use or peak not in "-012" or alarm not in "-01" or (peak == "2" and alarm != "1")):
      raise ValueError("Invalid visibility or observation")
    paired = peak in "12"
    valid = abs(p[6]) <= 6. and p[8] >= 3.
    c[a] += 1
    c.update(left=int(eyes in "13"), right=int(eyes in "23"), each=int(eyes == "3"), occ12=int(occ in "12"),
             dense_change=int(a != b), shared_blind=int(a != "V" and b != "V"), shared_hidden=int(a == b == "H"),
             usable=int(use), in_grid=int(use and valid), pair=int(paired), forecast=int(peak == "2"), any_alarm=int(alarm == "1"),
             blind_use=int(use and a != "V"), blind_pair=int(a != "V" and paired), hidden_pair=int(a == "H" and paired),
             grid_visible=int(use and valid and a == "V"), grid_pair=int(valid and a == "V" and paired),
             ox_narrow=int(int(device, 16) & 1 != 0), ox_wide=int(int(device, 16) & 2 != 0), os_narrow=int(int(device, 16) & 4 != 0),
             os_wide=int(int(device, 16) & 8 != 0), blind_wide=int(a != "V" and b != "V" and bool(int(device, 16) & 2)))
  return c


def lenses():
  for sensor in side.SENSORS:
    for lens in side.LENSES:
      spec = getattr(side.DEVICE_CAMERAS["tizi", sensor], lens)
      ratio = spec.width/(2*spec.focal_length)
      vertical = spec.height/(2*spec.focal_length)
      yield {"device": "tizi", "sensor": sensor, "view": lens, "width": spec.width, "height": spec.height, "focal": spec.focal_length,
             "hfov": math.degrees(2*math.atan(ratio)), "vfov": math.degrees(2*math.atan(vertical)),
             "half_x_z3": 3*ratio, "half_x_z5": 5*ratio, "half_x_z8": 8*ratio}


def run(directory, reports):
  rows = bound_report.read(reports/"parallax_side_windows.csv")
  labels = kitti_labels.load(directory)
  by_key = defaultdict(Counter)
  events, blind = [], []
  for row in rows:
    key, pid = int(row["seq"]), int(row["id"])
    data = labels[key].people
    poses = data[(data[:, 1] == pid) & (data[:, 0] >= int(row["start"])) & (data[:, 0] <= int(row["end"]))]
    metrics = counts(row, poses)
    by_key[key, row["side"]].update(metrics)
    if row["after"] == "mid":
      events.append(entry(row))
    blind.extend(outages(row, poses))
  columns = list(dict.fromkeys([*side.CODES, *(k for c in by_key.values() for k in c)]))
  summary = [{"seq": key, "source": "stereo" if key in pd.LEFT else "labels", "side": direction,
              **{k: by_key[key, direction][k] for k in columns}} for key in labels for direction in ("L", "R")]
  return {"summary": summary, "entries": events, "outages": blind, "lenses": list(lenses())}


def main():
  cli = argparse.ArgumentParser(description=__doc__)
  cli.add_argument("directory", type=Path)
  cli.add_argument("--reports", type=Path, required=True)
  cli.add_argument("--out", type=Path, required=True)
  args = cli.parse_args()
  args.out.mkdir(exist_ok=True, parents=True)
  for name, rows in run(args.directory, args.reports).items():
    moving_trace.write(args.out/f"parallax_side_{name}.csv", rows)


if __name__ == "__main__":
  main()
