"""Offline attribution of warning candidates to the first pedestrian contacts in saved replays.

The match belongs to the capture-time box, not the tracker ID at a later frame.
Selection means contributing a candidate, not controlling the simulated brake.
No replay or model inference is run here.
"""
import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import kitti_labels, kitti_motion, kitti_moving, kitti_regionlets
from openpilot.tools.corolla_sil.kitti_occupancy import LAG
from openpilot.tools.corolla_sil.kitti_tracks import FPS
from openpilot.tools.corolla_sil.moving_eval import owners, reference
from openpilot.tools.corolla_sil.moving_projection import Prediction, anticipate, points, predictions

SOURCES = {"public": "regionlets", "square": "square", "faster": "faster"}
ARMS = (("moving", "either", 0), ("early", "cross", 3))


def _reports(directory: Path, source: str) -> list[dict]:
  from openpilot.tools.corolla_sil.moving_replay import PLANTS, WINDOWS

  result = []
  expected = {(*window, plant) for window, plant in product(WINDOWS, PLANTS)}
  for prefix, method, hold in ARMS:
    path = directory / f"{prefix}_{source}_replay.csv"
    with path.open(newline="") as stream:
      rows = [r for r in csv.DictReader(stream) if (r["source"], r["method"], r["hold"]) == (SOURCES[source], method, str(hold))]
    keys = {(int(r["seq"]), int(r["start"]), int(r["end"]), r["plant"]) for r in rows}
    if len(rows) != len(expected) or keys != expected:
      raise ValueError(f"Missing, duplicate or unexpected replay windows in {path}")
    result.extend(rows)
  return result


def _contacts(row: dict) -> tuple[int, ...]:
  """Use the primary integrated-pose replay, including all IDs tied at first contact."""
  start, end, n = (int(row[k]) for k in ("start", "end", "frames_scored"))
  stop = float(row["end_s"])
  # The CSV rounds seconds to five decimals. frames_scored was computed before rounding.
  if not (0 <= start < end and 1 <= n <= end - start + 1 and (n - 1) / FPS <= stop <= n / FPS):
    raise ValueError("Inconsistent replay cutoff")
  if row["contact"] == "False":
    if (any(row[k] for k in ("contact_s", "contact_id", "contact_ids")) or
        n != end - start + 1 or stop != (end - start) / FPS):
      raise ValueError("Invalid no-contact replay")
    return ()
  if row["contact"] != "True" or float(row["contact_s"]) != stop or stop > (end - start) / FPS:
    raise ValueError("Invalid contact time")
  ids = tuple(map(int, row["contact_ids"].split("+")))
  if ids != tuple(sorted(set(ids))) or ids[0] < 0 or ids[0] != int(row["contact_id"]):
    raise ValueError("Invalid first-contact IDs")
  return ids


def attribute(row: dict, seq: kitti_labels.Sequence, captures: np.ndarray, owner: np.ndarray, pred: Prediction) -> list[dict]:
  """One row per tied person, or one with blank person fields for a no-contact window.

  Seconds are relative to window start. Label time is clipped at zero, and the
  original first annotation frame is retained separately. A match or selection
  is first usable on receipt, two recording frames after its capture.
  """
  contacts = _contacts(row)
  start, end, hold, n = (int(row[k]) for k in ("start", "end", "hold", "frames_scored"))
  if (end >= seq.frames or (pred.method, hold) not in {(m, h) for _, m, h in ARMS} or pred.method != row["method"] or
      owner.shape != (len(captures),) or np.any(pred.frame != captures[pred.index, 0] + LAG)):
    raise ValueError("Incompatible replay or observation timing")
  # Tracker history may be warm. As in moving_replay.schedule, discard pre-window captures.
  use = (captures[pred.index, 0] >= start) & (pred.frame < start + n)
  ticks = pred.frame[use] - start
  selected = pred.selected[use]
  ids = owner[pred.index[use]]

  def first(mask: np.ndarray) -> float | None:
    return int(ticks[mask].min()) / FPS if mask.any() else None

  alert = first(selected)
  if alert != (float(row["alert_s"]) if row["alert_s"] else None):
    raise ValueError("Reconstructed warning disagrees with saved replay")
  # A new nonempty set replaces all earlier candidates, even during the hold.
  last = int(ticks[selected].max()) if alert is not None else -1
  active = alert is not None and last + hold >= n - 1
  common = {k: row[k] for k in ("seq", "start", "end", "source", "method", "hold", "plant", "frames_scored",
                                "end_s", "contact", "contact_s", "contact_ids", "alert_s")}
  common.update(active_at_end=active, unmatched_selected=bool((selected & (ids < 0)).any()))
  result = []
  for pid in contacts or (None,):
    first_frame = label = match = chosen = None
    contributes_first = contributes_last = other_only = other_matched = None
    if pid is not None:
      labels = seq.people[seq.people[:, 1] == pid, 0]
      if not np.any((labels >= start) & (labels < start + n)):
        raise ValueError("No label for contact ID before cutoff")
      first_frame = int(labels.min())
      label = (int(labels[labels >= start].min()) - start) / FPS
      mine = ids == pid
      match, chosen = first(mine), first(mine & selected)
      # Other-only includes unattributed boxes. Count other matched people separately.
      other_only = alert is not None and chosen is None
      other_matched = bool((selected & ~mine & (ids >= 0)).any())
      contributes_first = chosen is not None and chosen == alert
      contributes_last = active and bool((mine & selected & (ticks == last)).any())
    times = {"label": label, "match": match, "selected": chosen}
    result.append({
      **common, "person_id": pid, "first_label_frame": first_frame,
      "pre_window_label": first_frame < start if first_frame is not None else None,
      **{f"{name}_s": value for name, value in times.items()},
      **{f"{name}_lead_s": float(row["contact_s"]) - value if value is not None else None for name, value in times.items()},
      "other_only": other_only, "other_matched": other_matched, "in_first_alert": contributes_first, "active_person_at_end": contributes_last,
    })
  return result


def evaluate(directory: Path, cache: Path, reports: Path, source: str) -> list[dict]:
  sequences = kitti_labels.load(directory)
  motions = kitti_motion.load(directory, keys=kitti_moving.SAMPLES)
  rows = []
  for name in SOURCES if source == "all" else (source,):
    saved = _reports(reports, name)
    raw = kitti_regionlets.load(directory) if name == "public" else {}
    for key, motion in motions.items():
      seq = sequences[key]
      obs = reference(seq, raw[key]) if name == "public" else kitti_moving.track(cache, key, name)
      captures = points(seq.p2, obs)
      forecasts = predictions(captures, motion)
      by_method = {p.method: p for p in forecasts + anticipate(forecasts)}
      # Labels enter only after the full anonymous forecasts are fixed.
      owner = owners(seq, obs)
      for row in saved:
        if int(row["seq"]) == key:
          rows.extend(attribute(row, seq, captures, owner, by_method[row["method"]]))
  return rows


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--source", choices=("all", *SOURCES), default="all")
  args = parser.parse_args()
  rows = evaluate(args.directory, args.cache, args.reports, args.source)
  args.csv.parent.mkdir(parents=True, exist_ok=True)
  with args.csv.open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
      writer.writerow({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
  main()
