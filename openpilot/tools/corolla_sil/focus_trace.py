"""Identify how a recorded detection could reach vehicle selection. Only the offline scorer sees labels."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import focus_pair, focus_replay, kitti_labels, kitti_motion, moving_eval, moving_trace, receipt_trace
from openpilot.tools.corolla_sil import video_eval, video_tracker
from openpilot.tools.corolla_sil.moving_gate import Virtual

PERSON = 5


def diagnostic(seq, raw, observations, stream, mask, source, window):
  """One-to-one matching before and after the regular tracker. Do not match the same person twice in one stream."""
  assigned = moving_eval.owners(seq, observations)
  rows = []
  for frame in range(window.start, window.end+1):
    truth = seq.people[seq.people[:, 0] == frame]
    target = np.flatnonzero(truth[:, 1] == PERSON)
    if not len(target):
      continue
    group = raw[raw[:, 0] == frame]
    ids = np.arange(1, len(group)+1)
    match = video_eval.associate(group[:, 1:5], group[:, 5], ids, truth[:, 2:6])
    chosen = match[target[0]]
    candidate = group[chosen-1] if chosen > 0 else None
    score = float(candidate[5]) if candidate is not None else None
    best_iou = float(video_tracker.iou_matrix(group[:, 1:5], truth[target, 2:6]).max(initial=0.))
    tracked = np.flatnonzero((assigned == PERSON) & (stream.frames == frame))
    if len(tracked) > 1:
      raise ValueError("Duplicate tracked match")
    i = int(tracked[0]) if len(tracked) else None
    label = truth[target[0]]
    rows.append({"frame": frame, "time_s": (frame-window.start)/10., "source": source,
                 "label_height_px": label[5]-label[3], "occlusion": int(label[10]), "max_iou": best_iou, "raw_score": score,
                 "track": int(stream.tracks[i]) if i is not None else None,
                 "tracked_score": float(stream.score[i]) if i is not None else None, "alert": bool(i is not None and mask[i])})
  return assigned, rows


def packets(case, mode, primary, extra, decision):
  """Use synthetic references to check exact depth attribution, including simultaneous choices."""
  packets_by_frame = [[] for _ in range(case.scene.end-case.scene.start+1)]
  tags = {}
  for name, (stream, owners, z, mask) in zip(("square", "focus"), (
      (*primary, decision.primary_z, decision.prior),
      (*extra, decision.focus_z, decision.new if mode == "extra" else decision.confirmed)), strict=True):
    if mode == "prior" and name == "focus":
      continue
    delay = case.delay+int(name == "focus" and mode == "late")
    for i in np.flatnonzero(mask & (stream.frames >= case.scene.start) & (stream.frames+delay <= case.scene.end)):
      receipt = int(stream.frames[i])-case.scene.start+delay
      index = len(tags)
      tags[index] = (name, int(stream.frames[i]), int(owners[i]))
      packets_by_frame[receipt].append(moving_trace.Box(receipt, index, float(z[i]), None))
  return packets_by_frame, tags


def mismatch(scene, result, cutoff, capture, select):
  """Displacement from the recording at equal 10 Hz sample times through first contact."""
  z = scene.poses[:, 2, 3]
  if (result.cols["x"][::10].shape != z.shape or not 0 <= capture <= select < len(z)
      or select/10. > cutoff+1e-10):
    raise ValueError("Unaligned recording and simulator")
  delta = result.cols["x"][::10]-z
  score = delta[np.arange(len(delta))/10. <= cutoff+1e-10]
  return {"at_capture_m": float(delta[capture]), "at_choice_m": float(delta[select]),
          "beyond_1m_s": moving_trace.first(np.abs(score) > 1., 10), "beyond_2m_s": moving_trace.first(np.abs(score) > 2., 10),
          "largest_abs_m": float(np.max(np.abs(score)))}


def trace(case, mode, current, primary, extra, decision):
  metrics, result, log = current
  boxes, tags = packets(case, mode, primary, extra, decision)
  ticks = receipt_trace.tag(boxes, Virtual(case.plans[mode], False, stopped_hold=12, recheck=True), result.cols["x"], log, metrics["end_s"])
  picked = [(i, t.chosen) for i, t in enumerate(ticks) if t.chosen]
  direct = [(i, b) for i, group in picked for b in group if tags[b.owner][2] == PERSON]
  delivered = [(i, b) for i, batch in enumerate(boxes) for b in batch if tags[b.owner][2] == PERSON and i/10. <= metrics["end_s"]]
  row = {"run": case.name, "mode": mode, "first_receipt_5_s": delivered[0][0]/10. if delivered else None,
         "first_choice_5_s": direct[0][0]/20. if direct else None}
  if picked:
    tick, group = picked[0]
    target = float(group[0].bound)
    x = float(result.cols["x"][5*tick])
    v = float(result.cols["v_true"][5*tick])
    first = {"first_s": tick/20., "first_frame": "|".join(str(tags[b.owner][1]) for b in group),
             "first_person": "|".join(str(tags[b.owner][2]) for b in group),
             "first_source": "|".join(tags[b.owner][0] for b in group),
             "target_m": target, "x_m": x, "remaining_m": target-x, "speed_kph": v*3.6,
             "synthetic_accel": log[tick].acceleration}
  else:
    first = dict.fromkeys(("first_s", "first_frame", "first_person", "first_source", "target_m", "x_m",
                           "remaining_m", "speed_kph", "synthetic_accel"))
  if first["first_s"] != metrics["wait_s"]:
    raise ValueError("First choice mismatch")
  if not picked or picked[0][0] % 2 or len(picked[0][1]) != 1:
    raise ValueError("Case 77 requires one first choice on a recording tick")
  errors = mismatch(case.scene, result, metrics["end_s"], tags[picked[0][1][0].owner][1]-case.scene.start, picked[0][0]//2)
  if abs(errors["largest_abs_m"] - metrics["max_path_z_error_m"]) > 1e-8:
    raise ValueError("Displacement mismatch")
  return {**row, **first, **errors, **{k: metrics[k] for k in ("plan_s", "pcm_s", "decel_s", "peak_decel", "contact_id",
                                                     "contact_s", "impact_kph", "gps_contact_s", "gps_impact_kph")}}


def run(directory, cache, focus, reports):
  case, = [c for c in focus_replay.study(directory, reports, cache, focus, (15,)) if c.name == "77"]
  _, traces = focus_replay.evaluate(case)
  seq = kitti_labels.load(directory)[15]
  motion = kitti_motion.load(directory, keys=[15])[15]
  wide, center = focus_replay.streams(15, cache, focus)
  a, obs_a = focus_pair.track(wide, seq.frames, seq.p2)
  b, obs_b = focus_pair.track(center, seq.frames, seq.p2)
  flags = focus_pair.select(a, b, motion, seq.p2, case.scene.start)
  owner_a, original = diagnostic(seq, wide, obs_a, a, flags.prior, "square", case.scene)
  owner_b, zoom = diagnostic(seq, center, obs_b, b, flags.focus, "focus", case.scene)
  rows = []
  for mode in focus_pair.MODES:
    _, _, current = traces[case.plans[mode]]
    rows.append(trace(case, mode, current, (a, owner_a), (b, owner_b), flags))
  return original+zoom, rows


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--focus", type=Path, required=True)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(exist_ok=True, parents=True)
  capture, result = run(args.directory, args.cache, args.focus, args.reports)
  moving_trace.write(args.out/"focus_trace.csv", result)
  moving_trace.write(args.out/"focus_match.csv", capture)


if __name__ == "__main__":
  main()
