"""Evaluate loss just before and after simulated wheel motion with the same two latent worlds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import cruise_restart as cr, lead_evidence as ev, moving_trace

CUTS = (None, 1125, 1140, 1175, 1210)
# Retrospective probe on the first 20 Hz update at or after nominal launch, before wheel-state release.
MICRO = {"nominal": 1135, "slow": 1165}
RULES = ("base", "path", "progress")
TRIALS = ("roll8", "ghost")


def watch(trace, cut):
  """Resolve motion at the first missing update separately from the reported standstill flag."""
  r, _, history, _, _ = trace
  speed = r.cols["v_true"]
  if cut is not None:
    if len(history) <= cut or history[cut-1][2] is None or any(x[2] is not None for x in history[cut:]):
      raise ValueError("Unexpected dropout")
  first = next((i for i in range(cr.START, len(history)) if not history[i][1]), None)
  moving = np.flatnonzero(speed[cr.START:] > 0.)
  return {"cut_s": cr.sec(cut), "first_wheel_s": cr.sec(first),
          "motion_s": cr.sec(cr.START + int(moving[0])) if len(moving) else None,
          "travel_10cm_s": cr.sec(cr.first(r.cols["x"] - r.cols["x"][cr.START] >= .1, cr.START)),
          "speed_01ms_s": cr.sec(cr.first(speed >= .1, cr.START)),
          "at_cut_kph": None if cut is None else float(3.6*speed[cut]),
          "at_cut_stopped": None if cut is None else history[cut][1],
          "at_cut_added": None if cut is None else history[cut][4] and not history[cut][3]}


def study(vehicle, load=ev.capture):
  references, rows, events = {}, [], []
  for cut in (*CUTS, MICRO[vehicle]):
    table = {}
    for case in TRIALS:
      for mode in RULES:
        record = table[case, mode] = load(case, vehicle, mode, silent_from=cut)
        if cut is None:
          references[case, mode] = record
        else:
          ev.same(record, references[case, mode], cut, geometry=True)
        row = ev.score(case, vehicle, mode, record, table[case, "base"])
        side = watch(record, cut)
        if side["motion_s"] != row["launch_s"]:
          raise ValueError("Inconsistent motion detection")
        rows.append({**row, **side, "probe": cut == MICRO[vehicle]})
        print(vehicle, case, mode, cut, row["launch_s"], row["impact_kph"], row["rolling_ticks"], flush=True)
        if case == "ghost" and (cut == MICRO[vehicle] or (vehicle == "nominal" and cut == 1175)):
          r, _, history, _, _ = record
          for i in range(cut-10, cut+31):
            _, wheel, signal, original, held = history[i]
            events.append({"plant": vehicle, "mode": mode, "cut_s": cut/100., "t": i/100.,
                           "both_seen": int(signal is not None), "agrees": int(signal is not None and signal.agrees()),
                           "wheel_stop": int(wheel), "hold": int(held),
                           "original": int(original), "added": int(held and not original), "sent": int(r.cols["acc_sent"][i]),
                           "lead_one": int(r.cols["lead_present"][i]), "permit": int(r.cols["permit_braking"][i]),
                           "accel_cmd": float(r.cols["accel_cmd"][i]),
                           "pcm": float(r.cols["pcm_cmd"][i]), "speed": float(r.cols["v_true"][i]*3.6),
                           "travel": float(r.cols["x"][i]-r.cols["x"][cr.START])})
    for mode in RULES:
      ev.compare(*TRIALS, vehicle, mode, *(table[n, mode] for n in TRIALS))
  return rows, events


def write(out, groups):
  for tag, data in zip(("stability", "event"), zip(*groups, strict=True), strict=True):
    moving_trace.write(out/f"lead_{tag}.csv", [row for group in data for row in group])


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  with ProcessPoolExecutor(args.jobs) as pool:
    write(args.out, pool.map(study, cr.PLANTS))


if __name__ == "__main__":
  main()
