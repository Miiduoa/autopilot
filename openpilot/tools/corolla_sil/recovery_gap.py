"""Desktop gap and reacquisition experiment on a fixed projected depth.

Loss counts are missing 10 Hz receipts following one report at 1.0 s.
Empty-road scores use all 10 s. The same trace with a standing person is
scored through first contact, independently of the empty-road outcome.
No person label enters the controller.
"""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import moving_replay as mr
from openpilot.tools.corolla_sil import recovery_probe as probe
from openpilot.tools.corolla_sil.crowd_score import score
from openpilot.tools.corolla_sil.moving_gate import BUMPER, Virtual
from openpilot.tools.corolla_sil.moving_trace import first, write
from openpilot.tools.corolla_sil.recovery_single import check_prefix

END, RECEIPT = 100, 10
RANGE_M = 34.
GAPS = {"continuous": 0, "gap6": 6, "gap15": 15, "lost": None}


def schedule(mode: str, z: float) -> Virtual:
  rows: list[tuple[float, ...]] = [()] * (END + 1)
  if mode != "none":
    lost = GAPS[mode]
    rows[RECEIPT] = (z,)
    if lost is not None:
      for i in range(RECEIPT + 1 + lost, END + 1):
        rows[i] = (z,)
  return Virtual(tuple(rows), combine=False, hold=3, stopped_hold=12, recheck=False)


def intervals(decisions: list[mr.Decision], until: float) -> dict:
  """Distinguish an expired report from a passed line. Do not infer loss from the end of a clip."""
  used = [d for i, d in enumerate(decisions) if i / 20. <= until + 1e-10]
  on = [i for i, d in enumerate(used) if d.line is not None]
  loss = next((i for i in range(1, len(used)) if used[i - 1].line is not None and used[i].line is None), None)
  resume = next((i for i in on if loss is not None and i > loss), None)
  return {"first_s": on[0] / 20. if on else None, "last_s": on[-1] / 20. if on else None, "used_ticks": len(on),
          "release_s": loss / 20. if loss is not None else None,
          "release_kind": ("passed" if used[loss].candidates else "expired") if loss is not None else "",
          "resume_s": resume / 20. if resume is not None else None}


def changes(result, prior, until: float) -> dict:
  """Compare final plan and actual received ACC commands against the matched zero-duration run."""
  c, b = result.cols, prior.cols
  keep = result.t <= until + 1e-10
  if not np.array_equal(c["acc_sent"][keep], b["acc_sent"][keep]):
    raise RuntimeError("Inconsistent transmission clocks")
  sent = keep & (c["acc_sent"] == 1)
  delta = c["pcm_cmd"] - b["pcm_cmd"]
  changed = sent & (np.abs(delta) > 1e-9)
  return {
    "target_changes": int(np.count_nonzero((keep & (np.abs(c["a_target"] - b["a_target"]) > 1e-9))[::5])),
    "pcm_changes": int(changed.sum()), "first_pcm_change_s": first(changed, 100),
    "max_pcm_delta": float(np.abs(delta[sent]).max(initial=0.)),
  }


def run(kph: int, plant: str) -> list[dict]:
  poses = np.repeat(np.eye(4)[None], END + 1, axis=0)
  empty = np.empty((0, 11))
  scene = mr.Window(-1, 0, END, kph / 3.6, poses, empty, empty)
  no_alert = probe.trial(scene, schedule("none", 0.), plant, 0)
  base = no_alert[1]
  z = float(base.cols["x"][10 * RECEIPT]) + RANGE_M
  person = np.zeros((END + 1, 11))
  person[:, 0] = np.arange(END + 1)
  person[:, 1] = 1
  person[:, 8] = z
  rows = []
  for mode in ("none", *GAPS):
    plan = schedule(mode, z)
    for duration in ((0,) if mode == "none" else (0, 60)):
      metrics, result, log = no_alert if mode == "none" else probe.trial(scene, plan, plant, duration)
      c = result.cols
      check_prefix(result, base, RECEIPT / 10.)
      limits = probe.count(result, END / 10.)
      hit = score(person, result, -BUMPER)
      if duration == 0:
        prior = result
        original_end = hit["end_s"]
      check_prefix(result, prior, limits["first_reduction_s"])
      common = min(hit["end_s"], original_end)
      person_limits = probe.count(result, hit["end_s"])
      person_intervals = intervals(log, hit["end_s"])
      when = np.flatnonzero(c["v_true"] == 0.)
      delta = (c["v_true"] - base.cols["v_true"]) * 3.6
      rows.append({
        "kph": kph, "plant": plant, "mode": mode, "duration_s": duration / 20.,
        "initial_z_m": z, "capture_s": .8, "capture_range_m": z - float(c["x"][80]),
        "receipt_s": 1., "receipt_x_m": float(c["x"][100]), "receipt_kph": float(c["v_true"][100]) * 3.6,
        "range_m": RANGE_M, "reports": sum(bool(row) for row in plan.depths), **intervals(log, END / 10.),
        **limits, **changes(result, prior, END / 10.),
        "empty_stop_s": metrics["stop_s"], "empty_restart_s": metrics["restart_s"], "empty_restarts": metrics["restarts"],
        "empty_stationary_s": int((when < END * 10).sum()) / 100., "empty_terminal_stop": metrics["terminal_stop"],
        "empty_peak_decel": metrics["peak_decel"], "empty_min_pcm": float(c["pcm_cmd"][100:].min()),
        "max_loss_kph": float(-delta.min()), "max_gain_kph": float(delta.max()),
        "empty_less_travel_m": float(base.cols["x"][-1] - c["x"][-1]),
        "person_used_ticks": person_intervals["used_ticks"], "person_probe_ticks": person_limits["probe_ticks"],
        "person_changed_ticks": person_limits["changed_ticks"], "person_end_s": hit["end_s"],
        "contact": hit["contact"], "contact_s": hit["contact_s"], "impact_kph": hit["impact_kph"],
        "person_stop_s": hit["stop_s"], "person_restart_s": hit["restart_s"], "person_restarts": hit["restarts"],
        "person_gap_m": z - hit["end_front"] - .30, "common_end_s": common,
        "common_pcm_changes": changes(result, prior, common)["pcm_changes"],
        **{k: metrics[k] for k in ("can_invalid_ticks", "last_invalid_tick", "first_enabled_tick")},
        "blocked_tx": result.blocked_tx, "can_invalid_after_50": result.can_invalid, "safety_invalid": result.safety_invalid,
        "disengagements": len(result.disengagements),
      })
  return rows


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv":
    parser.error("Expected CSV output")
  rows = []
  for kph in (36, 54):
    for plant in mr.PLANTS:
      rows.extend(run(kph, plant))
      print(kph, plant, len(rows), "completed", flush=True)
  args.csv.parent.mkdir(parents=True, exist_ok=True)
  write(args.csv, rows)


if __name__ == "__main__":
  main()
