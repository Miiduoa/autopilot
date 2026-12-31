"""Audit visibility, engagement, requested braking and measured motion through first pedestrian contact."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, crossing_range as experiment, crossing_rays as rays, crossing_rays_sil as camera
from openpilot.tools.corolla_sil import moving_replay as replay, moving_trace, plant


def window(case, result):
  """Rebase clocks and position at the instant the occlusion ends, retaining actual controller history."""
  start = 10*case.pre
  if len(result.t) != start+10*(rays.N-1)+1:
    raise ValueError("Incomplete run")
  cols = {k: v[start:] for k, v in result.cols.items()}
  cols["x"] = cols["x"]-cols["x"][0]
  return replace(result, t=result.t[:len(cols["x"])], cols=cols, sources=result.sources[start:])


def scoring(case, result):
  """Use the earlier 10 Hz label/100 Hz swept contact convention, plus a separate static-front check."""
  truth = rays.world("stay", 30).scene.gt.copy()
  truth[:, 8] += case.gap-rays.LINE
  stats = replay.score(truth, result, -replay.BUMPER)
  x, v = result.cols["x"], result.cols["v_true"]
  crossed = np.flatnonzero(x >= case.gap)
  if crossed.size:
    k = int(crossed[0])
    fraction = (case.gap-x[k-1])/(x[k]-x[k-1])
    time = (k-1+fraction)/100.
    impact = 3.6*(v[k-1]+fraction*(v[k]-v[k-1]))
    if (not stats["contact"] or stats["contact_type"] != "front" or abs(stats["contact_s"]-time) > 1e-8 or
        abs(stats["impact_kph"]-impact) > 1e-8):
      raise ValueError("Different first interval")
  elif stats["contact"] or abs(x[-1]-stats["advanced_m"]) > 1e-8:
    raise ValueError("Unexpected endpoint")
  return stats


def verify_motion(case, result):
  replay.validate(result)
  c = result.cols
  p = plant.CorollaPlant(replay.PLANTS[case.plant], v0=30./3.6)
  for i in range(len(result.t)):
    active = i >= 51
    if (active != bool(c["enabled"][i]) or active != bool(c["controls_allowed"][i]) or
        (active and not c["can_valid"][i]) or bool(c["acc_sent"][i]) != (i % 3 == 0)):
      raise ValueError("Unexpected simulated authority or packet timing")
    if (i % 3 and (c["pcm_cmd"][i] != c["pcm_cmd"][i-1] or c["permit_braking"][i] != c["permit_braking"][i-1])):
      raise ValueError("Receipt changed without transmission")
    if (p.x, p.v, p.a) != (c["x"][i], c["v_true"][i], c["a_true"][i]):
      raise ValueError("Flat plant playback diverged")
    p.step(float(c["pcm_cmd"][i]), bool(c["permit_braking"][i]), driver_accel=0. if i < 50 else None)


def verify_inputs(case, trial):
  result, decisions, frames, on = trial
  verify_motion(case, result)
  c = result.cols
  start = 10*case.pre
  line = float(c["x"][start]+case.gap)
  if len(decisions)*5 != len(result.t)+4 or len(on) != rays.N or len(frames) != rays.N:
    raise ValueError("Truncated inputs")
  if case.source == "rays":
    # Hold the box at 18 m in the original world. Translate the two viewpoints by the same amount.
    scene = rays.world("stay", 30)
    distances = [rays.LINE-(line-x) for x in c["x"][start::10]]
    if camera.observe(scene, "stay", distances, 10) != frames:
      raise ValueError("Camera and replay disagree")
  elif frames != [rays.Evidence(count=3)]*rays.N:
    raise ValueError("Expected continuous synthetic cue")
  expected = camera.reconstruct(frames, "wide", case.delay) if case.delay else np.ones(rays.N, bool)
  np.testing.assert_array_equal(on, expected)
  for i, decision in enumerate(decisions):
    tick = i*5
    present = tick >= start and expected[(tick-start)//10]
    selected = line if present and c["x"][tick] < line else None
    demand, stop = replay.forecast(c["x"][tick], c["vEgo"][tick], c["aEgo"][tick], selected or 0., selected is not None, None)
    if decision != replay.Decision((line,) if present else (), selected, demand, stop):
      raise ValueError("Forecast received the wrong input")
  return window(case, result)


def stamp(case):
  return {"plant": case.plant, "lead_in_s": case.pre/10., "gap_m": case.gap, "source": case.source, "delay_s": case.delay/10.}


def at(mask):
  hits = np.flatnonzero(mask)
  if not hits.size:
    raise ValueError("Missing event in the stationary-approach experiment")
  return int(hits[0])


def score(case, trial):
  result = verify_inputs(case, trial)
  full, _, frames, on = trial
  stats = scoring(case, result)
  c, t = result.cols, result.t
  keep = t <= stats["end_s"]+1e-10
  active = keep & (c["enabled"] > 0.)
  sent = active & (c["acc_sent"] > 0.) & (c["permit_braking"] > 0.)
  seen = 10*at([f.warning for f in frames])
  warning = 10*at(on)
  eligible = at(active & (t >= warning/100.-1e-10))
  target = at(keep & (c["a_target"] <= -.5))
  plan = at(active & (c["a_target"] <= -.5))
  control = at(active & (c["accel_cmd"] <= -.5))
  onset = at(sent & (c["pcm_cmd"] <= -.1))
  receipt = at(sent & (c["pcm_cmd"] <= -.5))
  decel = at(active & (c["a_true"] <= -.5))
  if (warning-seen != case.delay*10 or not warning <= target <= plan or not eligible <= plan <= control <= receipt <= decel
      or not eligible <= onset <= receipt or abs(c["v_true"][0]*3.6-30.) > .002):
    raise ValueError("Unexpected stage order or entry speed")
  hit = stats["contact"]
  if not hit and (not stats["terminal_stop"] or stats["restarts"]):
    raise ValueError("Unresolved run or restart")
  # Lower bound in the flat model only: instantaneous maximum deceleration even at contact.
  maximum = -plant.ACCEL_MIN*replay.PLANTS[case.plant].gain
  short = (stats["impact_kph"]/3.6)**2/(2*maximum) if hit else None
  gap = case.gap-c["x"]
  if stats["peak_decel"] > maximum+1e-8:
    raise ValueError("Model deceleration exceeds the bound")
  return {**stamp(case), "entry_kph": float(c["v_true"][0]*3.6), "enabled_s": (at(full.cols["enabled"])-10*case.pre)/100.,
          "seen_s": seen/100., "previous_gap_m": None if not seen else float(gap[seen-10]), "seen_gap_m": float(gap[seen]),
          "rays": frames[seen//10].count if case.source == "rays" else None,
          "wait_s": warning/100., "wait_gap_m": float(gap[warning]), "target_s": target/100., "plan_s": plan/100.,
          "control_s": control/100., "onset_s": onset/100., "onset_cmd": float(c["pcm_cmd"][onset]),
          "pcm_s": receipt/100., "pcm_gap_m": float(gap[receipt]), "decel_s": decel/100., "decel_gap_m": float(gap[decel]),
          "pcm_min": float(c["pcm_cmd"][sent].min()), "min_m": 0. if hit else float(gap[-1]), "short_floor_m": short,
          **{k: stats[k] for k in ("peak_decel", "advanced_m", "stop_s", "terminal_stop", "contact_s", "impact_kph", "end_s")},
          "blocked": full.blocked_tx, "can_invalid": full.can_invalid, "rx_invalid": full.safety_invalid}


def prior(case, row, rays_table, restart):
  if case.pre or case.gap != 18 or case.source != "rays":
    return
  if case.plant == "nominal":
    saved, = [r for r in rays_table if r["scene"] == "stay" and r["rule"] == "wide" and r["kph"] == "30"
              and r["delay"] == str(case.delay) and r["plant"] == case.plant]
    moving_trace.verify({k: row[k] for k in ("stop_s", "terminal_stop", "contact_s", "impact_kph", "advanced_m", "min_m")}, saved)
  saved, = [r for r in restart if r["seq"] == "17" and r["start"] == "10" and r["kph"] == "30" and r["rule"] == "hold"
            and r["delay"] == str(case.delay) and r["plant"] == case.plant]
  moving_trace.verify({k: row[k] for k in ("wait_s", "plan_s", "pcm_s", "decel_s", "contact_s", "impact_kph")}, saved)


def compare(a, b, end):
  """Require matched motion and actual deliveries up to and including the contact interpolation interval."""
  stop = int(np.ceil(end*100.))+1
  for field in ("acc_sent", "pcm_cmd", "permit_braking", "accel_cmd", "v_true", "a_true", "x"):
    np.testing.assert_array_equal(a.cols[field][:stop], b.cols[field][:stop], err_msg=field)


def common_approach(runs):
  """No early response to the hidden distance, sensor type, or future receipt time."""
  for case, trial in runs.items():
    base = runs[replace(case, gap=18, source="rays", delay=5)]
    early = 10*(case.pre+min(at(trial[3]), at(base[3])))
    if trial[1][:early//5] != base[1][:early//5]:
      raise ValueError("Unexpected differences before a warning")
    for name in ("x", "v_true", "a_true", "vEgo", "aEgo", "pcm_cmd", "permit_braking", "accel_cmd", "a_target", "enabled"):
      n = early+int(name in ("x", "v_true", "a_true", "vEgo", "aEgo", "enabled"))
      np.testing.assert_array_equal(trial[0].cols[name][:n], base[0].cols[name][:n], err_msg=name)


def detail(case, trial):
  if case.plant != "nominal" or case.gap != 18 or case.source != "rays":
    return
  c = window(case, trial[0]).cols
  for i in range(101):
    yield {**stamp(case), "time_s": i/100., "wait": trial[3][i//10], "enabled": bool(c["enabled"][i]),
           "target": float(c["a_target"][i]), "control": float(c["accel_cmd"][i]), "sent": bool(c["acc_sent"][i]),
           "permit": bool(c["permit_braking"][i]), "received": float(c["pcm_cmd"][i]), "motion": float(c["a_true"][i]),
           "gap": float(case.gap-c["x"][i])}


def study(vehicle, reports, load=experiment.capture):
  reference = bound_report.read(reports/"crossing_rays.csv"), bound_report.read(reports/"crossing_restart.csv")
  rows, events, runs = [], [], {}
  for case in experiment.grid():
    if case.plant != vehicle:
      continue
    trial = runs[case] = load(case)
    row = score(case, trial)
    prior(case, row, *reference)
    if case.gap == 18 and case.source == "ideal" and case.pre and case.delay:
      compare(trial[0], runs[replace(case, source="rays")][0], row["end_s"]+case.pre/10.)
    if case.gap == 18 and not case.pre and case.delay != 2:
      compare(trial[0], runs[replace(case, delay=2, source="rays")][0], row["end_s"])
    rows.append(row)
    events.extend(detail(case, trial))
    print(case, row["impact_kph"], row["min_m"], flush=True)
  common_approach(runs)
  return rows, events


def write(out, batches):
  rows, events = zip(*batches, strict=True)
  moving_trace.write(out/"crossing_range.csv", [r for batch in rows for r in batch])
  moving_trace.write(out/"crossing_range_event.csv", [r for batch in events for r in batch])


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", required=True, type=Path)
  parser.add_argument("--out", required=True, type=Path)
  parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
  args = parser.parse_args()
  if args.reports.resolve() == args.out.resolve():
    parser.error("Write into a temporary directory")
  args.out.mkdir(parents=True, exist_ok=True)
  with ProcessPoolExecutor(args.jobs) as pool:
    write(args.out, pool.map(study, replay.PLANTS, [args.reports]*len(replay.PLANTS)))


if __name__ == "__main__":
  main()
