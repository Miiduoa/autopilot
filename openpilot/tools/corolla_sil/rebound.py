"""Desktop-only audit of a short-lived synthetic yield request and subsequent speed recovery.

Record intermediate values without changing any return values. Check each
trajectory against the previous empty-road and stationary-person results.
"""
import argparse
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import csv

import numpy as np

from opendbc.car.toyota.carcontroller import CarController
from openpilot.selfdrive.controls.lib import longitudinal_planner as lp
from openpilot.tools.corolla_sil import moving_replay as mr, recheck_control as rc
from openpilot.tools.corolla_sil.crowd import validate
from openpilot.tools.corolla_sil.moving_gate import Virtual
from openpilot.tools.corolla_sil.moving_trace import verify, write
from openpilot.tools.corolla_sil.sim import isolated_params


class Observed(mr.Replay):
  def __init__(self, plan: Virtual, speed: float, plant: str):
    super().__init__(plan, speed, plant)
    self.internals: list[dict] = []
    self.latest: dict = {}

  def snapshot(self) -> None:
    p, cc = self.planner, self.CI.CC
    if not isinstance(cc, CarController):
      raise TypeError("Expected the simulated Toyota controller")
    self.internals.append({
      **self.latest, "filter_after": float(p.v_desired_filter.x), "cruise": float(p.a_cruise),
      "long_i": float(self.LoC.pid.i), "limited": float(cc.prev_accel), "toyota_i": float(cc.long_pid.i),
    })

  def _frames(self, t: float):
    if t > 0.:
      self.snapshot()  # state left by the preceding control calculation
    return super()._frames(t)

  def _run(self):
    # Each replay runs in its own process. Keep the original functions and
    # directly return their values. Never install probes in a device service.
    cruise = lp.get_cruise_accel
    mpc = lp.get_accel_from_plan
    boost = self.planner.accel_boost.update

    def read_speed(v_set, v_used, *args, **kwargs):
      self.latest.update(v_set=float(v_set), v_used=float(v_used))
      return cruise(v_set, v_used, *args, **kwargs)

    def read_mpc(*args, **kwargs):
      accel = mpc(*args, **kwargs)
      self.latest.update(mpc=float(accel))
      return accel

    def read_boost(*args, **kwargs):
      accel = boost(*args, **kwargs)
      self.latest.update(after_boost=float(accel))
      return accel

    with (patch.object(lp, "get_cruise_accel", read_speed), patch.object(lp, "get_accel_from_plan", read_mpc),
          patch.object(self.planner.accel_boost, "update", read_boost)):
      result = super()._run()
    self.snapshot()
    if len(self.internals) != len(result.t) or len(self.log) != 1 + (len(result.t)-1)//5:
      raise RuntimeError("Incomplete observation")
    for key in self.internals[0]:
      result.cols[key] = np.array([row[key] for row in self.internals])
    result.cols["raw"] = np.repeat([d.acceleration for d in self.log], 5)[:len(result.t)]
    return result


def execute(plan: Virtual, kph: int, plant: str, name: str) -> rc.Trace:
  with isolated_params():
    replay = Observed(plan, kph / 3.6, plant)
    result = replay.run()
  validate(result)
  active = [i for i, d in enumerate(replay.log) if d.line is not None]
  metrics = {"wait_s": active[0] / 20. if active else None, "end_s": float(result.t[-1]), "peak_decel": result.max_decel}
  return rc.Trace(name, metrics, result, replay.log)


def traces(speed: int, plant: str, records: list[dict]) -> Iterator[tuple[dict, rc.Trace, rc.Trace]]:
  """Reconstruct each distinct trace once. Verify even rows sharing the same motion."""
  prior = [r for r in records if int(r["initial_kph"]) == speed and r["plant"] == plant]
  if len(prior) != len(rc.RANGES)*len(rc.METHODS):
    raise ValueError("Wrong number of previous comparisons")
  baseline = execute(rc.plan("none", 1.), speed, plant, f"{plant}_{speed}_0")
  x = float(baseline.result.cols["x"][10 * rc.RECEIPT])
  archive = {baseline.run: baseline}
  for r, (distance, method) in zip(prior, ((d, m) for d in rc.RANGES for m in rc.METHODS), strict=True):
    z = x + distance
    plan = rc.plan(method, z)
    if r["run"] not in archive:
      archive[r["run"]] = execute(plan, speed, plant, r["run"])
    trace = archive[r["run"]]
    if not rc.identical(plan, trace):
      raise RuntimeError("Unexplained candidate history")
    verify({"initial_kph": speed, "plant": plant, "method": method, **rc.metrics(trace, baseline, z)}, r)
    if method == "recheck":
      yield r, trace, baseline


def first(mask: np.ndarray) -> float | None:
  return int(np.argmax(mask)) / 100. if mask.any() else None


def timeline(trace: rc.Trace, base: rc.Trace) -> list[dict]:
  r, c, b = trace.result, trace.result.cols, base.result.cols
  rows = []
  for i in range(125, 351):
    rows.append({"tick": i, "waiting": trace.decisions[i//5].line is not None, "source": r.sources[i],
                 **{k: float(c[k][i]) for k in ("raw", "after_boost", "mpc", "v_set", "v_used", "filter_after", "cruise",
                                                "a_target", "long_i", "accel_cmd", "limited", "toyota_i", "pcm_cmd",
                                                "acc_sent", "aEgo", "a_true", "vEgo", "v_true", "x")},
                 **{"ref_" + k: float(b[k][i]) for k in ("v_true", "a_true", "x", "pcm_cmd", "a_target")}})
  return rows


def delta_budget(t: np.ndarray, speed: np.ndarray, accel: np.ndarray, end: float) -> tuple[float, float]:
  """Sum both signs of the between-arm velocity difference up to the earlier contact.

  At tick i the plant has already advanced with a[i], so the first
  acceleration in the sum is at index 1. Include a fractional last step.
  """
  if (t.ndim != 1 or len(t) < 2 or not t.shape == speed.shape == accel.shape or not 0. < end <= t[-1] or
      not np.isfinite((t, speed, accel)).all() or not np.allclose(t, np.arange(len(t))/100., atol=1e-10, rtol=0.) or
      not np.allclose(np.diff(speed), .01 * accel[1:], rtol=0., atol=1e-10)):
    raise ValueError("Invalid clock or inconsistent plant integrals")
  steps = accel[1:] * np.clip(end - t[:-1], 0., .01) * 3.6
  return float(steps[steps < 0.].sum()), float(steps[steps > 0.].sum())


def describe(saved: dict, trace: rc.Trace, base: rc.Trace) -> dict:
  r, c, b = trace.result, trace.result.cols, base.result.cols
  z = float(b["x"][10*rc.RECEIPT]) + float(saved["range_m"])
  ref = rc.metrics(base, base, z)
  own = rc.metrics(trace, base, z)
  end = min(ref["contact_s"], own["contact_s"])
  if not all(np.isfinite(c[k]).all() for k in ("raw", "after_boost", "mpc", "cruise", "v_used", "v_set")):
    raise ValueError("Nonfinite intermediate plan")
  dv = c["v_true"] - b["v_true"]
  loss, gain = delta_budget(r.t, dv, c["a_true"] - b["a_true"], end)
  common = float(np.interp(end, r.t, dv)) * 3.6
  if abs(common - loss - gain) > 1e-8:
    raise ValueError("Inconsistent integral at the common endpoint")
  hit = own["impact_kph"] - ref["impact_kph"]
  start = own["first_s"]
  row = {"run": trace.run, "plant": saved["plant"], "initial_kph": int(saved["initial_kph"]), "range_m": float(saved["range_m"]),
         "first_s": start, "ticks": own["active_ticks"], "ref_s": ref["contact_s"], "contact_s": own["contact_s"],
         "impact_kph": own["impact_kph"], "delta_ms": (own["contact_s"] - ref["contact_s"]) * 1000,
         "delta_kph": hit, "negative_kph": loss, "positive_kph": gain, "common_kph": common,
         "end_time_effect_kph": hit - common, "empty_peak_gain_kph": float(dv.max()) * 3.6}
  metrics = dict.fromkeys(("sent", "release_s", "first_cruise_s", "first_pcm_s", "first_accel_s", "first_faster_s",
                           "min_target", "min_pcm", "min_true", "max_filter_gap", "filter_gap_s", "max_speed_loss_kph",
                           "positive_cruise_ticks", "positive_above_set_ticks", "peak_jerk"))
  if start is not None:
    release = own["last_s"] + .05
    idx = np.arange(len(r.t))
    within = (r.t >= start - 1e-9) & (r.t <= end)
    after = within & (r.t >= release - 1e-9)
    planning = within & (idx % 5 == 0)
    sent = c["acc_sent"] > 0.
    selected = np.array(r.sources) == str(lp.LongitudinalPlanSource.cruise)
    wants = planning & after & selected & (c["a_target"] > 0.) & (np.abs(c["cruise"] - c["a_target"]) < 1e-6)
    if (np.any(np.abs(c["accel_cmd"][within] - c["a_target"][within]) > 1e-5) or
        np.any(np.abs(np.diff(c["limited"])[within[1:]]) > .120001) or
        np.any(np.abs(np.diff(c["pcm_cmd"])[~sent[1:]]) > 1e-8)):
      raise ValueError("Unexpected controller, Toyota rate limit or sample hold")
    target = np.minimum.reduce([c["after_boost"], c["cruise"], c["mpc"]])
    if not np.allclose(c["a_target"][planning], np.clip(target[planning], lp.ACCEL_MIN, lp.ACCEL_MAX), atol=1e-6, rtol=0.):
      raise ValueError("Unexplained longitudinal target")
    gap = c["vEgo"] - c["v_used"]
    j = int(np.argmax(np.where(planning, gap, -np.inf)))
    metrics.update(sent=int((within & ~after & sent).sum()), release_s=release, first_cruise_s=first(wants),
                   first_pcm_s=first(after & sent & (c["pcm_cmd"] > 0.)), first_accel_s=first(after & (c["a_true"] > 0.)),
                   first_faster_s=first(after & (dv > 0.)), min_target=float(c["a_target"][within].min()),
                   min_pcm=float(c["pcm_cmd"][within].min()), min_true=float(c["a_true"][within].min()),
                   max_filter_gap=float(gap[j]), filter_gap_s=j/100., max_speed_loss_kph=float(-dv[within].min())*3.6,
                   positive_cruise_ticks=int(wants.sum()), positive_above_set_ticks=int((wants & (c["vEgo"] >= c["v_set"])).sum()),
                   peak_jerk=float(np.max(np.abs(np.diff(c["a_true"][within]))))*100.)
  return {**row, **metrics}


def batch(speed: int, plant: str, previous: list[dict]) -> tuple[list[dict], list[dict]]:
  results, sample = [], []
  for saved, trace, base in traces(speed, plant, previous):
    results.append(describe(saved, trace, base))
    if speed == 54 and plant == "nominal" and float(saved["range_m"]) == 38.5:
      sample = timeline(trace, base)
  return results, sample


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--previous", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
  args = parser.parse_args()
  with args.previous.open(newline="") as f:
    previous = list(csv.DictReader(f))
  if len(previous) != 84:
    raise ValueError("Expected the full comparison table")
  tasks = [(kph, plant, previous) for kph in rc.SPEEDS for plant in mr.PLANTS]
  results, sample = [], []
  with ProcessPoolExecutor(args.jobs) as pool:
    for rows, detail in pool.map(batch, *zip(*tasks, strict=True)):
      results.extend(rows)
      sample.extend(detail)
  args.out.mkdir(parents=True, exist_ok=True)
  write(args.out / "rebound.csv", results)
  write(args.out / "rebound_timeline.csv", sample)


if __name__ == "__main__":
  main()
