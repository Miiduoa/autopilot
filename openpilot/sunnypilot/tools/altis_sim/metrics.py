"""
What a drive felt like and how safe it was, as numbers.

All of it is computed from the simulated car's true motion, not from what the controller believes.
"""
from itertools import pairwise

import numpy as np

DT = 0.01
JERK_CUTOFF_HZ = 3.0   # people do not feel jerk content above a few Hz, and the seat filters it
STOP_BLANK = 0.4       # s, jerk around the instant the car stops is reported separately as the stop jolt
WARMUP = 3.0           # s, the run starts with controllers at rest, their settling says nothing about the tune


def lowpass(x, cutoff_hz):
  """zero phase Gaussian low pass, -3 dB at cutoff_hz"""
  sigma = np.sqrt(np.log(2.0)) / (2 * np.pi * cutoff_hz) / DT
  k = np.arange(-int(4 * sigma), int(4 * sigma) + 1)
  w = np.exp(-0.5 * (k / sigma) ** 2)
  return np.convolve(np.pad(x, len(k) // 2, mode="edge"), w / w.sum(), mode="valid")


def evaluate(out: dict) -> dict:
  # The virtual plant has no impact physics. Include first contact and discard
  # subsequent samples before filtering acceleration or looking for restarts.
  hit = np.flatnonzero(out["gap"] <= 0.)
  if len(hit):
    out = {k: v[:hit[0] + 1] for k, v in out.items()}
  t, v, a, gap, lead_v = out["t"], out["v"], out["a"], out["gap"], out["lead_v"]
  n = len(t)
  has_lead = ~np.isnan(gap)
  duration = float(t[-1] - t[0])
  m = {"duration": duration, "distance": float(out["x"][-1])}

  # *** safety ***
  if has_lead.any():
    closing = np.where(has_lead, v - np.nan_to_num(lead_v), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
      ttc = np.where(has_lead & (closing > 0.1), gap / closing, np.inf)
      headway = np.where(has_lead & (v > 3.0), gap / v, np.inf)
    m["collision"] = bool(len(hit))
    m["impact_speed"] = max(float(closing[-1]), 0.) if len(hit) else 0.0
    m["min_gap"] = float(max(np.nanmin(gap), 0.0))
    m["min_ttc"] = 0. if len(hit) else float(ttc.min())
    m["min_thw"] = float(max(headway.min(), 0.))
  else:
    m.update(min_gap=np.nan, min_ttc=np.inf, min_thw=np.inf, collision=False, impact_speed=0.0)
  m["max_decel"] = float(-a.min())

  # *** comfort ***
  moving = v > 0.0
  stop_idx = np.where(moving[:-1] & ~moving[1:])[0]
  start_idx = np.where(~moving[:-1] & moving[1:])[0]
  # the jolt at the end of a stop is the deceleration still present when the wheels stop turning
  m["n_stops"] = len(stop_idx)
  m["stop_jolt"] = float(np.mean([-a[max(i - 2, 0):i + 1].min() for i in stop_idx])) if len(stop_idx) else np.nan

  jerk = lowpass(np.gradient(a, DT), JERK_CUTOFF_HZ) if n > 1 else np.zeros_like(a)
  keep = moving & (t >= WARMUP)
  for i in np.concatenate([stop_idx, start_idx]).astype(int):
    keep[max(0, i - round(STOP_BLANK / DT)):i + round(STOP_BLANK / DT)] = False
  if keep.sum() > 100:
    m["jerk_rms"] = float(np.sqrt(np.mean(jerk[keep] ** 2)))
    m["jerk_p99"] = float(np.percentile(np.abs(jerk[keep]), 99))
    m["jerk_max"] = float(np.abs(jerk[keep]).max())
    m["accel_rms"] = float(np.sqrt(np.mean(a[keep] ** 2)))
  else:
    m.update(jerk_rms=0.0, jerk_p99=0.0, jerk_max=0.0, accel_rms=0.0)

  # pedal dancing: how often the car goes from driving to braking and back
  pb = out["permit_braking"] > 0.5
  m["gas_brake_switches_per_min"] = float(np.abs(np.diff(pb.astype(int))).sum() / duration * 60.0) if duration else np.nan
  # reversals of the true acceleration across a +-0.15 dead band
  state, flips = 0, 0
  for x in a[::5]:
    ns = 1 if x > 0.15 else (-1 if x < -0.15 else state)
    if ns != state and state != 0:
      flips += 1
    state = ns
  m["accel_reversals_per_min"] = flips / duration * 60.0 if duration else np.nan

  # *** how well it does the job ***
  if has_lead.any():
    lv = np.nan_to_num(lead_v)
    follow = has_lead & (out["v_cruise"] > v + 1.0)
    m["v_err_rms"] = float(np.sqrt(np.mean((v[follow] - lv[follow]) ** 2))) if follow.sum() > 100 else np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
      thw_all = np.where(has_lead & (v > 5.0), (gap - 6.0) / v, np.nan)
    m["thw_mean"] = float(np.nanmean(thw_all)) if np.isfinite(thw_all).any() else np.nan
    m["thw_std"] = float(np.nanstd(thw_all)) if np.isfinite(thw_all).any() else np.nan

    # launches: the lead really pulls away (reaches 1.5 m/s) while we are standing behind it,
    # timed from the moment the lead starts to roll until we roll
    delays = []
    for i in np.where((lv[:-1] < 1.5) & (lv[1:] >= 1.5) & has_lead[1:])[0]:
      still = np.where(lv[:i] <= 0.05)[0]
      if not len(still) or i - still[-1] > 500 or v[still[-1]] > 0.0:
        continue
      i0 = still[-1]
      j = np.where(v[i0:] > 0.3)[0]
      delays.append(j[0] * DT if len(j) else t[-1] - t[i0])
    m["launch_delay"] = float(np.mean(delays)) if delays else np.nan
    m["launch_delay_max"] = float(np.max(delays)) if delays else np.nan
    # where it comes to rest behind a stopped lead
    gaps = [gap[i + 1] for i in stop_idx if has_lead[i + 1] and lv[i + 1] < 0.3 and gap[i + 1] > 0.0]
    m["stop_gap"] = float(np.mean(gaps)) if gaps else np.nan
    m["stop_gap_min"] = float(np.min(gaps)) if gaps else np.nan
    # time spent standing although the lead is already well away (launch hesitation), and creeping re-stops
    m["restops"] = int(sum(1 for i in stop_idx if has_lead[i + 1] and lv[i + 1] > 1.0))
  else:
    m.update(v_err_rms=np.nan, thw_mean=np.nan, thw_std=np.nan, launch_delay=np.nan, launch_delay_max=np.nan, stop_gap=np.nan, stop_gap_min=np.nan,
             restops=0)

  free = ~has_lead
  if free.sum() > 300:
    vc = out["v_cruise"]
    # overshoot past a set speed, counted from the first time the car reaches it
    over = 0.0
    edges = [0] + list(np.where(np.diff(vc) != 0)[0] + 1) + [n]
    for i0, i1 in pairwise(edges):
      if i1 - i0 < 300 or not free[i0:i1].all():
        continue
      err = (v - vc)[i0:i1]
      direction = -np.sign(err[0]) if abs(err[0]) > 0.5 else 0.0
      if direction == 0.0:
        over = max(over, float(np.abs(err).max()))
      else:
        reached = np.where(direction * err >= 0.0)[0]
        if len(reached):
          over = max(over, float((direction * err[reached[0]:]).max()))
    m["cruise_overshoot"] = over
    settled = free & (np.abs(v - vc) < 1.0)
    m["cruise_err_rms"] = float(np.sqrt(np.mean((v - vc)[settled] ** 2))) if settled.sum() > 200 else np.nan
  else:
    m.update(cruise_overshoot=np.nan, cruise_err_rms=np.nan)
  return m
