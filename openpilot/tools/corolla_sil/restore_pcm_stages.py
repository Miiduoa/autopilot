"""Measure the first 0.50 s and validate propagation of the original flat-road SIL plant."""
import numpy as np

from opendbc.car.toyota.carcontroller import ACCEL_WINDDOWN_LIMIT, ACCEL_WINDUP_LIMIT
from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import LongitudinalPlanSource
from openpilot.tools.corolla_sil import crossing_restore as sim, moving_replay as replay, restore_pcm_audit as audit

STAGES = ("model", "bias", "a_target", "long_state", "should_stop", "long_f", "long_pd", "long_i", "accel_cmd",
          "limited", "toyota_f", "toyota_pd", "toyota_i", "toyota_out", "before_pack", "pcm_cmd", "hold", "permit_braking",
          "acc_sent", "v_true", "a_true", "aEgo", "filtered")


def first(mask, start, end):
  ticks = np.flatnonzero(mask[start:end])
  return int(ticks[0])+start if len(ticks) else None


def propagation(plant, c, start, end):
  """Check the moving-car segment only. No stop, slope, driver or drag clipping on this interval."""
  p = replay.PLANTS[plant]
  delay = round(100*p.brake_delay)
  if p.brake_delay != p.gas_delay or np.any(c["v_true"][start:end+1] <= 0.):
    raise ValueError("Expected moving flat-road sample with symmetric transport delay")
  idx = np.arange(start, end)
  request = c["pcm_cmd"][idx-delay]
  if np.any((request < 0.) & (c["permit_braking"][idx-delay] == 0.)):
    raise ValueError("Unexpected negative request without braking permission")
  current = c["a_true"][idx]
  applied = request*p.gain
  tau = np.where((applied > current) & (applied > 0.), p.gas_tau, p.brake_tau)
  updated = current+.01/tau*(applied-current)
  np.testing.assert_allclose(updated, c["a_true"][idx+1], atol=1e-10, rtol=0.)
  np.testing.assert_allclose(c["v_true"][idx]+updated*.01, c["v_true"][idx+1], atol=1e-10, rtol=0.)
  return delay


def inspect(pair, cm, guard, original, count):
  """Separate the longitudinal control PID from Toyota's rate bound and second PID."""
  c = guard.cols
  k = (sim.CUT+pair[1])*10
  end = k+audit.PREFIX
  active = np.arange(k, end)
  fresh = active[c["acc_sent"][active] == 1.]
  np.testing.assert_array_equal(fresh, np.arange(k+1, end, 3))
  if (not c["acc_sent"][k-2] or np.any(c["model"][active] > -1.) or np.any(c["a_target"][active] >= 0.)
      or np.any(c["long_state"][active] != LongCtrlState.pid) or np.any(c["should_stop"][active])
      or np.any(c["hold"][active]) or np.any(c["permit_braking"][fresh] == 0.)
      or set(guard.sources[k:end]) != {str(LongitudinalPlanSource.e2e)}):
    raise ValueError("Unexpected controller state, prediction or permit")
  np.testing.assert_allclose(c["a_target"][active], (c["model"]+c["bias"])[active], rtol=0., atol=1e-6)
  for key in ("long_i", "long_pd", "toyota_pd"):
    np.testing.assert_array_equal(c[key][active], 0.)
  for key in ("long_f", "accel_cmd"):
    np.testing.assert_allclose(c[key][active], c["a_target"][active], atol=1e-6, rtol=0.)
  prior = c["limited"][fresh-3]
  bound = np.clip(c["accel_cmd"][fresh], prior+ACCEL_WINDDOWN_LIMIT, prior+ACCEL_WINDUP_LIMIT)
  for key in ("limited", "toyota_f"):
    np.testing.assert_allclose(c[key][fresh], bound, atol=1e-7, rtol=0.)
  for key in ("toyota_out", "before_pack"):
    np.testing.assert_allclose(c[key][fresh], bound+c["toyota_i"][fresh], atol=1e-7, rtol=0.)
  np.testing.assert_allclose(c["pcm_cmd"][fresh], c["before_pack"][fresh], atol=.00050001, rtol=0.)
  positive = c["pcm_cmd"][fresh] > 0.
  negative = first((c["pcm_cmd"] < 0.) & (c["acc_sent"] > 0.), k, end)
  falling = first(c["a_true"] < 0., k, k+110)
  if negative is None or falling is None:
    raise ValueError("No negative request or deceleration on the selected trace")
  lag = propagation(pair[0], c, k, max(end, falling))
  delta = first(abs(c["v_true"][:end]-original.cols["v_true"][:end]) > 1e-8, k, end)
  diff = first((c["pcm_cmd"][:end] != original.cols["pcm_cmd"][:end]) & (c["acc_sent"][:end] > 0.), k, end)
  if diff != fresh[0] or delta != diff+lag+1:
    raise ValueError("Transport timing and control comparison disagree")
  labels = {"plant": pair[0], "delay": pair[1], "cm": cm}
  rows = [{**labels, "t": j/100., "source": guard.sources[j], **{name: float(c[name][j]) for name in STAGES}}
          for j in sorted({k-2, k, *fresh.tolist(), falling})]
  summary = {**labels, "cases": count, "at_s": k/100., "prior_limit": float(prior[0]), "target": float(c["a_target"][k]),
             "first_pcm": float(c["pcm_cmd"][fresh[0]]), "positive": int(positive.sum()),
             "limited_positive": int((positive & (bound > 0.)).sum()), "integral_flip": int((positive & (bound <= 0.)).sum()),
             "nonpositive_from_positive": int((~positive & (bound > 0.)).sum()),
             "first_diff_s": diff/100., "speed_diff_s": delta/100., "negative_s": negative/100.,
             "applied_s": (negative+lag)/100., "decel_s": falling/100., "at_kph": float(c["v_true"][k])*3.6,
             "peak_s": (k+int(c["v_true"][k:k+110].argmax()))/100.,
             "gain_kph": float(c["v_true"][k:k+110].max()-c["v_true"][k])*3.6}
  return summary, rows
