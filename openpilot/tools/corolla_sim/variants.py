"""
Code variants the simulation can compare. "current" is the code as checked out with the settings a device starts with;
"baseline" switches the Corolla specific changes of this fork off again, which gives upstream sunnypilot behavior.

The fork changes two things in the longitudinal path of this car, and both are on unless the owner turns them off:
the steering limit curve speed (COROLLA_TUNE=0 takes it out) and Light Standstill Hold (a CarParamsSP flag).
"""
import contextlib
import os

from opendbc.sunnypilot.car.toyota.values import ToyotaFlagsSP

BASELINE = {"COROLLA_TUNE": "0"}


def _tss2_smooth(CP, CP_SP):
  CP_SP.flags |= ToyotaFlagsSP.TSS2_SMOOTH.value


def _light_hold(CP, CP_SP):
  CP_SP.flags |= ToyotaFlagsSP.LIGHT_STANDSTILL_HOLD.value


# variant -> (environment overrides, CarParams patch, toggles)
VARIANTS: dict[str, tuple[dict, object, dict]] = {
  "current": ({}, _light_hold, {}),
  "current_no_light_hold": ({}, None, {}),                                # Light Standstill Hold switched off in the settings
  "baseline": (BASELINE, None, {}),
  "baseline_tss2_smooth": (BASELINE, _tss2_smooth, {}),                   # upstream with the "Toyota TSS2 smooth" tune
  "baseline_scc_vision": (BASELINE, None, {"SmartCruiseControlVision": True}),  # upstream with Smart Cruise Control - Vision on
  "current_scc_vision": ({}, _light_hold, {"SmartCruiseControlVision": True}),
}


@contextlib.contextmanager
def apply(name: str):
  env, cp_patch, toggles = VARIANTS[name]
  # each variant keeps its toggles in a params store of its own, never the one a device drives with
  env = {**env, "OPENPILOT_PREFIX": f"corolla_sim_{name}"}
  old = {k: os.environ.get(k) for k in env}
  os.environ.update(env)
  try:
    from openpilot.common.params import Params
    params = Params()
    for key, value in toggles.items():
      params.put_bool(key, value, block=True)
    yield cp_patch
  finally:
    for k, v in old.items():
      if v is None:
        os.environ.pop(k, None)
      else:
        os.environ[k] = v
