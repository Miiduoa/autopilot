"""Off-car diagnostic for simultaneous PCS and ACC requests. No physical brake model for PCS.

The simulated camera announces braking while the lead model sees nothing and cruise is
already engaged. There is no input from selfdrived, no actual PCS deceleration, no module
emulation and no simulated decision between PCS and ACC at the vehicle ECU.
"""
import sys

import numpy as np

from openpilot.common.hardware import PC
from openpilot.common.prefix import OpenpilotPrefix
from openpilot.tools.corolla_sil.sim import Result, Scenario, run


def probe(acc_type: int, active: bool) -> Result:
  if not PC:
    raise RuntimeError("Desktop simulation only")
  case = Scenario("PCS while approaching set speed", 5., v0=36. / 3.6, set_speed_kph=60.,
                  stock_aeb_window=(3., 4.) if active else None)
  with OpenpilotPrefix():
    r = run(case, acc_type=acc_type)
  if r.blocked_tx or r.can_invalid or r.safety_invalid or r.disengagements or not np.all(r.cols["enabled"][r.t >= 3.]):
    raise RuntimeError(f"Invalid simulation: {r.summary()}")
  return r


def overlap(r: Result) -> np.ndarray:
  """Indices of newly transmitted positive requests during a parsed stock AEB signal."""
  c = r.cols
  return np.flatnonzero((c["stock_aeb"] > 0) & (c["acc_sent"] > 0) & (c["pcm_cmd"] > 0.))


def main() -> int:
  conflict = False
  for acc_type in (1, 2):
    r = probe(acc_type, True)
    c = r.cols
    sent = int(np.count_nonzero(c["stock_aeb"] * c["acc_sent"]))
    if not sent:
      raise RuntimeError("Missing simultaneous PCS and ACC samples")
    hits = overlap(r)
    print(f"ACC_TYPE={acc_type} positive requests during PCS: {len(hits)}/{sent}")
    if len(hits):
      conflict = True
      print(f"  first t={r.t[hits[0]]:.2f}s; peak ACCEL_CMD={c['pcm_cmd'][hits].max():.3f} m/s²")
  if conflict:
    print("REVIEW REQUIRED: simulated requests overlap. Actual vehicle arbitration unknown.")
  return int(conflict)


if __name__ == "__main__":
  sys.exit(main())
