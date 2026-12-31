"""How long can a fixed video approximate the moving virtual camera? Post-hoc longitudinal checks only."""
import numpy as np

from openpilot.tools.corolla_sil.focus_pair import MODES

LIMITS = (1, 2, 5, 10)


def prefix(delta, limit):
  """Stop at the last 10 Hz sample before the first excessive separation. Never reopen on re-entry."""
  if (delta.ndim != 1 or not len(delta) or not np.isfinite(delta).all() or abs(delta[0]) > 1e-8
      or not np.isfinite(limit) or limit <= 0.):
    raise ValueError("Invalid displacement or limit")
  over = np.flatnonzero(np.abs(delta) > limit)
  return int(over[0]-1 if len(over) else len(delta)-1)


def displacement(scene, result):
  n = len(scene.poses)
  if (not np.array_equal(result.t, np.arange(10*(n-1)+1)*.01) or result.cols["x"].shape != result.t.shape
      or not np.isfinite(result.cols["x"]).all()):
    raise ValueError("Unexpected 100 Hz path")
  return result.cols["x"][::10]-scene.poses[:, 2, 3]


def status(contact_s, until, end):
  if not 0. <= until <= end or (contact_s is not None and not 0. <= contact_s <= end+1e-10):
    raise ValueError("Event outside episode")
  if contact_s is not None and contact_s <= until+1e-10:
    return "hit"
  return "clear" if until == end else "truncated"


def evaluate(case, traces):
  primary = traces[case.plans["prior"]][2]
  base, before, _ = primary
  delta = displacement(case.scene, before)
  rows = []
  for mode in MODES[1:]:
    _, first, (current, after, _) = traces[case.plans[mode]]
    distance = displacement(case.scene, after)
    end = (len(delta)-1)/10.
    row = {"run": case.name, "mode": mode, "end_s": end, "first_s": first}
    for limit in LIMITS:
      i = prefix(delta, limit)
      j = prefix(distance, limit)
      until = min(i, j)/10.
      if first is not None and first > until and i != j and first >= until+.1+1e-10:
        raise ValueError("Drift changed before the policy")
      p = f"m{limit}_"
      row.update({p+"base_s": i/10., p+"new_s": j/10., p+"paired_s": until})
      for name, metrics in (("base", base), ("new", current)):
        for pose in ("", "gps_"):
          row[p+pose+name] = status(metrics[pose+"contact_s"], until, end)
      row[p+"change_before_cut"] = first is not None and first <= min(until, base["end_s"], current["end_s"])+1e-10
    rows.append(row)
  return rows
