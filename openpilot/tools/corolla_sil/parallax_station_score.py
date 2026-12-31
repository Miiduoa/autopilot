"""Score line availability, direction of error and first loss against concurrent labels."""
from dataclasses import dataclass
from itertools import groupby

import numpy as np

from openpilot.tools.corolla_sil import parallax_station as ps, parallax_station_truth as gt

BAND = .75  # diagnostic cut in metres, NOT a stopping margin


@dataclass(frozen=True)
class Sample:
  key: int
  t: int
  slow: bool
  truth: gt.Truth
  change: gt.Transition | None
  predicted: dict
  clear_history: bool


def position(sample, delay, method):
  c = sample.predicted[delay][method]
  return None if c is None else c.distance


def stats(rows, delay, method, physical=False):
  reference = [r.truth.box_gap if physical else r.truth.person.gap for r in rows]
  stations = [position(r, delay, method) for r in rows]
  errors = np.array([d-ref for d, ref in zip(stations, reference, strict=True) if d is not None])
  return {"frames": len(rows), "missing": len(rows)-len(errors), "present": len(errors),
          "early": int((errors < -BAND-ps.EPS).sum()), "within": int((abs(errors) <= BAND+ps.EPS).sum()),
          "late": int((errors > BAND+ps.EPS).sum()), "late3": int((errors > 3.+ps.EPS).sum()),
          "old": sum(r.predicted[delay][method] is not None and r.predicted[delay][method].source < r.t-delay for r in rows),
          "min": errors.min() if len(errors) else None, "median": np.median(errors) if len(errors) else None,
          "p95": np.percentile(errors, 95) if len(errors) else None, "max": errors.max() if len(errors) else None}


def summarize(data):
  active = [r for r in data if r.truth.person]
  groups = {"all": active, "stable": [r for r in active if r.t > max(ps.DELAYS)+ps.KEEP],
            "slow": [r for r in active if r.slow], "several": [r for r in active if r.truth.count > 1],
            "near": [r for r in active if r.truth.person.xyz[2] < 8.], "far": [r for r in active if r.truth.person.xyz[2] >= 8.],
            "change": [r for r in active if r.change], "box": [r for r in data if r.truth.box_gap is not None]}
  for delay in ps.DELAYS:
    for group, rows in groups.items():
      for method in ps.METHODS:
        yield {"delay": delay, "group": group, "method": method, **stats(rows, delay, method, group == "box")}


def controls(data):
  groups = {"all": data, "no_person": [r for r in data if not r.truth.person], "empty": [r for r in data if r.truth.empty],
            "history": [r for r in data if r.clear_history], "slow": [r for r in data if r.clear_history and r.slow]}
  for delay in ps.DELAYS:
    for name, rows in groups.items():
      yield {"delay": delay, "group": name, "frames": len(rows),
             **{k: sum(position(r, delay, k) is not None for r in rows) for k in ps.METHODS}}


def changes(data):
  for row in data:
    tr = row.change
    if tr is None:
      continue
    for d in ps.DELAYS:
      source = row.t-d
      yield {"seq": row.key, "t": row.t, "event": tr.event, "previous": tr.previous, "old_id": tr.pid,
             "id": row.truth.person.pid, "old_mapped": tr.gap, "target": row.truth.person.gap, "shift": tr.change,
             "delay": d, "capture": source if source > 0 else None,
             **{k: position(row, d, k) for k in ps.METHODS},
             **{k+"_t": row.predicted[d][k].source if row.predicted[d][k] else None for k in ("minimum", "fallback")}}


def losses(data):
  """Face disappears within a continuous nearest-ID episode. Never equate a change of identity with recovery."""
  def owner(r):
    return r.key, r.truth.person.pid if r.truth.person else None
  for (seq, pid), series in groupby(data, owner):
    if pid is None:
      continue
    run = list(series)
    for d in ps.DELAYS:
      candidates = [position(r, d, "face") for r in run]
      start = 0
      while start < len(run):
        if candidates[start] is not None:
          start += 1
          continue
        j = start
        while j+1 < len(run) and candidates[j+1] is None:
          j += 1
        restore = j+1 if j+1 < len(run) else None
        fill = stats(run[start:j+1], d, "fallback")
        yield {"seq": seq, "id": pid, "delay": d, "start": run[start].t, "end": run[j].t, "n": j-start+1,
               "before": candidates[start-1] if start else None, "after": candidates[restore] if restore else None,
               "target_at_return": run[restore].truth.person.gap if restore else None, "initial": run[start].truth.person.gap,
               "final": run[j].truth.person.gap, **{k: fill[k] for k in ("missing", "early", "within", "late")}}
        start = j+1


def ledger(data):
  """Common 0.5 s stream for independent auditing of candidate differences and counterexamples."""
  for r in data:
    if not r.truth.person and r.truth.box_gap is None:
      continue
    target = r.truth.person
    yield {"seq": r.key, "t": r.t, "id": target.pid if target else None, "count": r.truth.count,
           "gap": target.gap if target else None, "box_id": r.truth.box_pid, "box": r.truth.box_gap,
           **{k: position(r, 5, k) for k in ("raw", "face", "fallback", "minimum")},
           "age": r.t-r.predicted[5]["minimum"].source if r.predicted[5]["minimum"] else None}
