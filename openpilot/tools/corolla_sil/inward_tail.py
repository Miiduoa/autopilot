"""Selected paired front trajectories for the offline inward-motion rear-risk study."""
from collections import Counter
from dataclasses import dataclass

import numpy as np

from openpilot.tools.corolla_sil import bound_report, crossing_inward_score as previous, crossing_inward_sil as sim, moving_trace
from openpilot.tools.corolla_sil import crossing_tail_driver as driver

ARMS = ("spread", "guard")
FALSE = ("twitch", "jump")
PAIRS = tuple(sim.old.sil.prev.grid())


@dataclass(frozen=True)
class Case:
  plant: str
  delay: int
  scene: str

  @property
  def pair(self):
    return self.plant, self.delay


def references(root):
  prior, groups = {}, {}
  for r in bound_report.read(root/"crossing_inward.csv"):
    if r["mode"] not in ARMS:
      continue
    c = Case(r["plant"], int(r["delay"]), r["scene"])
    if (c, r["mode"]) in prior:
      raise ValueError("Duplicate front reference")
    prior[c, r["mode"]] = r
  if set(prior) != {(Case(*pair, name), arm) for pair in PAIRS for name in sim.CASES for arm in ARMS}:
    raise ValueError("Incomplete front reference")
  for pair in PAIRS:
    for name in sim.CASES:
      c = Case(*pair, name)
      a, b = [prior[c, arm] for arm in ARMS]
      if name in FALSE or (name in sim.old.GRID and not name.endswith("_0") and (a["contact_s"] or b["contact_s"])):
        groups[c] = a["result"]+b["result"]
  if Counter(groups.values()) != {"FS": 14, "LS": 9, "LL": 2, "PL": 2, "PS": 8}:
    raise ValueError("Changed pedestrian outcomes")
  return groups, prior


def rebuild(groups):
  """One worker. Reuse a trajectory only after all 501 selections agree."""
  for pair in PAIRS:
    plant, delay = pair
    archive, cache, extra, records = [], {}, {}, {}
    for c in groups:
      if c.pair != pair:
        continue
      sensor = sim.Sensor(c.scene, cache, extra)
      for arm in ARMS:
        match = sim.lookup(sensor, arm, delay, archive)
        if match is None:
          live, trace = sim.simulate(sensor, plant, arm, delay)
          i = len(archive)
          archive.append(trace)
        else:
          i, live = match
        np.testing.assert_array_equal(live.x, archive[i][0].cols["x"][::5])
        records[c.scene, arm] = i, live.frames, live.sent
    yield plant, delay, archive, records


def trials(groups, prior, batches):
  """Reconstruct evidence even when two scripts use the same speed trace."""
  for pair, batch in zip(PAIRS, batches, strict=True):
    plant, delay, archive, records = batch
    if pair != (plant, delay):
      raise ValueError("Mismatched vehicle group")
    cache, extra = {}, {}
    for c in groups:
      if c.pair != pair:
        continue
      sensor = sim.Sensor(c.scene, cache, extra)
      gt = sensor.scene.gt
      edge = float(gt[gt[:, 1] == 2][0, 8]-sim.replay.BUMPER-.30)
      ids = tuple(records[c.scene, arm][0] for arm in ARMS)
      original = archive[ids[0]]
      checks, speeds = [], []
      for arm, i in zip(ARMS, ids, strict=True):
        _, frames, sent = records[c.scene, arm]
        trace = archive[i]
        result = trace[0]
        np.testing.assert_array_equal(result.t, np.arange(2501)*.01)
        x, v = result.cols["x"], result.cols["v_true"]
        np.testing.assert_allclose(driver.distance(v), x, atol=1e-10, rtol=0.)
        if v[0] != 20./3.6 or frames != [sensor.capture(j, pos) for j, pos in enumerate(x[::10])]:
          raise ValueError("Unmatched camera pose or initial speed")
        metrics = previous.measured(arm, delay, gt, edge, trace, frames, sent, original)
        moving_trace.verify(metrics, prior[c, arm])
        checks.append(metrics)
        speeds.append(v)
      a, b = checks
      change = b["new_s"]
      ends = tuple(r["contact_s"] if r["contact_s"] is not None else 25. for r in checks)
      if not change or not change < min(ends):
        raise ValueError("Missing observable divergence")
      if c.scene in FALSE and (not b["stop2_s"] or a["stop2_s"] is not None or not a["tail_s"]):
        raise ValueError("Unexpected fault outcome")
      yield c, ids, speeds, change, ends
