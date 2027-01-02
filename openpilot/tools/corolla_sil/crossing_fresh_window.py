"""Desktop comparison of temporary caution at disappearance vs waiting for more observations."""
from dataclasses import replace

from openpilot.tools.corolla_sil import crossing_fresh_pause as pause, crossing_fresh_wheel as wheel, crossing_restore as sim

KINDS = (*pause.KINDS, "three")
MODES = ("hidden", "return", "early", "confirm")


def scene(cm, start, kind, cache):
  data = pause.scene(cm, start, "false" if kind == "three" else kind, True, cache)
  if kind == "three":
    # The false inward jump now lasts for three exposures, not two.
    i = start+5
    a, b = data.geometry[i]
    data.geometry[i] = a, replace(b, left=b.left+.3, right=b.right+.3)
  return data


class Window(sim.Live):
  """Decisions use only past received surfaces, never a scripted actor or dropout identity."""
  def __init__(self, source, delay, early):
    super().__init__(source, delay)
    self.early = early
    self.until = -1
    self.last = {}
    self.confirmation = {}

  def update(self, i, frame):
    if not frame.valid:
      self.last.clear()
      self.confirmation.clear()
      return
    surfaces = {p.key: p.radius for p in frame.patches}
    for key, (last, _) in self.last.items():
      if self.early and last == i-1 and key not in surfaces and 100*key[1] > frame.header.registered_cm:
        self.until = max(self.until, i+2)
    next_pending = {}
    for key, radius in surfaces.items():
      if 100*key[1] <= frame.header.registered_cm:
        continue
      if key in self.last:
        j, old = self.last[key]
        if 2 <= i-j <= 3 and .1-1e-9 <= old-radius <= .5*(i-j):
          if self.early:
            self.until = max(self.until, i+10)
          else:
            next_pending[key] = i, old
      if key in self.confirmation:
        first, origin = self.confirmation[key]
        if origin-radius >= .1-1e-9:
          if i == first+2:
            self.until = max(self.until, i+10)
          else:
            next_pending[key] = first, origin
    self.confirmation = next_pending
    self.last.update({key: (i, radius) for key, radius in surfaces.items()})

  def at(self, tick, distance):
    choices = super().at(tick, distance)
    i = tick//2-self.delay
    if tick % 2 == 0 and i >= 0:
      self.update(i, self.frames[i])
    if 0 <= i < self.until:
      self.inputs[-1] = replace(self.inputs[-1], degraded=True)
    return choices


class Early(Window):
  def __init__(self, source, delay):
    super().__init__(source, delay, True)


class Confirm(Window):
  def __init__(self, source, delay):
    super().__init__(source, delay, False)


def batch(pair, *, reuse=None):
  cache = {}
  archive, records = [], {}
  if reuse is not None:
    prior_pair, prior_archive, old = reuse
    if prior_pair != pair:
      raise ValueError("Different simulation")
    archive.extend(prior_archive)
    records.update({k: row for k, row in old.items() if k[1] in MODES})
  times = sim.study.NEAR[sim.study.PAIRS.index(pair)]
  for cm, start in zip(sim.study.CM, times, strict=True):
    for mode, observer in zip(MODES, (sim.Live, pause.Return, Early, Confirm), strict=True):
      for kind in KINDS:
        if (cm, mode, kind) in records:
          continue
        source = wheel.Source(scene(cm, start, kind, cache), pause.TRIAL)
        idx, live = wheel.obtain(source, pair, archive, observer=observer)
        records[cm, mode, kind] = start, idx, live.frames, live.sent
      print(*pair, cm, mode, len(archive), flush=True)
  return pair, archive, records
