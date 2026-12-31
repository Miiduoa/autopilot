"""Desktop-only upper bound on early notice of a crossing. Never supplies live vehicle inputs."""
from dataclasses import dataclass
from itertools import groupby

from openpilot.tools.corolla_sil import bound_report, crossing_station_sil as sim, moving_replay as replay, recovery_single

ARMS = ("fixed", "delivered", "instant")


@dataclass(frozen=True)
class Case:
  vehicle: str
  delay: int
  scene: str

  def __post_init__(self):
    if ((self.vehicle, self.delay) not in sim.sil.prev.grid() or type(self.delay) is not int
        or self.scene not in sim.GRID or self.scene.endswith("_0")):
      raise ValueError("Expected a moving second subject")

  @property
  def start(self):
    return int(self.scene.split("_")[1])

  @property
  def edge(self):
    return sim.rays.LINE+int(self.scene[1:].split("_")[0])/100.

  @property
  def still(self):
    return self.scene.split("_")[0]+"_0"

  def receive(self, arm):
    if arm not in ARMS[1:]:
      raise ValueError("Expected a motion notice condition")
    return self.start+1+(self.delay if arm == "delivered" else 0)


def references(reports):
  saved, cases = {}, []
  for row in bound_report.read(reports/"crossing_station.csv"):
    key = row["plant"], int(row["delay"]), row["scene"], row["mode"]
    if key in saved:
      raise ValueError("Duplicate reference")
    saved[key] = row
    if row["mode"] == "fixed" and row["scene"] in sim.GRID and not row["scene"].endswith("_0") and row["result"] in ("L", "P"):
      cases.append(Case(*key[:3]))
  if len(cases) != 13 or len({(c.vehicle, c.delay) for c in cases}) != 3:
    raise ValueError("Changed challenge set")
  return sorted(cases, key=lambda c: (c.vehicle, c.delay, c.scene)), saved


class Perfect(sim.Live):
  """Extra oracle: perfect identity and exact near face of the second box, even off-camera.

  The original delayed gate keeps its normal timing. Only after observing displacement
  between two available snapshots may the oracle provide the second position.
  """
  def __init__(self, sensor, delay, arm):
    super().__init__(sensor, "fixed", delay)
    if arm not in ARMS[1:]:
      raise ValueError("No supplemental source")
    self.latency = delay if arm == "delivered" else 0
    self.keep = ()
    self.inputs = []

  def at(self, tick, distance):
    ordinary = super().at(tick, distance)
    if not tick % 2 and not self.keep:
      j = tick//2-self.latency
      if j > 0:
        frames = self.sensor.raw.world.frames
        a, b = (frames[min(i, len(frames)-1)][1] for i in (j-1, j))
        if b.left > a.left:
          self.keep = (b.front-replay.BUMPER,)
    values = (*ordinary, *self.keep)
    self.inputs.append(values)
    return values


def simulate(sensor, case, arm):
  live = Perfect(sensor, case.delay, arm)

  def factory(plan, speed, car):
    loop = replay.Replay(plan, speed, car)
    loop.selection = live
    return loop

  _, trial, log = replay.execute(sensor.scene, live.plan, case.vehicle, loop_factory=factory)
  if [action.candidates for action in log] != live.inputs:
    raise ValueError("Unmatched supplemental inputs")
  return live, (trial, [action.line for action in log])


def audit(case, arm, live, trace, fixed, ordinary):
  result, decisions = trace
  replay.validate(result)
  first = case.receive(arm)
  original = [next((x for x in live.sent[i//2] if x > d), None) for i, d in enumerate(live.path)]
  sim.audit(live, result, original, "fixed", case.delay)
  for i, (x, line) in enumerate(zip(live.path, decisions, strict=True)):
    expected = live.sent[i//2]+((case.edge,) if i//2 >= first else ())
    if live.inputs[i] != expected or line != next((v for v in expected if v > x), None):
      raise ValueError("Incorrect timing, location or priority")
  recovery_single.check_prefix(result, fixed, first/10.)
  if ordinary[:2*first] != decisions[:2*first]:
    raise ValueError("Motion notice affected previous selections")


def trials(cases):
  """One baseline per plant and latency, conditional on matching every original selection."""
  for (plant, delay), group in groupby(cases, lambda c: (c.vehicle, c.delay)):
    cache, base = {}, None
    for case in group:
      sensor = sim.Sensor(case.scene, cache)
      if base is None:
        prior, base = sim.simulate(sensor, plant, "fixed", delay)
      else:
        match = sim.lookup(sensor, "fixed", delay, [base])
        if match is None:
          raise ValueError("Different original selections")
        _, prior = match
      sim.audit(prior, *base, "fixed", delay)
      control = sim.lookup(sim.Sensor(case.still, cache), "fixed", delay, [base])
      if control is None:
        raise ValueError("Missing equivalent stationary control")
      _, other = control
      sim.audit(other, *base, "fixed", delay)
      if prior.samples[:case.start+1] != other.samples[:case.start+1]:
        raise ValueError("Unmatched before motion")
      print(case, "fixed", flush=True)
      yield case, "fixed", base, prior.samples, other.samples
      for arm in ARMS[1:]:
        live, trace = simulate(sensor, case, arm)
        audit(case, arm, live, trace, *base)
        print(case, arm, flush=True)
        yield case, arm, trace, live.samples, None
