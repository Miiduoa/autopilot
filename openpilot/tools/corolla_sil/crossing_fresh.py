"""Registered corner packets for a desktop-only synthetic pedestrian crossing."""
from collections import deque
from dataclasses import dataclass
import math

from openpilot.tools.corolla_sil import crossing_restore as sim, crossing_restore_repeat as repeat

RULES = ("clock", "pose", "copy")
FAULTS = ("clean", "repeat", "retag", "rebind")
CUT = sim.CUT
LIMIT = 12  # cm, synthetic tolerance
WINDOW = 5  # exposure slots
CASES = tuple((name, rule) for name in FAULTS for rule in RULES)


@dataclass(frozen=True)
class Header:
  counter: int
  time_ms: int
  registered_cm: int


@dataclass(frozen=True)
class Frame(sim.Packet):
  header: Header
  wheel_cm: int
  cause: str
  received: sim.sensor.Reading


def values(reading):
  a, f = reading.original, reading.original.original
  return f.buffer, f.short, f.long, a.corners, reading.patches


class Check:
  """Compare only the current delivery and past accepted registrations. No object labels or known fault intervals."""
  def __init__(self, rule):
    if rule not in RULES:
      raise ValueError("Unknown freshness comparison")
    self.rule = rule
    self.history = deque(maxlen=WINDOW)
    self.previous = self.origin = None

  def evaluate(self, slot, header, wheel_cm, content):
    if header.counter != slot % 16 or abs(header.time_ms-100*slot) > 25:
      return "time"
    difference = header.registered_cm-wheel_cm
    if self.rule != "clock" and self.history and abs(difference-self.history[0]) > LIMIT:
      return "pose"
    if self.rule == "copy":
      if content != self.previous:
        self.previous, self.origin = content, wheel_cm
      if self.origin is None:
        raise ValueError("No payload")
      if abs(wheel_cm-self.origin) > LIMIT:
        return "copy"
    self.history.append(difference)
    return ""


def measure(i, travel):
  """Two hypothetical distance channels with different quantization errors."""
  header = Header(i % 16, 100*i+round(8*math.sin(.43*i)), round(100*travel+1.2*math.sin(.37*i)))
  wheel = round(100*travel+.7*math.sin(.61*i))
  return header, wheel


class Source:
  """Fault injection runs at acquisition. The model consumes the filtered packet only after transmission."""
  def __init__(self, source, fault, rule, *, cut=CUT, length=None):
    if fault not in FAULTS or type(cut) is not int or cut < 1 or (length is not None and (type(length) is not int or length < 1)):
      raise ValueError("Invalid fixture")
    self.source, self.scene = source, source.scene
    self.fault, self.rule = fault, rule
    self.cut, self.until = cut, cut+length if length is not None else self.scene.end+1
    self.index = 0
    self.check = self.detector()
    self.held = None

  def detector(self):
    return Check(self.rule)

  def signals(self, i, travel):
    return measure(i, travel)

  def capture(self, i, travel):
    if i == 0:
      self.index, self.held, self.check = 0, None, self.detector()
    if i != self.index:
      raise ValueError("Skipped acquisition slot")
    self.index += 1
    received = self.source.capture(i, travel)
    header, wheel = self.signals(i, travel)
    if i == self.cut-1:
      self.held = received, header
    if self.fault != "clean" and self.cut <= i < self.until:
      if self.held is None:
        raise ValueError("Missing pre-outage sample")
      previous, old = self.held
      received = repeat.overlay(received, previous)
      if self.fault == "repeat":
        header = old
      elif self.fault == "retag":
        header = Header(header.counter, header.time_ms, old.registered_cm)
    cause = self.check.evaluate(i, header, wheel, values(received))
    data = sim.loss.remove(received) if cause else received
    return Frame(data.original, data.patches, not cause, header, wheel, cause, received)


def batch(pair, root, *, reuse=(), cases=CASES, length=None):
  refs = sim.references(pair, root)
  cache, records, archive = {}, {}, list(reuse)
  indexes, used = {}, []
  for name, rule in cases:
    for cm in sim.study.CM:
      for kind in ("still", *sim.study.WALK):
        start = 0 if kind == "still" else round(10*float(refs[cm, kind, "lost"]["start"]))
        source = Source(sim.study.scene(cm, start, kind, cache), name, rule, length=length)
        idx, live = sim.margin.obtain(source, pair, archive, forecast=sim.cautious, observer=sim.Live)
        if idx not in indexes:
          indexes[idx] = len(used)
          used.append(archive[idx])
        records[name, rule, cm, kind] = start, indexes[idx], live.frames, live.sent
    print(*pair, name, rule, len(used), len(archive)-len(reuse), flush=True)
  return pair, used, records
