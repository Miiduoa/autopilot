"""Time-limited loss of synthetic corner data, with paired stationary controls in desktop SIL."""
from dataclasses import dataclass

from openpilot.tools.corolla_sil import crossing_inward as sensor
from openpilot.tools.corolla_sil import bound_report, crossing_passage as study, crossing_passage_close as close
from openpilot.tools.corolla_sil import crossing_passage_loss as loss, crossing_passage_margin as margin

CUT = loss.CUTS["lost"]
LENGTHS = (0, 5, 10, 15, 20, 25, 30, None)


class Interrupted:
  """Drop all corner channels together. Neither the camera nor any pre-fault observations are discarded."""
  def __init__(self, source, length, *, cut=CUT):
    if type(cut) is not int or cut < 0:
      raise ValueError("Expected a non-negative exposure index")
    self.cut = cut
    if length is not None and (type(length) is not int or length < 0):
      raise ValueError("Expected a non-negative frame count or permanent loss")
    self.source = source
    self.scene = source.scene
    self.until = cut+length if length is not None else self.scene.end+1

  def capture(self, i, travel):
    frame = self.source.capture(i, travel)
    return loss.remove(frame) if self.cut <= i < self.until else frame


@dataclass(frozen=True)
class Packet(sensor.Reading):
  valid: bool


class Status(Interrupted):
  """An explicit simulated freshness indicator. An empty but fresh observation remains valid."""
  def capture(self, i, travel):
    reading = super().capture(i, travel)
    return Packet(reading.original, reading.patches, not self.cut <= i < self.until)


@dataclass(frozen=True)
class Item(margin.Entry):
  degraded: bool


class Live(margin.Live):
  def __init__(self, source, delay):
    super().__init__(source, delay)
    self.remaining = 0

  def at(self, tick, distance):
    choices = super().at(tick, distance)
    i = tick//2-self.delay
    if tick % 2 == 0 and i >= 0:
      packet = self.frames[i]
      if not isinstance(packet, Packet):
        raise TypeError("Missing transport status")
      self.remaining = max(0, self.remaining-1) if packet.valid else 2
    step = self.inputs[-1]
    if not isinstance(step, margin.Entry):
      raise TypeError("Missing original input")
    self.inputs[-1] = Item(step.line, step.pace, step.close, self.remaining > 0)
    return choices


def cautious(item, distance, speed, accel):
  """A synthetic acceleration forecast only. Do not change stop requests."""
  request, stop = close.combined(item, distance, speed, accel)
  return (min(request, -1.) if item.degraded else request), stop


def references(pair, root):
  rows = {}
  for r in bound_report.read(root/"crossing_passage_retime.csv"):
    if (r["plant"], int(r["delay"])) == pair:
      key = int(r["cm"]), r["kind"], r["mode"]
      if key in rows:
        raise ValueError("Duplicate challenge")
      rows[key] = r
  if len(rows) != 12:
    raise ValueError("Missing challenge")
  return rows


def batch(pair, root, lengths=LENGTHS, *, guarded=False):
  refs = references(pair, root)
  cache, archive, records = {}, [], {}
  for length in lengths:
    for cm in study.CM:
      for kind in ("still", *study.WALK):
        start = 0 if kind == "still" else round(10*float(refs[cm, kind, "lost"]["start"]))
        source = study.scene(cm, start, kind, cache)
        if guarded:
          idx, live = margin.obtain(Status(source, length), pair, archive, forecast=cautious, observer=Live)
        else:
          idx, live = margin.obtain(Interrupted(source, length), pair, archive, forecast=close.combined)
        records[length, cm, kind] = start, idx, live.frames, live.sent
    print(*pair, length, len(archive), len(records), flush=True)
  return pair, archive, records
