"""35 s closed-loop follow-up. Move the pedestrian onset across the slowed vehicle's entire passage."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import crossing_body as body, crossing_corridor as corridor, crossing_inward as inward
from openpilot.tools.corolla_sil import crossing_pace as study, crossing_pace_score as score, crossing_pace_window as window
from openpilot.tools.corolla_sil import crossing_side_score, crossing_station as station, moving_trace

START = {240: 150, 540: 180, 900: 210}
END = 350


def designs():
  for cm, first in START.items():
    yield cm, 0, 0.
    for start in range(first, first+61, 10):
      for speed in window.SPEEDS:
        yield cm, start, speed


class Extended:
  """Continue the original surface geometry at 10 Hz even after the original 20-second frame limit."""
  def __init__(self, offset, start, speed, cache):
    if not ((offset in window.OFFSETS and start == speed == 0) or
            (offset in START and start in range(115, 319) and speed in window.SPEEDS)):
      raise ValueError("Unsupported extended study")
    self.cache = cache
    earlier = study.sensor(f"z{offset}_0", {}, {})
    self.camera = earlier.raw.camera
    world = earlier.raw.world
    index = np.arange(END+1)
    origins = np.minimum(index, len(world.frames)-1)
    x = np.clip((index-start)*(speed/10.), 0., 4.8)-4.8
    labels = []
    for actor in (1, 2):
      original = world.scene.gt[world.scene.gt[:, 1] == actor]
      track = original[origins].copy()
      track[:, 0] = index
      if actor == 2:
        track[:, 6] = x
      labels.append(track)
    gt = np.vstack(labels)
    self.scene = replace(earlier.scene, end=END, poses=np.repeat(np.eye(4)[None], END+1, axis=0), gt=gt, gps_gt=gt.copy())
    self.geometry = []
    for i, mid in zip(origins, x, strict=True):
      a, b = world.frames[i]
      self.geometry.append((a, replace(b, left=mid-.30, right=mid+.30)))

  def capture(self, i, travel):
    surface = self.geometry[i]
    key = travel, surface
    if key not in self.cache:
      frame = body.observe(self.camera, surface, surface, travel)
      frame = replace(frame, long=corridor.corridor(surface, travel))
      optical, n = station.stereo(self.camera, surface, travel, 0.)
      if n != frame.camera.count:
        raise ValueError("Image mask changed")
      base = station.Sample(frame, optical, station.planar(surface, travel, 0.))
      self.cache[key] = inward.Reading(base, inward.scan(surface, travel, 0.))
    return self.cache[key]


def trial(archive, source, mode):
  matched = study.lookup(source, mode, 2, archive)
  if matched is not None:
    idx, live = matched
  else:
    live, data = study.run(source, "nominal", mode, 2)
    idx = len(archive)
    archive.append(data)
  np.testing.assert_array_equal(archive[idx][0].cols["x"][::5], live.x)
  return idx, live


def table():
  rows, archive, cache, waiting = [], [], {}, {}
  for cm, start, speed in designs():
    source = Extended(cm, start, speed, cache)
    edge = 18.+cm/100.
    ordinary = None
    for mode in study.MODES:
      idx, live = trial(archive, source, mode)
      trace = archive[idx]
      result, inputs = trace
      if ordinary is None:
        ordinary = trace
      stats = score.measure("late", mode, 2, trace, live.frames, live.sent, ordinary, source.scene.gt)
      end = stats["contact_s"] if stats["contact_s"] is not None else 35.
      front = crossing_side_score.cross(result.t, result.cols["x"], edge, end)
      info = {}
      if not start:
        waiting[cm, mode] = idx, live
        if stats["result"] != "P":
          raise ValueError("Unfinished control")
      else:
        reference, control = waiting[cm, mode]
        base, choices = archive[reference]
        info = window.probe(base, "nominal", 2, cm, speed, start)
        if (live.frames[:start+1] != control.frames[:start+1] or live.sent[:start+3] != control.sent[:start+3] or
            inputs[:2*(start+3)] != choices[:2*(start+3)]):
          raise ValueError("Different histories before receipt")
        window.verify(info, base, result, source.scene.gt)
      item = {"cm": cm, "start": start/10. if start else None, "mps": speed if speed else None, "mode": mode, "run": idx+1,
              **{f: info.get(f) for f in ("receipt_s", "entry_s", "stop2_m", "rear2_m", "limited")}, "front_s": front,
              **{f: stats[f] for f in ("motion_s", "use_s", "tail_s", "result", "contact_s", "impact_kph", "gap_m", "end_m")}}
      rows.append(item)
      print(cm, start, speed, mode, item["result"], idx+1, flush=True)
  return rows


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(exist_ok=True, parents=True)
  moving_trace.write(args.out/"crossing_pace_late.csv", table())


if __name__ == "__main__":
  main()
