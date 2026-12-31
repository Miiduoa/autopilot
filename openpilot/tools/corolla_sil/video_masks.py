"""Transfer only a binary visibility schedule from a video evaluation into desktop SIL.

A matched frame enables a synthetic position measurement at its usual time.
No measured image coordinates, identities, or recorded driving inputs enter the loop.
"""
import argparse
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from openpilot.tools.corolla_sil.group_trials import summarize
from openpilot.tools.corolla_sil.group_yield import Trial, replay, trials
from openpilot.tools.corolla_sil.junction import PLANTS
from openpilot.tools.corolla_sil.video_detect import CLIPS
from openpilot.tools.corolla_sil.video_eval import MODES, History, evaluate
from openpilot.tools.corolla_sil.yielding import FRAME, Camera, Reading

KEY = "13"
FPS = CLIPS[KEY].fps
SECONDS = 8
SAMPLES = SECONDS * 1000 // FRAME
TRACKER = "projected"
CASES = {s.name: s for s in trials() if s.name in ("one", "second_wave")}


@dataclass(frozen=True)
class Masked(Camera):
  mask: tuple[bool, ...] = ()
  start_ms: int = 0

  def sample(self, ms: int, x: float) -> Reading | None:
    index = (ms - self.start_ms) // FRAME
    if index < 0 or index >= len(self.mask) or not self.mask[index]:
      return None
    return super().sample(ms, x)


def sample_mask(log: History) -> tuple[bool, ...]:
  if len(log.ids) < FPS * SECONDS:
    raise ValueError("No padding of short histories")
  # Most recent annotated frame available at each synthetic capture time.
  return tuple(log.ids[i * FRAME * FPS // 1000] > 0 for i in range(SAMPLES))


def scenario(name: str, mask: tuple[bool, ...]) -> Trial:
  if len(mask) != SAMPLES:
    raise ValueError("Wrong mask length")
  base = CASES[name]
  if name == "one":
    return Trial(name, base.truth, (Masked(base.truth[0], mask=mask), Camera(None)))
  return Trial(name, base.truth, (base.cameras[0], Masked(base.truth[1], mask=mask, start_ms=6000)))


def schedules(archive: Path, cache: Path, mode: str) -> dict[tuple[bool, ...], list[tuple[str, int]]]:
  masks: dict[tuple[bool, ...], list[tuple[str, int]]] = defaultdict(list)
  for run, histories in evaluate(archive, cache, KEY, mode):
    if run["policy"] == "bridge_high":  # same observations as greedy
      continue
    selected = sorted(pid for pid, log in histories.items() if len(log.ids) >= FPS * SECONDS)
    if len(selected) != 12:
      raise RuntimeError("Unexpected cohort size")
    for ordinal, pid in enumerate(selected, 1):
      masks[sample_mask(histories[pid])].append((run["policy"], ordinal))
  return masks


def run_case(mask: tuple[bool, ...], name: str, plant: str) -> dict:
  trial = scenario(name, mask)
  loop, result = replay(plant, trial.cameras, TRACKER)
  return summarize(trial, plant, TRACKER, loop.events, result)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("archive", type=Path)
  parser.add_argument("cache", type=Path)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--mode", choices=MODES, required=True)
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  masks = schedules(args.archive, args.cache, args.mode)
  tasks = list(product(masks, CASES, PLANTS))
  print(f"{len(masks)} distinct schedules, {len(tasks)} replays", flush=True)
  with ProcessPoolExecutor(args.jobs) as pool, args.csv.open("w", newline="") as f:
    writer = None
    for (mask, _, _), result in zip(tasks, pool.map(run_case, *zip(*tasks, strict=True)), strict=True):
      for policy, ordinal in masks[mask]:
        row = {"mode": args.mode, "policy": policy, "window": ordinal, "matched_samples": sum(mask), **result}
        if writer is None:
          writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
          writer.writeheader()
        writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
      f.flush()


if __name__ == "__main__":
  main()
