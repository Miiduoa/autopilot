"""Reproduce raw anonymous detections in the separate CPU evaluation environment.

MOTChallenge raw WebM previews only. Do not publish imagery or detection caches.
This step has no access to the ground-truth tracks or vehicle control stack.
"""
import argparse
import io
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from importlib import import_module
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil.pedestrian_eval import MODEL_SHA, detect, verified


@dataclass(frozen=True)
class Clip:
  fps: int
  count: int
  width: int
  height: int
  digest: str


CLIPS = {
  "02": Clip(30, 600, 960, 540, "8d1872d9d9bf0b2ea55b775f2d9faa0385d6907647dca3cb6c7cead7e3a00920"),
  "04": Clip(30, 1050, 960, 540, "86ffb62df113b497e460ebe4684e5be9e0c2101f2734445b9c8430de0a0da4c6"),
  "05": Clip(14, 837, 640, 480, "7c3d7299dc833352a2097ba3e7f768dddacba6b6ff4b36f1911ec001cfbb87c8"),
  "09": Clip(30, 525, 960, 540, "ae08c76280f098032b3ad800c50ac3159664959a55e82b474d1266bf7eabc57d"),
  "10": Clip(30, 654, 960, 540, "3290143c18fb9c20db1bbbbdf67b1c6514a32751493ef94da20bf673de237fb1"),
  "11": Clip(30, 900, 960, 540, "ddfb478e950d57328bbc4d349b185a955efd9ab97be938f5387a4c3ea6986238"),
  "13": Clip(25, 750, 960, 540, "19075cdf256ef23ce5432e16ab4b6a8c5a75b5d8f0c5548955f6eacf672a06c5"),
}


def extract(key: str, *, directory: Path, weights: Path, out: Path, mode: str) -> str:
  av = import_module("av")
  torch = import_module("torch")
  vision = import_module("torchvision")
  torch.set_num_threads(1)
  model = vision.models.detection.ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
  model.load_state_dict(torch.load(io.BytesIO(verified(weights, MODEL_SHA)), map_location="cpu", weights_only=True))
  model.eval()
  clip = CLIPS[key]
  video = verified(directory / f"MOT17-{key}-raw.webm", clip.digest)
  chunks = []
  with av.open(io.BytesIO(video)) as reader, torch.inference_mode():
    stream = reader.streams.video[0]
    stream.thread_count = 1
    if stream.average_rate != clip.fps:
      raise ValueError("Unexpected frame rate")
    for i, frame in enumerate(reader.decode(video=0)):
      if (frame.width, frame.height) != (clip.width, clip.height) or frame.time is None or abs(frame.time - i / clip.fps) > .00051:
        raise ValueError(f"Unexpected frame size or timestamp: {key}, {i + 1}")
      image = vision.transforms.functional.to_tensor(frame.to_ndarray(format="rgb24"))
      boxes, scores = detect(model, image, False, torch, vision, small_only=mode == "small")
      mask = scores >= .25
      chunks.append(np.column_stack((np.full(mask.sum(), i + 1), boxes[mask], scores[mask])))
  if len(chunks) != clip.count:
    raise RuntimeError(f"Incomplete sequence: {key}")
  detections = np.concatenate(chunks)
  np.savez(out / f"{key}-{mode}.npz", data=detections, frames=clip.count, clip=clip.digest, model=MODEL_SHA, mode=mode)
  return f"{key} {mode} {clip.count} frames, {len(detections)} boxes"


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("weights", type=Path)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--mode", choices=("full", "small"), default="full")
  parser.add_argument("--clips", nargs="+", choices=CLIPS, default=list(CLIPS))
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  args.out.mkdir(exist_ok=True, parents=True)
  run = partial(extract, directory=args.directory, weights=args.weights, out=args.out, mode=args.mode)
  with ProcessPoolExecutor(args.jobs) as pool:
    for report in pool.map(run, args.clips):
      print(report, flush=True)


if __name__ == "__main__":
  main()
