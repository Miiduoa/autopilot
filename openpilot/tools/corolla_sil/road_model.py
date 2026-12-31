"""Desktop probe of the pinned repo ONNX on a single rectified KITTI Road camera.

No labels enter the worker. Each image starts a new sequence. The second
view reprojects the same sensor. A repeated photograph cannot supply motion.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from pathlib import Path

import numpy as np

from openpilot.selfdrive.modeld.parse_model_outputs import Parser
from openpilot.tools.corolla_sil.pedestrian_eval import verified

MODEL_SHA = "586696c9557db8523c1bf47d21e6dcb6bfd7a6076eab39e550dbaa21cf80840c"
# From common/transformations/model.py and the output slices of this SHA only.
VIEWS = ((910., 47.6), (455., 151.8))
SLICES = {"lane_lines": slice(0, 528), "lane_lines_prob": slice(528, 536), "road_edges": slice(536, 800)}
MODES = ("aligned", "repeat6", "identity", "left", "right", "up", "down", "no_wide", "no_narrow", "black", "full_range")
DEGREES = {"left": (-1.5, 0.), "right": (1.5, 0.), "up": (0., -1.), "down": (0., 1.)}
STATE = {"state_img_q": ((2, 5, 6, 128, 256), np.uint8), "state_desire_q": ((132, 1, 8), np.float32),
         "state_feat_q": ((128, 1, 512), np.float32)}


def warp(p2: np.ndarray, cam_to_road: np.ndarray, mode: str, view: int) -> np.ndarray:
  """Inverse warp of *rays*. The lens center does not move between the two resampled views."""
  if mode not in MODES or view not in (0, 1):
    raise ValueError("Unknown view or mode")
  f, cy = VIEWS[view]
  target = np.array([[f, 0., 256.], [0., f, cy], [0., 0., 1.]])
  camera = np.eye(3) if mode == "identity" else np.linalg.inv(cam_to_road[:3, :3])
  yaw, pitch = np.deg2rad(DEGREES.get(mode, (0., 0.)))
  y, p = np.cos(yaw), np.cos(pitch)
  u, v = np.sin(yaw), np.sin(pitch)
  bias = np.array([[y, 0., u], [0., 1., 0.], [-u, 0., y]]) @ np.array([[1., 0., 0.], [0., p, v], [0., -v, p]])
  return (p2[:, :3] @ camera @ bias @ np.linalg.inv(target)).astype(np.float32)


def planes(rgb: np.ndarray, *, full_range=False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """I420 by default. Also probe full-range YCbCr. Replicate odd edges before chroma subsampling."""
  cv2 = import_module("cv2")
  h, w, _ = rgb.shape
  if rgb.dtype != np.uint8 or rgb.shape != (h, w, 3) or min(h, w) < 2:
    raise ValueError("Expected RGB bytes")
  padded = np.pad(rgb, ((0, h % 2), (0, w % 2), (0, 0)), mode="edge")
  ph, pw = padded.shape[:2]
  if full_range:
    ycrcb = cv2.cvtColor(padded, cv2.COLOR_RGB2YCrCb)
    uv_full = ycrcb[::2, ::2]
    return ycrcb[:h, :w, 0], uv_full[:, :, 2], uv_full[:, :, 1]
  i420 = cv2.cvtColor(padded, cv2.COLOR_RGB2YUV_I420)
  uv = i420[ph:].reshape(2, ph // 2, pw // 2)
  return i420[:h, :w], uv[0], uv[1]


def indices(matrix: np.ndarray, size: tuple[int, int], scale: int) -> tuple[np.ndarray, np.ndarray, int]:
  """As in tinygrad's inverse NV12 warp: nearest sampling and replicate borders."""
  h, w = size
  if matrix.shape != (3, 3) or scale not in (1, 2) or not np.isfinite(matrix).all() or min(size) < 1:
    raise ValueError("Invalid inverse map")
  m = matrix * np.array([[1., 1., 1. / scale], [1., 1., 1. / scale], [scale, scale, 1.]], dtype=np.float32)
  x = np.arange(512 // scale, dtype=np.float32)[None]
  y = np.arange(256 // scale, dtype=np.float32)[:, None]
  den = m[2, 0] * x + m[2, 1] * y + m[2, 2]
  if (den <= 0.).any():
    raise ValueError("Projection crosses camera plane")
  col = np.rint((m[0, 0] * x + m[0, 1] * y + m[0, 2]) / den)
  row = np.rint((m[1, 0] * x + m[1, 1] * y + m[1, 2]) / den)
  outside = int(np.count_nonzero((row < 0.) | (row >= h) | (col < 0.) | (col >= w)))
  return row.clip(0, h - 1).astype(int), col.clip(0, w - 1).astype(int), outside


def pack(source: tuple[np.ndarray, np.ndarray, np.ndarray], matrix: np.ndarray) -> tuple[np.ndarray, int]:
  y, u, v = source
  rows, cols, outside = indices(matrix, y.shape, 1)
  luma = y[rows, cols]
  r, c, _ = indices(matrix, u.shape, 2)
  return np.stack((luma[::2, ::2], luma[1::2, ::2], luma[::2, 1::2], luma[1::2, 1::2], u[r, c], v[r, c])), outside


def decode(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Reuse modeld's actual parser. Lateral positive to the right. Keep all four lane lines."""
  if raw.shape != (1, 2580) or raw.dtype != np.float32 or not np.isfinite(raw).all():
    raise ValueError("Unexpected network output")
  parsed = Parser(ignore_missing=True).parse_vision_outputs({key: raw[:, sl] for key, sl in SLICES.items()})
  lines = np.concatenate([parsed[k][0, :, :, 0] for k in ("lane_lines", "road_edges")])
  stds = np.concatenate([parsed[k][0, :, :, 0] for k in ("lane_lines_stds", "road_edges_stds")])
  return lines, stds, parsed["lane_lines_prob"][0, 1::2]


def advance(session, images: np.ndarray, state: dict | None):
  """One validated model tick. A None state resets all inputs, with no internal history."""
  if images.shape != (2, 6, 128, 256) or images.dtype != np.uint8:
    raise ValueError("Expected two synchronous six-plane views")
  if state is None:
    state = {k: np.zeros(shape, dtype) for k, (shape, dtype) in STATE.items()}
  if state.keys() != STATE.keys():
    raise ValueError("Incomplete model state")
  inputs = {"new_img": images, "desire": np.zeros(8, np.float32), "traffic_convention": np.array([[1., 0.]], np.float32),
            "action_t": np.array([[.395, .525]], np.float32), **state}
  raw, *updated = session.run(["outputs"] + ["next_" + k for k in STATE], inputs)
  prediction = decode(raw)
  next_state = dict(zip(STATE, updated, strict=True))
  for key, value in next_state.items():
    shape, dtype = STATE[key]
    if value.shape != shape or value.dtype != dtype or not np.isfinite(value).all():
      raise ValueError("Unexpected recurrent state")
  return prediction, next_state


def infer(session, images: np.ndarray, repeats: int):
  if repeats not in (1, 6):
    raise ValueError("Expected one frame or six presentations of a photograph")
  state = None
  for i in range(repeats):
    prediction, state = advance(session, images, state)
    if i == 0 or i == repeats - 1:
      yield prediction


def session_for(model: Path):
  ort = import_module("onnxruntime")
  options = ort.SessionOptions()
  options.intra_op_num_threads = 1
  options.inter_op_num_threads = 1
  return ort.InferenceSession(verified(model, MODEL_SHA), sess_options=options, providers=["CPUExecutionProvider"])


_session = None


def initialize(model: Path):
  global _session
  import_module("cv2").setNumThreads(1)
  _session = session_for(model)


def evaluate(session, key: str, rgb: np.ndarray, p2: np.ndarray, cam_to_road: np.ndarray) -> list[tuple]:
  source = planes(rgb)
  rows = []
  modes = MODES if key.startswith("um_") else MODES[:2]
  for mode in modes:
    if mode == "repeat6":
      continue
    yuv = planes(rgb, full_range=True) if mode == "full_range" else source
    views = [pack(yuv, warp(p2, cam_to_road, mode, i)) for i in (0, 1)]
    frames = np.stack([v[0] for v in views])
    outside = np.array([v[1] for v in views])
    # Obscure an entire view with limited-range black, not an all-zero UV plane.
    for j, fault in enumerate(("no_narrow", "no_wide")):
      if mode in (fault, "black"):
        frames[j, :4], frames[j, 4:] = 16, 128
    for i, outputs in enumerate(infer(session, frames, 6 if mode == "aligned" else 1)):
      rows.append((key, "repeat6" if i else mode, outside, *outputs))
  return rows


def worker(task: tuple) -> list[tuple]:
  if _session is None:
    raise RuntimeError("Missing ONNX worker")
  return evaluate(_session, *task)


def main() -> None:
  from openpilot.tools.corolla_sil.road_data import load
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("archive", type=Path)
  parser.add_argument("model", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=3)
  args = parser.parse_args()
  if args.cache.suffix != ".npz" or args.jobs < 1:
    raise ValueError("Expected .npz and positive worker count")
  tasks = ((s.key, s.rgb, s.p2, s.rect_to_road) for s in load(args.archive))
  rows = []
  with ProcessPoolExecutor(args.jobs, initializer=initialize, initargs=(args.model,)) as pool:
    for i, result in enumerate(pool.map(worker, tasks)):
      rows.extend(result)
      if (i + 1) % 10 == 0:
        print(i + 1, result[0][0], flush=True)
  keys, modes, outside, lines, stds, probs = zip(*rows, strict=True)
  np.savez_compressed(args.cache, keys=keys, modes=modes, outside=outside, lines=lines, stds=stds, probs=probs, model=MODEL_SHA)
  print(len(rows), "observations")


if __name__ == "__main__":
  main()
