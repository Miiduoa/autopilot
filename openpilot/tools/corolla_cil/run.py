#!/usr/bin/env python3
"""
Runs the camera-in-the-loop road situations and prints what the car did in each.

  python openpilot/tools/corolla_cil/run.py                      everything, about an hour on four cores
  python openpilot/tools/corolla_cil/run.py person_crossing_50   one situation
  python openpilot/tools/corolla_cil/run.py --list

Every situation runs in its own process with its own settings store, and its own virtual screen when there is none.
One second of driving takes about 20 seconds: every camera frame is rendered and goes through the real driving model.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


def _one(name: str, out: Path) -> None:
  from openpilot.common.prefix import OpenpilotPrefix

  with OpenpilotPrefix(f"cil_{os.getpid()}"):    # own settings store and message queues, removed afterwards
    import numpy as np
    from PIL import Image

    from openpilot.common.params import Params
    from openpilot.tools.corolla_cil.scenarios import BY_NAME, measure
    from openpilot.tools.corolla_cil.sim import apply_device_defaults, run

    case = BY_NAME[name]
    apply_device_defaults(Params())
    r = run(case.scenario, keep_frames=case.frames, **case.sim_kwargs)
    m = measure(case, r)
    (out / f"{name}.json").write_text(json.dumps(m, indent=1))
    arrays: dict[str, Any] = {k: v.astype(np.float32) for k, v in r.cols.items()}
    for actor, rec in r.actors.items():
      arrays.update({f"{actor}.{k}": v.astype(np.float32) for k, v in rec.items()})
    np.savez_compressed(out / f"{name}.npz", t=r.t.astype(np.float32), sources=np.array(r.sources), **arrays)
    for t, img in r.frames.items():
      Image.fromarray(img).save(out / f"{name}_{t:04.1f}s.jpg", quality=85)


def _spawn(name: str, out: Path) -> tuple[str, int, float]:
  t0 = time.monotonic()
  env = dict(os.environ, DEV=os.environ.get("DEV", "CPU:LLVM"))
  cmd = [sys.executable, __file__, "--one", name, "--out", str(out)]
  if not os.environ.get("DISPLAY") and shutil.which("xvfb-run"):
    cmd = ["xvfb-run", "-a", "-s", "-screen 0 1920x1200x24"] + cmd
  with open(out / f"{name}.log", "w") as log:
    code = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
  return name, code, time.monotonic() - t0


def report(names: list[str], out: Path) -> bool:
  from openpilot.tools.corolla_cil.scenarios import BY_NAME, check, integrity, outcome

  ok = True
  for group in ("CORE", "OBSERVE"):
    rows = [n for n in names if BY_NAME[n].group == group]
    if not rows:
      continue
    print(f"\n{group}")
    for n in rows:
      path = out / f"{n}.json"
      if not path.exists():
        print(f"  {n:30s} DID NOT RUN, see {out / (n + '.log')}")
        ok = False
        continue
      m = json.loads(path.read_text())
      line = f"{outcome(m)}. lane offset max {m['offset_max']:.2f} m, {m['v_start']:.0f} -> {m['v_min']:.0f} (min) -> {m['v_end']:.0f} km/h"
      line += f", braking up to {m['decel_max']:.1f} m/s^2"
      if m["fcw"]:
        line += ", forward collision warning"
      if group == "CORE":
        bad = check(BY_NAME[n], m)
        ok &= not bad
        print(f"  {n:30s} {'FAIL: ' + '; '.join(bad) + '. ' if bad else 'ok    '} {line}")
      else:
        bad = integrity(m)
        ok &= not bad
        print(f"  {n:30s} {'FAIL: ' + '; '.join(bad) + '. ' if bad else ''}{line}")
  return ok


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("names", nargs="*")
  ap.add_argument("--list", action="store_true")
  ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
  ap.add_argument("--out", type=Path, default=Path(tempfile.gettempdir()) / "corolla_cil")
  ap.add_argument("--one", help=argparse.SUPPRESS)
  ap.add_argument("--report-only", action="store_true", help="print the table from results that are already in --out")
  args = ap.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)

  if args.one:
    _one(args.one, args.out)
    return 0

  from openpilot.tools.corolla_cil.scenarios import BY_NAME, CASES

  if args.list:
    for c in CASES:
      print(f"{c.group:8s} {c.scenario.name:30s} {c.scenario.duration:4.0f} s  {c.scenario.note}")
    return 0

  names = args.names or [c.scenario.name for c in CASES]
  unknown = [n for n in names if n not in BY_NAME]
  if unknown:
    ap.error(f"unknown: {', '.join(unknown)}. --list shows what there is")

  if not args.report_only:
    with ThreadPoolExecutor(args.jobs) as pool:
      for name, code, wall in pool.map(lambda n: _spawn(n, args.out), names):
        print(f"{name}: {'done' if code == 0 else 'FAILED'} in {wall / 60:.1f} min", flush=True)
  return 0 if report(names, args.out) else 1


if __name__ == "__main__":
  sys.exit(main())
