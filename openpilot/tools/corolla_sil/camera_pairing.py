"""Desktop timing probe for the two successful-receive loops in modeld.

Narrow/main uses latest-only delivery, wide/extra uses FIFO. Frames are
synthetic immutable records, with no socket, buffer reuse or compute time.
A receive waits for availability. At an exact tie the packet is available.
Empty polls are folded into that wait, assuming unchanged metadata and
immediate retries. The finite replay ends when the required stream runs out.
It does not model inference, publication, process health or vehicle actions.
"""
import argparse
import csv
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

MS = 1_000_000
EPOCH = 1_000 * MS
PERIOD = 50 * MS
COUNT = 20
FAULT = 8  # one-based nominal frame number
GATE = 25 * MS
LOG_LIMIT = 10 * MS


@dataclass(frozen=True)
class Frame:
  frame_id: int
  exposure: int  # simulated physical start of exposure, ns
  sof: int       # time reported to the consumer, ns
  arrival: int   # earliest time this packet can be received, ns


@dataclass(frozen=True)
class Pair:
  main: Frame
  extra: Frame
  ready: int
  skip_main: int
  skip_extra: int
  conflated: int

  @property
  def logged(self) -> bool:
    return abs(self.main.sof - self.extra.sof) > LOG_LIMIT

  @property
  def mismatch(self) -> bool:
    return abs(self.main.exposure - self.extra.exposure) > LOG_LIMIT


def match(main: list[Frame], extra: list[Frame]) -> list[Pair]:
  """Skip counts apply since the previous pair. Arrival order is independent of reported SOF."""
  for stream in (main, extra):
    if any(f.arrival < f.exposure or f.exposure < 0 or f.sof < 0 or f.frame_id < 0 for f in stream):
      raise ValueError("Invalid frame metadata or arrival before exposure")
    if any(a.arrival > b.arrival for a, b in pairwise(stream)):
      raise ValueError("Packets must be in arrival order")
  pairs = []
  i = j = now = last_extra = 0
  while i < len(main) and j < len(extra):
    skip_main = skip_extra = conflated = 0
    # Every successful pair satisfies main.sof < extra.sof + GATE.
    # Together with the initial zero metadata, this forces a fresh main read.
    while True:
      if i == len(main):
        return pairs
      now = max(now, main[i].arrival)
      while i + 1 < len(main) and main[i + 1].arrival <= now:
        i += 1
        conflated += 1
      m = main[i]
      i += 1
      if m.sof >= last_extra + GATE:
        break
      skip_main += 1

    while True:
      if j == len(extra):
        return pairs
      e = extra[j]
      j += 1
      now = max(now, e.arrival)
      if m.sof < e.sof + GATE:
        break
      skip_extra += 1

    # The >10ms test logs an error without rejecting the pair.
    pairs.append(Pair(m, e, now, skip_main, skip_extra, conflated))
    last_extra = e.sof
  return pairs


def stream(*, phase: int = 0, delay: int = 0, restamp: bool = False, old_pixels: int = 0,
           lost: int = 0, jump: int = 0) -> list[Frame]:
  """At nominal ID 8 start a loss burst or perturb only its SOF. Timing parameters use ns.

  Phase shifts the entire exposure clock. Delay adds transport time. Restamp
  advances the reported SOF by that delay while keeping the source ID.
  Old pixels simulate earlier image content under fully current metadata.
  """
  out = []
  for i in range(1, COUNT + 1):
    if FAULT <= i < FAULT + lost:
      continue
    t = EPOCH + (i - 1) * PERIOD + phase
    sof = t + (delay if restamp else 0) + (jump if i == FAULT else 0)
    out.append(Frame(i, t - old_pixels, sof, t + 5 * MS + delay))
  return out


def cases():
  yield "normal", stream(), stream()
  # Signed extra minus main offsets, with ±1 ns probes around strict thresholds.
  for sign in (-1, 1):
    for delta in (LOG_LIMIT - 1, LOG_LIMIT, LOG_LIMIT + 1, GATE - 1, GATE, GATE + 1):
      phase = sign * delta
      yield f"phase_{phase:+d}", stream(), stream(phase=phase)
  for camera in ("main", "extra"):
    for name, fault in (("delay50", stream(delay=PERIOD)), ("restamp50", stream(delay=PERIOD, restamp=True)),
                        ("old50", stream(old_pixels=PERIOD)), ("drop", stream(lost=1)),
                        ("jump100", stream(jump=2 * PERIOD)), ("back100", stream(jump=-2 * PERIOD))):
      main, extra = (fault, stream()) if camera == "main" else (stream(), fault)
      yield f"{camera}_{name}", main, extra
  yield "both_delay150", stream(delay=3 * PERIOD), stream(delay=3 * PERIOD)
  yield "both_old150", stream(old_pixels=3 * PERIOD), stream(old_pixels=3 * PERIOD)
  yield "extra_drop3", stream(), stream(lost=3)


def rows():
  """One row per selected pair. The signed differences are extra minus main.

  Age is physical SOF to availability of the selected pair. Missing packet
  counts can be derived from COUNT and stream sizes. Unused tail packets
  are excluded from skip counts. ID gaps use only previously paired main IDs.
  """
  for case, main, extra in cases():
    last_id = 0
    for index, pair in enumerate(match(main, extra), 1):
      m, e = pair.main, pair.extra
      yield {
        "case": case, "pair": index, "main_n": len(main), "extra_n": len(extra), "main_id": m.frame_id, "extra_id": e.frame_id,
        "main_exposure_ns": m.exposure, "extra_exposure_ns": e.exposure, "main_sof_ns": m.sof, "extra_sof_ns": e.sof,
        "main_arrival_ns": m.arrival, "extra_arrival_ns": e.arrival,
        "ready_ns": pair.ready, "main_age_ns": pair.ready - m.exposure, "extra_age_ns": pair.ready - e.exposure,
        "sof_delta_ns": e.sof - m.sof, "exposure_delta_ns": e.exposure - m.exposure,
        "logged": int(pair.logged), "mismatch": int(pair.mismatch), "skip_main": pair.skip_main,
        "skip_extra": pair.skip_extra, "conflated_main": pair.conflated, "main_id_gap": max(0, m.frame_id - last_id - 1),
      }
      last_id = m.frame_id


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  output = list(rows())
  args.csv.parent.mkdir(parents=True, exist_ok=True)
  with args.csv.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(output[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(output)


if __name__ == "__main__":
  main()
