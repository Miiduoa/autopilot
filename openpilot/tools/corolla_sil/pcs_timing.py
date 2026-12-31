"""Offline observability of an injected PCS pulse, independent of the vehicle loop.

All positive requests are hypothetical probes 30 ms apart. This tests the log
classifier after decoding. It does not simulate engagement or issue commands.
"""
import csv
import sys
from dataclasses import asdict, dataclass
from itertools import product

from openpilot.tools.corolla_sil.drive_check import PcsCoverage

TICK_MS = 10
TX_PERIOD = 3  # ticks
MARGIN = 50    # ticks on either side of the pulse


@dataclass
class Timing:
  duration_ms: int
  period_ms: int
  delay_ms: int
  drop_first: bool
  runs: int = 0
  runs_with_overlap: int = 0
  runs_no_detection: int = 0
  runs_only_late: int = 0
  during: int = 0
  matched: int = 0
  reported_inactive: int = 0
  uncertain: int = 0
  after: int = 0
  late: int = 0


def sweep(duration: int, period: int, delay: int, drop_first: bool) -> Timing:
  """Inputs in ticks. Weight each pair of sampling phases equally within a row."""
  if duration <= 0 or period <= 0 or delay < 0 or delay + period >= MARGIN:
    raise ValueError("Expected a pulse and a sample after the final delayed observation")
  row = Timing(duration * TICK_MS, period * TICK_MS, delay * TICK_MS, drop_first)
  for phase, tx_phase in product(range(period), range(TX_PERIOD)):
    row.runs += 1
    p = PcsCoverage()
    for tick in range(-MARGIN, duration + MARGIN):
      nanos = (tick + MARGIN) * TICK_MS * 1_000_000
      source_tick = tick - delay
      if source_tick % period == phase:
        active = 0 <= source_tick < duration
        if not (drop_first and active and source_tick == phase):
          p.sample(nanos, active)
      if tick >= 0 and tick % TX_PERIOD == tx_phase:
        p.observe_positive(nanos)
      if tick == duration - 1:
        during = p.positives
        matched = p.fresh_active
        row.during += during
        row.matched += matched
        row.reported_inactive += p.fresh_inactive
        row.uncertain += p.uncertain_other + p.uncertain_after_active + p.first_clear
    row.after += p.positives - during
    row.late += p.fresh_active - matched
    if during:
      row.runs_with_overlap += 1
      row.runs_no_detection += p.fresh_active == 0
      row.runs_only_late += matched == 0 and p.fresh_active > 0
  return row


def main() -> None:
  writer = csv.DictWriter(sys.stdout, fieldnames=list(Timing.__annotations__), lineterminator="\n")
  writer.writeheader()
  for params in product((1, 10, 50, 100), (1, 3, 5, 10), (0, 2, 6, 12), (False, True)):
    writer.writerow(asdict(sweep(*params)))


if __name__ == "__main__":
  main()
