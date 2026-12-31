"""Offline cross-checks. The two model daemons are parsed as text, never imported or run."""
import ast
from collections import deque
import csv
import io
from pathlib import Path
import unittest

from openpilot.tools.corolla_sil.camera_pairing import COUNT, FAULT, GATE, LOG_LIMIT, MS, PERIOD, Frame, cases, match, rows, stream

ROOT = Path(__file__).resolve().parents[2]


def reference(main: list[Frame], extra: list[Frame]) -> list[tuple[int, int, int, bool]]:
  """Literal loop with 100 ms empty polls and retained last metadata, checked against both daemons below."""
  narrow, wide = deque(main), deque(extra)
  now = 0

  def recv(queue: deque[Frame], latest: bool) -> Frame | None:
    nonlocal now
    if not queue:
      raise StopIteration
    if queue[0].arrival > now + 100_000_000:
      now += 100_000_000
      return None
    packet = queue.popleft()
    now = max(now, packet.arrival)
    while latest and queue and queue[0].arrival <= now:
      packet = queue.popleft()
    return packet

  out = []
  buf_main = None
  main_sof = extra_sof = 0
  try:
    while True:
      while main_sof < extra_sof + 25_000_000:
        buf_main = recv(narrow, True)
        if buf_main is None:
          break
        main_sof = buf_main.sof
      if buf_main is None:
        continue
      while True:
        buf_extra = recv(wide, False)
        if buf_extra is not None:
          extra_sof = buf_extra.sof
        if buf_extra is None or main_sof < extra_sof + 25_000_000:
          break
      if buf_extra is None:
        continue
      out.append((buf_main.frame_id, buf_extra.frame_id, now, abs(main_sof - extra_sof) > 10_000_000))
  except StopIteration:
    return out


class TestCameraPairing(unittest.TestCase):
  def test_both_sources_match_the_receive_assumptions(self):
    # Guard against a changed comparator, a different client queue mode, or
    # turning the error log into a rejection. Never run vehicle code here.
    gate = f"meta_main.timestamp_sof < meta_extra.timestamp_sof + {GATE}"
    error = f"abs(meta_main.timestamp_sof - meta_extra.timestamp_sof) > {LOG_LIMIT}"
    for relative in ("selfdrive/modeld/modeld.py", "sunnypilot/modeld_v2/modeld.py"):
      tree = ast.parse((ROOT / relative).read_text())
      assignments = {ast.unparse(n.targets[0]): ast.unparse(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign)}
      self.assertEqual(assignments["vipc_client_main"], "VisionIpcClient('camerad', vipc_client_main_stream, True)")
      self.assertEqual(assignments["vipc_client_extra"], "VisionIpcClient('camerad', VisionStreamType.VISION_STREAM_WIDE_ROAD, False)")
      outer, = [n for n in ast.walk(tree) if isinstance(n, ast.While) and isinstance(n.body[0], ast.While) and ast.unparse(n.body[0].test) == gate]
      main_loop, missing, dual = outer.body[:3]
      assert isinstance(main_loop, ast.While) and isinstance(missing, ast.If) and isinstance(dual, ast.If)
      self.assertEqual(ast.unparse(main_loop.body[0]), "buf_main = vipc_client_main.recv()")
      self.assertEqual(ast.unparse(main_loop.body[1]), "meta_main = FrameMeta(vipc_client_main)")
      self.assertEqual(ast.unparse(missing.test), "buf_main is None")
      self.assertEqual(ast.unparse(dual.test), "use_extra_client")
      extra_loop, missing, warning = dual.body
      assert isinstance(extra_loop, ast.While) and isinstance(missing, ast.If) and isinstance(warning, ast.If)
      self.assertEqual(ast.unparse(extra_loop.body[0]), "buf_extra = vipc_client_extra.recv()")
      self.assertEqual(ast.unparse(extra_loop.body[1]), "meta_extra = FrameMeta(vipc_client_extra)")
      self.assertEqual(ast.unparse(extra_loop.body[2]), f"if buf_extra is None or {gate}:\n    break")
      self.assertEqual(ast.unparse(missing.test), "buf_extra is None")
      self.assertEqual(ast.unparse(warning.test), error)
      call, = warning.body
      self.assertIsInstance(call, ast.Expr)
      self.assertTrue(ast.unparse(call).startswith("cloudlog.error("))
      self.assertFalse(warning.orelse)
      self.assertEqual(ast.unparse(outer.body[3]), "sm.update(0)")

  def test_every_pair_matches_literal_poll_loop(self):
    for name, main, extra in cases():
      with self.subTest(name=name):
        pairs = match(main, extra)
        actual = [(p.main.frame_id, p.extra.frame_id, p.ready, p.logged) for p in pairs]
        self.assertEqual(actual, reference(main, extra))
        for p in pairs:
          self.assertGreaterEqual(p.ready, max(p.main.arrival, p.extra.arrival))
          self.assertLess(p.main.sof, p.extra.sof + GATE)

  def test_error_threshold_is_strict_and_keeps_both_signs(self):
    for sign in (-1, 1):
      for delta in (LOG_LIMIT - 1, LOG_LIMIT, LOG_LIMIT + 1):
        pairs = match(stream(), stream(phase=sign * delta))
        self.assertEqual(len(pairs), COUNT)
        self.assertTrue(all(p.logged == (delta > LOG_LIMIT) for p in pairs))

  def test_gate_boundary_is_asymmetric(self):
    for shift, begin, second, count in ((-GATE - 1, (1, 2), (2, 3), 19), (-GATE, (1, 2), (2, 3), 19),
                                        (-GATE + 1, (1, 1), (2, 2), 20), (GATE, (1, 1), (2, 2), 20),
                                        (GATE + 1, (1, 1), (3, 2), 19)):
      pairs = match(stream(), stream(phase=shift))
      self.assertEqual(len(pairs), count)
      self.assertEqual([(p.main.frame_id, p.extra.frame_id) for p in pairs[:2]], [begin, second])
      self.assertTrue(all(p.logged for p in pairs))

  def test_delay_and_relabeling_are_distinct(self):
    delayed = match(stream(delay=PERIOD), stream())
    self.assertEqual(len(delayed), COUNT)
    self.assertTrue(all(p.ready - p.extra.exposure == 55 * MS and not p.logged and not p.mismatch for p in delayed))
    retimed = match(stream(delay=PERIOD, restamp=True), stream())
    self.assertEqual(len(retimed), COUNT - 1)
    self.assertTrue(all(p.main.frame_id + 1 == p.extra.frame_id and p.mismatch and not p.logged for p in retimed))
    repeated = match(stream(), stream(old_pixels=PERIOD))
    self.assertTrue(all(p.main.frame_id == p.extra.frame_id and p.mismatch and not p.logged for p in repeated))
    both = match(stream(delay=3 * PERIOD), stream(delay=3 * PERIOD))
    self.assertTrue(all(p.ready - p.main.exposure == 155 * MS and not p.mismatch and not p.logged for p in both))

  def test_jump_and_loss_then_recovery(self):
    jumped = match(stream(jump=100 * MS), stream())
    p, recovered = jumped[FAULT - 1:FAULT + 1]
    self.assertEqual((p.main.frame_id, p.extra.frame_id, p.logged, p.mismatch), (8, 10, False, True))
    self.assertEqual((recovered.main.frame_id, recovered.extra.frame_id, recovered.conflated), (11, 11, 1))
    p, recovered = match(stream(), stream(lost=3))[FAULT - 1:FAULT + 1]
    self.assertEqual((p.main.frame_id, p.extra.frame_id, p.logged, p.mismatch), (8, 11, True, True))
    self.assertEqual((recovered.main.frame_id, recovered.extra.frame_id, recovered.conflated, recovered.skip_main), (12, 12, 2, 1))
    for _, main, extra in cases():
      if main[0] == extra[0]:
        tail = match(main, extra)[-1]
        self.assertEqual((tail.main.frame_id, tail.extra.frame_id), (COUNT, COUNT))

  def test_empty_invalid_and_unmatched_tails(self):
    self.assertEqual(match(stream(), []), [])
    self.assertEqual(match([], stream()), [])
    self.assertEqual(match(stream(), stream(phase=-GATE)[:1]), [])
    self.assertEqual(match(stream()[:2], stream(phase=GATE + 1))[0].extra.frame_id, 1)
    with self.assertRaises(ValueError):
      match(list(reversed(stream())), stream())
    with self.assertRaises(ValueError):
      match(stream(), [Frame(1, 2, 2, 1)])

  def test_published_report_matches_every_row(self):
    data = list(rows())
    report = ROOT.parent / "docs/altis/research/camera_pairing.csv"
    expected = io.StringIO(newline="")
    writer = csv.DictWriter(expected, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    self.assertEqual(report.read_bytes(), expected.getvalue().encode())
    self.assertEqual((len({r["case"] for r in data}), len(data)), (28, 544))
    self.assertEqual(sum(r["logged"] for r in data), 162)
    self.assertEqual(sum(r["mismatch"] for r in data), 238)
    self.assertEqual(sum(r["mismatch"] and not r["logged"] for r in data), 78)
    self.assertEqual(sum(r["logged"] and not r["mismatch"] for r in data), 2)
