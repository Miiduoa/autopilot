"""Synthetic crop archives only. No external datasets or image downloads."""
from contextlib import contextmanager
import csv
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from openpilot.tools.corolla_sil import light_data as data


def picture(color: str, size=(8, 12), fmt="JPEG", mode="RGB") -> bytes:
  stream = io.BytesIO()
  Image.new(mode, size, color).save(stream, format=fmt)
  return stream.getvalue()


@contextmanager
def archive(entries: dict[str, bytes], expected: dict):
  with TemporaryDirectory() as tmp:
    path = Path(tmp) / "lights.zip"
    with ZipFile(path, "w") as z:
      z.writestr("images/diagram.png", b"unrelated")
      z.writestr(data.PREFIX + "training/", b"")
      z.writestr(data.PREFIX + ".DS_Store", b"metadata")
      z.writestr(data.PREFIX + "training/red/.DS_Store", b"metadata")
      for name, payload in entries.items():
        z.writestr(data.PREFIX + name, payload)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    with patch.object(data, "DATA_SHA", sha), patch.dict(data.EXPECTED, expected, clear=True):
      yield path


class TestLightData(unittest.TestCase):
  def test_sorted_keys_and_native_resolution(self):
    entries = {"training/red/z.jpg": picture("red"), "test/yellow/b.jpg": picture("yellow"),
               "training/red/a.jpg": picture("red", size=(13, 5)), "test/green/c.jpg": picture("green")}
    with archive(entries, {("training", "red"): 2, ("test", "yellow"): 1, ("test", "green"): 1}) as path:
      original = path.read_bytes()
      samples = data.load(path)
      self.assertEqual([c.key for c in samples], ["c", "b", "a", "z"])
      for c in samples:
        self.assertEqual(c.rgb.dtype, np.uint8)
        with Image.open(io.BytesIO(entries[f"{c.split}/{c.label}/{c.key}.jpg"])) as expected:
          np.testing.assert_array_equal(c.rgb, np.asarray(expected))
      self.assertEqual(samples[2].rgb.shape, (5, 13, 3))
      report = path.with_suffix(".csv")
      with patch("sys.argv", ["light_data", str(path), "--csv", str(report)]):
        data.main()
      with report.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
      self.assertEqual(len(rows), 3)
      self.assertEqual([int(rows[-1][k]) for k in ("images", "distinct_sizes", "min_width", "max_width", "min_height", "max_height")], [2, 2, 8, 13, 5, 12])
      self.assertTrue(all(r["archive_sha256"] == data.DATA_SHA for r in rows))
      self.assertEqual(path.read_bytes(), original)
      self.assertEqual(set(path.parent.iterdir()), {path, report})

  def test_digest_precedes_zip_decoding(self):
    with TemporaryDirectory() as tmp:
      path = Path(tmp) / "bad.zip"
      path.write_bytes(b"not a ZIP")
      for action in (data.audit, data.load):
        with self.assertRaisesRegex(ValueError, "digest"):
          action(path)

  def test_reject_bad_paths_classes_counts_and_keys(self):
    payload = picture("red")
    counts = {("training", "red"): 1}
    for name in ("training/blue/r.jpg", "holdout/red/r.jpg", "training/red/r.png", "training/red/sub/r.jpg", "training/red/../r.jpg"):
      with self.subTest(name=name), archive({name: payload}, counts) as path, self.assertRaises(ValueError):
        data.load(path)
    with archive({"training/red/x.jpg": payload}, {("training", "red"): 2}) as path, self.assertRaisesRegex(ValueError, "counts"):
      data.load(path)
    with archive({"training/red/x.jpg": payload, "test/green/x.jpg": picture("green")}, {**counts, ("test", "green"): 1}) as path:
      with self.assertRaisesRegex(ValueError, "repeated"):
        data.load(path)

  def test_reject_non_rgb_or_wrong_format(self):
    for payload in (picture("white", mode="L"), picture("red", fmt="PNG")):
      with archive({"training/red/x.jpg": payload}, {("training", "red"): 1}) as path, self.assertRaisesRegex(ValueError, "RGB JPEG"):
        data.load(path)

  def test_encoded_and_decoded_duplicate_counts(self):
    same = picture("red")
    # Bytes after the JPEG end marker change the file digest without changing pixels.
    entries = {"training/red/a.jpg": same, "training/red/b.jpg": same,
               "test/red/c.jpg": same, "test/green/d.jpg": same + b"metadata"}
    counts = {("training", "red"): 2, ("test", "red"): 1, ("test", "green"): 1}
    with archive(entries, counts) as path:
      with self.assertRaisesRegex(ValueError, "Duplicate decoded"):
        data.load(path)
      rows = {(r["split"], r["label"]): r for r in data.audit(path)}
      red = rows["training", "red"]
      self.assertEqual((red["jpeg_duplicate_excess"], red["rgb_duplicate_excess"]), (1, 1))
      self.assertEqual((red["jpeg_cross_split"], red["jpeg_cross_label"]), (2, 0))
      self.assertEqual((red["rgb_cross_group"], red["rgb_cross_split"], red["rgb_cross_label"]), (2, 2, 2))
      green = rows["test", "green"]
      self.assertEqual((green["jpeg_cross_group"], green["rgb_cross_group"]), (0, 1))

  def test_different_shapes_do_not_share_pixel_identity(self):
    entries = {"training/red/a.jpg": picture("red", (8, 12)), "training/red/b.jpg": picture("red", (12, 8))}
    with archive(entries, {("training", "red"): 2}) as path:
      a, b = data.load(path)
      self.assertEqual(a.rgb.tobytes(), b.rgb.tobytes())
      self.assertEqual(data.audit(path)[0]["rgb_duplicate_excess"], 0)
