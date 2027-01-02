"""Render paired contact and unnecessary-stop counts from the desktop observations."""
import csv
from itertools import product
from pathlib import Path
import sys

from openpilot.tools.corolla_sil.crossing_passage_plot import Sheet
from openpilot.tools.corolla_sil.crossing_restore_plot import RED, BLUE, ORANGE

PAIRS = tuple(product(("nominal", "slow"), ("2", "5"), ("240", "540", "900")))
COLUMNS = (("橫穿接觸", 24, RED), ("靜止多停", 12, ORANGE), ("雙幀誤停", 12, ORANGE), ("三幀誤停", 12, ORANGE))


def counts(rows, controls):
  kinds = ("walk", "run", "still", *controls)
  cases = {(r["plant"], r["delay"], r["cm"], r["kind"]): r for r in rows}
  if len(rows) != len(cases) or set(cases) != {(*p, k) for p, k in product(PAIRS, kinds)}:
    raise ValueError("Incomplete or duplicated trial")
  total = 0
  for r in rows:
    contact = r["result"] in ("F", "L")
    if contact != bool(r["contact_s"]) or (contact and r["kind"] not in ("walk", "run")):
      raise ValueError("Inconsistent contact")
    total += int(contact)
  return (total, *(sum(bool(r["stop2_s"]) for r in rows if r["kind"] == k) for k in kinds[2:]))


def sensitivity(page, rows):
  order = ("visible", "hidden", "early", "return", "confirm")
  titles = ("完整觀測", "漏看最初兩幀", "消失時先減速", "重現時比位置", "三筆確認")
  offsets = ("0", "5", "10", "15", "20", "30", "40")
  if len(rows) != 24*len(order)*len(offsets):
    raise ValueError("Missing sensitivity trials")
  page.label(40, 912, "三　保留原感測和行車軌跡，將行人真實位置往車輛方向移近", 23, BLUE, bold=True)
  page.line(40, 928, 1350, 928, BLUE, 2)
  page.label(60, 970, "每格 24 組的接觸數", 19, BLUE)
  for j, cm in enumerate(offsets):
    x = 364+150*j
    page.label(x, 970, f"{cm} cm", 20, BLUE, "middle", True)
    for i, (mode, label) in enumerate(zip(order, titles, strict=True)):
      group = [r for r in rows if r["mode"] == mode and r["nearer_cm"] == cm]
      keys = {(r["plant"], r["delay"], r["cm"], r["kind"]) for r in group}
      if len(group) != 24 or keys != {(*p, kind) for p, kind in product(PAIRS, ("walk", "run"))}:
        raise ValueError("Invalid offset comparison")
      n = sum(bool(r["contact_s"]) for r in group)
      y = 1016+44*i
      if not j:
        page.label(60, y, label, 20)
      page.line(x-65, y-7, x+65, y-7, "#f0f4f7", 34)
      if n:
        page.line(x-65, y-7, x-65+130*n/24, y-7, "#f8c9c2", 34)
      page.label(x, y, str(n), 20, RED, "middle", True)


def plot(main, pauses, windows, offsets):
  page = Sheet(1322, "攔下重送或提早減速，能否避開行人？")
  page.label(40, 102, "每列 24 組橫穿，每種路邊對照各 12 組。計至首次接觸或第 35 秒，數字越小越好。橫線表示沒有這項試驗。", 20)
  for i, (label, _, color) in enumerate(COLUMNS):
    page.label(600+i*215, 156, label, 21, color, "middle", True)

  def group(y, title):
    page.label(40, y, title, 23, BLUE, bold=True)
    page.line(40, y+16, 1350, y+16, BLUE, 2)

  def row(y, label, values):
    page.label(60, y, label, 20)
    for i, (_, limit, color) in enumerate(COLUMNS):
      x = 600+i*215
      if i >= len(values):
        page.label(x, y, "—", 17, "#73808c", "middle")
        continue
      n = values[i]
      page.line(x-86, y-7, x+86, y-7, "#f0f4f7", 34)
      if n:
        page.line(x-86, y-7, x-86+172*n/limit, y-7, "#f8c9c2" if i == 0 else "#f8dfac", 34)
      page.label(x, y, f"{n} / {limit}", 19, color, "middle", True)

  group(202, "一　車角資料重送")
  trials = (("clean", "pose", "正常傳送，核對行程"), ("clean", "copy", "正常傳送，再查內容重複"),
            ("retag", "clock", "重貼時間與編號，只核對外層"), ("retag", "pose", "重貼時間與編號，再核對行程"),
            ("rebind", "pose", "連行程也更新，核對行程"), ("rebind", "copy", "連行程也更新，再查內容重複"))
  for j, (fault, rule, label) in enumerate(trials):
    group_rows = [r for r in main if (r["fault"], r["rule"]) == (fault, rule)]
    row(250+45*j, label, counts(group_rows, ()))
  group(537, "二　行人先移動、停步一秒，再橫穿")
  row(586, "完整觀測", counts([r for r in pauses if r["mode"] == "visible"], ()))
  for j, (mode, label) in enumerate((("hidden", "漏看最初兩幀"), ("early", "消失時先減速"),
                                     ("return", "重新出現時比位置"), ("confirm", "等重現後三筆確認"))):
    row(631+j*45, label, counts([r for r in windows if r["mode"] == mode], ("false", "three")))
  page.line(40, 802, 1350, 802)
  page.label(40, 846, "接觸包含車速為零時的車側接觸。多停指第二人沒有移動，車子卻再次停下。雙幀、三幀是向內錯報 30 cm 的次數。", 19)
  sensitivity(page, offsets)
  page.label(40, 1253, "第三項是第二項的幾何敏感度分析，沒有重新生成影像。橫穿與停步的時間不變，只改動第二人沿車道方向的位置。", 19)
  page.label(40, 1292, "第一、二項的起步時刻與動作不同。只比較同批同劇本，不能推估道路事故率。假想感測器和合成預測均未上車。", 19)
  return page.render()


def main(path):
  groups = []
  for suffix in ("", "_pause", "_window", "_offset"):
    with (path/f"crossing_fresh{suffix}.csv").open() as f:
      groups.append(list(csv.DictReader(f)))
  (path/"crossing_fresh.svg").write_text(plot(*groups))


if __name__ == "__main__":
  main(Path(sys.argv[1]))
