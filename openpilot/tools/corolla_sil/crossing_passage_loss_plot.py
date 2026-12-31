"""When do vehicle occupancy and pedestrian entry coincide after loss? Render measured CSVs."""
from itertools import product
from pathlib import Path
import sys

from openpilot.tools.corolla_sil import bound_report
from openpilot.tools.corolla_sil.crossing_passage_plot import INK, Sheet


def plot(outages, retimed):
  def x(t):
    if not 16. <= t <= 25.:
      raise ValueError("Time outside chart")
    return 274+114*(t-16.)

  def dot(t, y, color, radius=5.):
    s.parts.append(f'<circle cx="{x(t):.2f}" cy="{y}" r="{radius}" fill="{color}" stroke="white" stroke-width="1.5"/>')

  def identity(r):
    return r["plant"], r["delay"], r["cm"], r["kind"]

  controls = {identity(r)[:3]: r for r in outages if r["mode"] == "lost" and r["group"] == "still"}
  original = {identity(r): r for r in outages if r["mode"] == "lost" and r["group"] == "fixed" and r["kind"] in ("walk", "run")}
  changes = {identity(r): r for r in retimed if r["mode"] == "lost"}
  if (len(controls), len(original), len(changes)) != (12, 24, 24):
    raise ValueError("Incomplete occupancy group")
  bar, event, prior = "#6697bf", "#b6183a", "#16725c"
  s = Sheet(1110, "第 15 秒失去車角測距後，車身何時經過行人位置？")
  s.label(40, 101, "橫軸是模擬秒數。圓點標記行人剛進入車寬的時間，並非行人開始移動的時間。每組上排為步行，下排為跑步。", 20)
  s.line(47, 153, 99, 153, bar, 13)
  s.label(113, 160, "失訊後，路邊靜止對照的車身占用時段", 18)
  dot(18.5, 153, event, 7.)
  s.label(round(x(18.5))+15, 160, "重選起步時機後發生接觸", 18)
  dot(21.4, 153, prior, 7.)
  s.label(round(x(21.4))+15, 160, "原時刻進入，車尾已通過", 18)
  s.label(33, 215, "動力、延遲、行人近緣", 17, bold=True)
  for t in range(16, 26):
    s.line(x(t), 232, x(t), 946)
    s.label(x(t), 215, str(t), 17, align="middle")
  for i, key in enumerate(product(("nominal", "slow"), ("2", "5"), ("240", "540", "900"))):
    p, d, cm = key
    y = 260+i*60
    if i % 3 == 0:
      s.line(29, y-28, 1350, y-28, "#b5ccd9", 1.8)
    s.label(33, y+6, "一般" if p == "nominal" else "慢反應", 17, INK, bold=True)
    s.label(110, y+6, f"0.{d} 秒", 17)
    s.label(238, y+6, f"{18.+int(cm)/100.:.1f} m", 17, align="end")
    row = controls[key]
    front, tail = float(row["front_s"]), float(row["tail_s"])
    for kind, height in (("walk", y-10), ("run", y+10)):
      old, new = original[*key, kind], changes[*key, kind]
      a, b = float(old["entry_s"]), float(new["entry_s"])
      if (not front < b < tail < a or new["result"] != "L" or old["result"] != "P" or
          new["entry_s"] != new["contact_s"] or new["same_inputs"] != "1" or row["run"] != old["run"]):
        raise ValueError(f"Reassess outcome labels for {key}, {kind}")
      s.line(x(front), height, x(tail), height, bar, 12)
      dot(b, height, event, 6.5)
      dot(a, height, prior, 6.5)
  s.label(40, 1002, "原時刻只列 fixed 的 24 次橫穿。重選時刻依失訊後獨立靜止對照的車身通過中點設定，兩排分別按行人速度計算起步。", 18)
  s.label(40, 1044, "這些時刻是刻意挑選的壓力測試。每一組都另以觀測完整的版本跑相同行人劇本，結果見逐筆表。", 18, bold=True)
  return s.render()


def draw(root):
  lost = bound_report.read(root/"crossing_passage_loss.csv")
  retimed = bound_report.read(root/"crossing_passage_retime.csv")
  (root/"crossing_passage_loss.svg").write_text(plot(lost, retimed))


if __name__ == "__main__":
  draw(Path(sys.argv[1]))
