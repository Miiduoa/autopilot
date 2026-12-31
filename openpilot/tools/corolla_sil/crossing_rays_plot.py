"""Rebuild the level-camera sightline and the turn-back comparison from archived results."""
import argparse
from pathlib import Path

from openpilot.tools.corolla_sil import bound_report, crossing_rays as rays


def draw(rows):
  common = {r["scene"]+"_"+r["rule"]: r for r in rows if (r["kph"], r["plant"], r["delay"]) == ("20", "nominal", "2")}
  depth = rays.DEPTH-float(common["stay_expire"]["advanced_m"])
  ground = rays.HEIGHT*rays.F/(368.5-rays.CY)
  eye, road, scale = 115, 292, 100
  top = road-scale*rays.HEIGHT
  hit = eye+scale*ground
  start = eye+scale*depth
  ink = "#152e47"
  danger, teal = "#b1313d", "#007268"
  a = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="632" viewBox="0 0 1000 632" role="img">',
       '<title>近場視線下緣與行人折返時的再煞車</title>',
       '<rect width="1000" height="632" fill="#f8fafc"/>',
       '<g font-family="Noto Sans CJK TC, Microsoft JhengHei, sans-serif">']

  def label(x, y, msg, size=15, col=ink, align="start", weight=400):
    a.append(f'<text x="{x:.1f}" y="{y}" fill="{col}" font-size="{size}" font-weight="{weight}" text-anchor="{align}">{msg}</text>')

  def line(path, color, width=1.5):
    a.append(f'<path d="{path}" stroke="{color}" stroke-width="{width}" fill="none"/>')

  def dot(x, y, color):
    a.append(f'<circle cx="{x:.1f}" cy="{y}" r="5" fill="{color}"/>')

  label(30, 39, "停下時，鏡頭下方仍有一段看不到的路", 25, weight=700)
  label(30, 70, "合成直路　標準車輛模型　20 km/h　固定線初距 18 m　感測延遲 0.2 秒", 16)
  a.append(f'<path d="M{eye} {top} L{hit:.1f} {road} H{eye}Z" fill="#fbead7"/>')
  line(f"M{eye} {top} L{hit:.1f} {road} H957", "#a7681b", 2.5)
  line(f"M{eye} {top} V{road}H957", ink)
  line(f"M{eye} {top+21} l75 60 h45 l25 28 V{road}", "#5c7996", 3)
  dot(eye, top, ink)
  label(eye-4, top-12, "鏡頭")
  label(30, 227, "1.70 m")
  label(286, 238, "視野下方", 17, "#8a5619", weight=700)
  label(275, 314, "車頭", align="middle")
  label(695, 165, "最低取樣射線", 16, "#925611")
  line("M685 161 H639 L575 239", "#a7681b")
  a.append(f'<rect x="{start:.1f}" y="257" width="60" height="35" rx="2" fill="{danger}"/>')
  label(start+30, 282, "35 cm", 14, "#ffffff", "middle", 700)
  label(start+30, 314, f"低障礙近側 {depth:.2f} m", 15, danger, "middle")
  label(hit+6, 314, f"地面起點 {ground:.2f} m", 15, "#925611", "middle")
  dot(hit, road, "#a7681b")
  label(362, 124, "側視圖，同一比例。距離從鏡頭量起。", 15, "#526678")
  line("M30 339 H970", "#b6c6d6")
  label(30, 379, "另一個情境　站立行人走開後，在 8.4 秒折返", 21, weight=700)
  label(30, 407, "兩組都在 8.23 秒重新起步。煞車時間取模擬車收到第一筆小於或等於 −0.5 m/s² 的再煞車命令。", 15)
  for i, (rule, title, color) in enumerate((("wide", "起步後只看中央", danger), ("watch", "起步後兼查兩側", teal))):
    r = common["return_"+rule]
    y = 469+93*i
    label(30, y+5, title, 17, color, weight=700)
    line(f"M203 {y}H736", "#becdda", 2)
    p = []
    for key, header in (("restart_s", "起步"), ("rearm_s", "再停讓"), ("brake_s", "實收煞車")):
      t = float(r[key])
      x = 203+205*(t-8.)
      p.append(x)
      dot(x, y, color)
      label(x, y-16, header, 14, color, "middle")
      label(x, y+24, f"{t:.2f} s", 14, ink, "middle")
    line(f"M{p[1]} {y} H{p[2]}", color, 4)
    text = f"{float(r['contact_s']):.2f} 秒接觸" if r["contact_s"] else f"停住，餘 {float(r['min_m']):.2f} m"
    label(772, y+6, text, 18, color, weight=700)
  label(30, 617, "採用近似 KITTI 0019 的理想幾何，未量測 C3X 鏡頭及 Altis 加裝模組。", 14, "#526678")
  return "\n".join([*a, "</g></svg>"])+"\n"


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  folder = parser.parse_args().directory
  (folder/"crossing_rays.svg").write_text(draw(bound_report.read(folder/"crossing_rays.csv")))


if __name__ == "__main__":
  main()
