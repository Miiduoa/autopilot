"""Render the measured departures, including mobility lost in empty and moving controls."""
import argparse
from pathlib import Path

from openpilot.tools.corolla_sil import bound_report, cruise_restart as cr, lead_departure as ld

GROUPS = (
  ("前車不動", (("still", "正常通報"), ("vision", "影像漏看 3.5 秒"), ("radar", "雷達漏看 3.5 秒"),
              ("both150", "兩路漏看 1.5 秒"), ("both250", "兩路漏看 2.5 秒"), ("both350", "兩路漏看 3.5 秒"),
              ("blind", "兩路持續漏看"), ("hidden", "兩路都指向遠車"), ("swap", "遠車沿用原編號"), ("ghost", "兩路誤報平順前移"))),
  ("前車移動或離開", (("roll1", "前移 1 m"), ("roll8", "前移 8 m"), ("move250", "前移時漏看 2.5 秒"),
                   ("move350", "前移時漏看 3.5 秒"), ("far", "離開後露出遠車"), ("reuse", "遠車沿用原編號"),
                   ("empty", "離開後空路"), ("cut", "離開兩秒後有車切入"))),
)


def render(rows):
  table = {(r["plant"], r["mode"], r["trial"]): r for r in rows}
  if len(table) != len(rows) or len(rows) != len(ld.CASES)*len(ld.MODES)*len(cr.PLANTS):
    raise ValueError("Expected full grid")
  svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 1160" role="img" aria-labelledby="title desc">',
         '<title id="title">跟停後的起步與首次接觸</title>',
         '<desc id="desc">每列一個合成情境。紅色為接觸速度，米色為未接觸的起步時間，藍色為未見起步。</desc>',
         '<rect width="1120" height="1160" fill="#FAFBFC"/><g font-family="Noto Sans CJK TC, Noto Sans CJK SC, sans-serif">']
  ink, muted = "#102E43", "#465B6C"

  def label(x, y, msg, size=19, color=ink, weight=400, align="start"):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{align}">{msg}</text>')

  def box(x, y, width, height, fill):
    svg.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="4" fill="{fill}"/>')

  label(44, 52, "Altis 1.8 汽油版   /   桌面模擬   /   18 種情境 × 2 種反應 × 3 種判斷", 18, muted, 600)
  label(44, 106, "前車訊號消失，何時仍會起步或接觸？", 39, ink, 700)
  for x, fill, msg in ((44, "#FADCD4", "接觸速度（km/h）"), (370, "#F8EAC8", "起步秒數，片內未接觸"), (772, "#DDECF5", "至片尾未起步")):
    box(x, 136, 25, 20, fill)
    label(x+36, 153, msg, 19, muted)
  for i, plant in enumerate(("一般反應", "慢反應")):
    x = 250 + 420*i
    box(x, 187, 403, 39, "#1D4862")
    label(x+201, 214, plant, 21, "white", 600, "middle")
    for j, method in enumerate(("原始", "兩路配對", "軌跡連續")):
      label(x+65+136*j, 254, method, 19, ink, 600, "middle")
  y = 267
  for title, items in GROUPS:
    label(44, y+25, title, 20, "#1A6171", 700)
    y += 35
    for case, name in items:
      label(44, y+25, name, 18)
      for i, vehicle in enumerate(cr.PLANTS):
        for j, method in enumerate(ld.MODES):
          row = table[vehicle, method, case]
          if row["contact_s"]:
            fill, color, word = "#FADCD4", "#9B2918", f'碰 {float(row["impact_kph"]):.2f}'
          elif row["launch_s"]:
            fill, color, word = "#F8EAC8", "#664508", f'起 {float(row["launch_s"]):.2f}'
          else:
            fill, color, word = "#DDECF5", "#214C6A", "未起步"
          left = 250+420*i+136*j
          box(left, y, 131, 36, fill)
          label(left+65, y+25, word, 18, color, 600, "middle")
      y += 40
  label(44, 1092, "第 10 秒開始改變前車狀態或感測輸入。各次觀察到第 21.99 秒或首次接觸為止。", 18, muted)
  label(44, 1127, "未起步包含空路仍無法離開。結果只適用於這組合成訊號，沒有實測車主加裝的全速域 ACC。", 18, muted)
  return "\n".join([*svg, "</g></svg>", ""])


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("out", type=Path)
  args = parser.parse_args()
  chart = render(bound_report.read(args.out/"lead_departure.csv"))
  (args.out/"lead_matrix.svg").write_text(chart, encoding="utf-8")


if __name__ == "__main__":
  main()
