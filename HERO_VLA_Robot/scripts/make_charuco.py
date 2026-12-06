"""ChArUco 보정 보드 인쇄용 PDF 생성 (A4 가로, 100% 크기로 인쇄).
보드 사양은 calib/charuco_board.json에 함께 저장해서, 보정 스크립트가 같은 값을 읽게 한다.
"""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent.parent / "calib"
DPI = 600
MM = DPI / 25.4                       # px per mm

SPEC = dict(
    dictionary="DICT_5X5_100",
    squares_x=7, squares_y=5,         # 가로 7칸, 세로 5칸
    square_mm=35.0, marker_mm=26.0,
    paper="A4 landscape", dpi=DPI,
)

page_w, page_h = round(297 * MM), round(210 * MM)
board_w_mm = SPEC["squares_x"] * SPEC["square_mm"]   # 245
board_h_mm = SPEC["squares_y"] * SPEC["square_mm"]   # 175

aruco = cv2.aruco
board = aruco.CharucoBoard(
    (SPEC["squares_x"], SPEC["squares_y"]),
    SPEC["square_mm"] / 1000, SPEC["marker_mm"] / 1000,
    aruco.getPredefinedDictionary(getattr(aruco, SPEC["dictionary"])),
)
bw, bh = round(board_w_mm * MM), round(board_h_mm * MM)
img = board.generateImage((bw, bh), marginSize=0, borderBits=1)

page = Image.new("L", (page_w, page_h), 255)
x0 = (page_w - bw) // 2
y0 = round(8 * MM)
page.paste(Image.fromarray(img), (x0, y0))

# 인쇄 배율 확인용 100 mm 눈금자
d = ImageDraw.Draw(page)
ry = y0 + bh + round(9 * MM)
rx0 = x0
d.line([(rx0, ry), (rx0 + round(100 * MM), ry)], fill=0, width=6)
for i in range(11):
    x = rx0 + round(i * 10 * MM)
    d.line([(x, ry - round((3 if i % 5 else 5) * MM)), (x, ry)], fill=0, width=6)
try:
    font = ImageFont.truetype("DejaVuSans.ttf", round(3.2 * MM))
except OSError:
    font = ImageFont.load_default()
d.text((rx0 + round(104 * MM), ry - round(4 * MM)),
       "100 mm  (check after printing: print at 100% / Actual size)", fill=0, font=font)
d.text((rx0, ry + round(3 * MM)),
       f"ChArUco {SPEC['dictionary']}  {SPEC['squares_x']}x{SPEC['squares_y']}  "
       f"square {SPEC['square_mm']:.0f} mm  marker {SPEC['marker_mm']:.0f} mm  "
       "- measure one square and write the real value here: ______ mm",
       fill=0, font=font)

# 보드 좌표계 표시: 원점 = 패턴 왼쪽 위 바깥 모서리, X = 위쪽 가장자리를 따라 오른쪽, Y = 왼쪽 가장자리를 따라 아래
try:
    big = ImageFont.truetype("DejaVuSans-Bold.ttf", round(4.5 * MM))
except OSError:
    big = font
ox, oy = x0, y0
r = round(1.6 * MM)
d.ellipse([ox - r, oy - r, ox + r, oy + r], fill=0)
d.text((ox - round(24 * MM), oy - round(6.5 * MM)), "ORIGIN", fill=0, font=big)
ay = oy - round(4 * MM)                      # X 화살표 (위 여백)
ax0, ax1 = ox + round(20 * MM), ox + round(80 * MM)
d.line([(ax0, ay), (ax1, ay)], fill=0, width=10)
d.polygon([(ax1 + round(4 * MM), ay), (ax1, ay - round(2 * MM)), (ax1, ay + round(2 * MM))], fill=0)
d.text((ax1 + round(6 * MM), ay - round(2.8 * MM)), "X", fill=0, font=big)
axx = ox - round(6 * MM)                     # Y 화살표 (왼쪽 여백)
ay0, ay1 = oy + round(20 * MM), oy + round(80 * MM)
d.line([(axx, ay0), (axx, ay1)], fill=0, width=10)
d.polygon([(axx, ay1 + round(4 * MM)), (axx - round(2 * MM), ay1), (axx + round(2 * MM), ay1)], fill=0)
d.text((axx - round(2 * MM), ay1 + round(5 * MM)), "Y", fill=0, font=big)

OUT.mkdir(exist_ok=True)
page.convert("RGB").save(OUT / "charuco_A4.pdf", resolution=DPI)
page.resize((page_w // 6, page_h // 6)).save(OUT / "charuco_A4_preview.png")
(OUT / "charuco_board.json").write_text(json.dumps(SPEC, indent=2))
print("saved", OUT / "charuco_A4.pdf")
