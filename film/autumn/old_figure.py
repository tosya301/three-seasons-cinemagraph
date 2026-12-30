"""原片第 0 帧里的人物，按同样的分层切开。

两个用处：知道每一帧要擦掉哪里；推算没有落叶时她长什么样，好把飞过她身前的叶子单独取出来。

先准备 work/autumn/抠图_原.png：原片人物区（第 0 帧 x 400–1004、y 480–1084 那一块）的粗抠图，黑白、正方形，哪种抠图工具都行。

用法：python -m film.autumn.old_figure      写 work/autumn/旧人物.npz
"""

import cv2, numpy as np
from film.autumn import layers as FC
from film.common.files import ASSETS, AUTUMN, figure, read

S = AUTUMN
N = 2048
# 旧人物的轮廓，坐标按 2048 宽：左边头发、右边头发、外套左下摆、扣绳
TOPL = [
    (884.6, 586), (884.2, 594), (886.5, 599), (888.4, 604), (889, 612), (890.6, 626), (890, 645), (888.6, 665),
    (888.3, 690), (889.5, 708), (891.5, 719), (893.5, 727)
]
HR = [
    (1466, 890), (1459, 925), (1457, 950), (1457, 984), (1442, 1016), (1419, 1050), (1409, 1058), (1427, 1095),
    (1458, 1138), (1481, 1184), (1500, 1222), (1520, 1253), (1536, 1280), (1554, 1315), (1573, 1361), (1580, 1384),
    (1580, 1400), (1579.3, 1408), (1581, 1420), (1575, 1442), (1720, 1442), (1760, 1280), (1640, 1080), (1500, 880)
]
FLAP = [
    (885, 905), (958, 925), (939, 985), (897, 1090), (844, 1215), (792, 1366), (832, 1440), (872, 1470), (804, 1637),
    (700, 1612), (655, 1608), (610, 1632), (480, 1628), (436, 1700), (415, 1700), (425, 1600), (455, 1545),
    (500, 1500), (530, 1440), (530, 1360), (600, 1345), (646, 1340), (656, 1300), (676, 1262), (692, 1226),
    (697, 1217), (706, 1203), (718, 1192), (730, 1176), (732, 1159), (733, 1143), (726, 1131), (750, 1117),
    (760, 1108), (774, 1092), (789, 1072), (803, 1042), (816, 1009), (827, 990), (845, 962), (877, 956), (881, 949),
    (885, 930), (883, 913)
]
TOGGLE = [(750, 1121.5), (744, 1127.5), (739.5, 1134), (734, 1143)]


def poly(*ps):
    m = np.zeros((N, N), np.uint8)
    for p in ps:
        cv2.fillPoly(m, [np.int32(np.array(p, float) * 16)], 1, 0, 4)
    return m > 0


el = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
o2 = np.load(S / "原片.npy", mmap_mode="r")
f0 = np.ascontiguousarray(o2[0][960:2168, 800:2008])
big = cv2.resize(f0, (N, N), interpolation=cv2.INTER_CUBIC).astype(np.float32)
cut = cv2.resize(read(S / "抠图_原.png", 0), (N, N)) > 110
cut &= ~poly([(1466, 768), (1700, 768), (1700, 890), (1520, 890), (1503, 858), (1488, 830)])
new = np.zeros((N, N), bool)
new |= cv2.resize(read(ASSETS / "autumn/mask.png", 0), (N, N)) > 90
hl = poly(TOPL + FC.SIDE + TOGGLE + FC.SIDE2)
hr = poly(HR)
front0 = cv2.erode((cut & ~hl & ~hr).astype(np.uint8), el(16)) > 0
hair = np.zeros((N, N), bool)
plate = np.zeros((N, N, 3), np.float32)
pv = np.zeros((N, N), bool)
for n, zone in (
    ("左", cv2.dilate(hl.astype(np.uint8), el(30)) > 0),
    ("右", cv2.dilate(hr.astype(np.uint8), el(24)) > 0),
):
    z = np.load(S / f"两侧背景_{n}.npz")
    x0, y0, x1, y1 = z["box"]
    p = np.zeros((604, 604, 3), np.float32)
    v = np.zeros((604, 604), np.uint8)
    p[max(0, y0 - 480) : y1 - 480, x0 - 400 : x1 - 400] = z["p"][max(0, 480 - y0) :, :, ::-1]
    v[max(0, y0 - 480) : y1 - 480, x0 - 400 : x1 - 400] = 1
    pb = cv2.resize(p, (N, N), interpolation=cv2.INTER_CUBIC)
    vb = cv2.resize(v, (N, N), interpolation=cv2.INTER_NEAREST) > 0
    e = np.abs(cv2.GaussianBlur(big, (0, 0), 1.5) - pb).max(2)
    hair |= zone & vb & (cv2.morphologyEx((e > 24).astype(np.uint8), cv2.MORPH_OPEN, el(2)) > 0)
    plate = np.where((vb & zone)[..., None], pb, plate)
    pv |= vb & (np.mgrid[0:N, 0:N][0] < (1270 if n == "左" else 1500)) & ~front0
n, lb = cv2.connectedComponents(hair.astype(np.uint8))
sz = np.bincount(lb.ravel())
sz[0] = 0
hair = sz[lb] > 9000
arc = np.zeros((N, N), np.uint8)
cv2.polylines(
    arc, [np.int32([(1120, 300), (1060, 302), (1005, 306), (955, 317), (908, 341), (872, 370), (850, 389)])], False,
    1, 22
)
new_side = new & (hl | hr)
low = new & (np.mgrid[0:N, 0:N][0] > 900) & ~hl & ~hr  # 肩以下新旧轮廓一样
fig = cut & ~hl & ~hr | low
ah = (arc > 0) & ~cut
bow = (
    poly([(1340, 455), (1360, 455), (1445, 545), (1440, 575), (1412, 618), (1448, 690), (1425, 712), (1392, 760), (1350, 760)])& cut
)
fl = poly(FLAP) & ~hl
cy = poly(FC.CUT + FC.LOWEDGE)
hh = hair | new_side
sk = poly(FC.SILK)
L = {
    "左上": hh & hl & ~cy,
    "左下": hh & hl & cy,
    "右": hh & hr & ~sk,
    "丝": hh & hr & sk,
    "主体_旧": fig & ~fl & ~bow,
    "衣摆": fig & fl,
    "呆毛": ah,
    "蝴蝶结": bow,
}
out = {}
T = lambda m: cv2.resize(
    np.pad(m.astype(np.float32), ((0, 128), (0, 0)), mode="edge"), (1208, 1284), interpolation=cv2.INTER_AREA
)  # 2 倍尺寸，下边多留一截
tex = np.pad(f0, ((0, 76), (0, 0), (0, 0)), mode="edge")
nl = {n: figure("秋", n)[n][..., 3] for n in ("左上", "左下", "右", "丝")}
for n, m in L.items():
    g = 5.5 if n in ("左上", "左下", "右", "丝") else 9 if n in ("呆毛", "蝴蝶结") else 5
    grow = cv2.dilate(m.astype(np.uint8), el(int(g * 1.7))) > 0
    q = np.rint(T(grow) * 255).astype(np.uint8)
    out[n + "_擦"] = (
        np.maximum(q, cv2.dilate(cv2.resize(nl[n], (1208, 1288), interpolation=cv2.INTER_AREA)[:1284], el(4)))
        if n in nl
        else q
    )
    core = cv2.erode(m.astype(np.uint8), el(2)) > 0
    out[n + "_实"] = np.rint(T(core) * 255).astype(np.uint8)
m = np.zeros((N, N), np.uint8)
cv2.polylines(m, [np.int32([(396, 890), (400, 903), (407, 927), (422, 958), (450, 986), (485, 1002)])], False, 1, 18)
cv2.circle(m, (400, 893), 26, 1, -1)
out["左上_擦"] = np.maximum(out["左上_擦"], np.rint(T(m) * 255).astype(np.uint8))
eyes = (
    T(poly([(972, 572), (1046, 566), (1050, 632), (974, 632)], [(1108, 566), (1206, 566), (1206, 634), (1108, 634)], [(1062, 686), (1118, 686), (1118, 712), (1062, 712)]))> 0.5
)
hsv = tex.astype(int)
skin = (hsv[..., 2] > 205) & (hsv[..., 2] - hsv[..., 0] > 70) & (hsv[..., 2] - hsv[..., 0] < 125)
good = (skin & (cv2.dilate(eyes.astype(np.uint8), el(12)) > 0)).astype(np.float32)
fillc = (
    cv2.GaussianBlur(tex * good[..., None], (0, 0), 9)
    / np.maximum(cv2.GaussianBlur(good, (0, 0), 9), 1e-4)[..., None]
)
tex = np.where(eyes[..., None], fillc, tex).astype(np.uint8)  # 预测画面里不要眼睛和嘴，免得眨眼被当成叶子
out["图"] = tex
J = np.load(S / "空背景.npy")[960:2168, 800:2008].copy()
z = J[560:790, 200:420]
lum = z.max(2).astype(np.float32)
bad = cv2.dilate((lum - cv2.medianBlur(z, 61).max(2) > 14).astype(np.uint8), el(4))
J[560:790, 200:420] = cv2.inpaint(z, bad, 5, cv2.INPAINT_TELEA)  # 背景里残留的两小块旧发梢
out["景"] = np.pad(J, ((0, 76), (0, 0), (0, 0)), mode="edge")
out["景有"] = (T(pv) > 0.5).astype(np.uint8)
np.savez(S / "旧人物.npz", **out)  # 不动的背景由 plate.py 补
