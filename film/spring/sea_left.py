"""左边那片开阔的水：灯杆两旁、几棵樱花树后面。不把它算进会动的海面，右边的海在闪，左边就是死的。

写 assets/spring/sea_left.png，里面四张范围叠在一起，每张占一位：
  16   春天底图上露出水的地方，一直到樱花树和灯杆的边
  32   原片里整支 14 秒都是水的地方，离晃着的树远一些
  64   所有会闪的光点；128 是其中整颗留着的。光点只在固定的位置上一明一灭，不会移动，所以哪颗留、哪颗不要在这里一次定好，碰到树和灯杆的不要
有 16 没有 32 的那一圈，sea.py 从旁边平着挪一段没有光点的、会动的水过来（Fill）。
另外写 work/spring/海_左均.png：整支叠在一起的平均，sea.py 用它对齐两处水的颜色。

用法：python -m film.spring.sea_left      几秒
"""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np
from film.common.files import ASSETS, SPRING, WORK

F = np.float32
Y0, Y1, X1, N = 740, 1060, 1440, 840
OUT = ASSETS / "spring/sea_left.png"
el = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)


def water(v):
    """像水的地方：青灰色的亮面，或者闪光。闪光外圈那道细边也算。"""
    p = cv2.GaussianBlur(v.astype(F), (0, 0), 1.0)
    b, g, r = p[..., 0], p[..., 1], p[..., 2]
    return (
        cv2.morphologyEx(
            (((b - r > 8) & (g - r > 10) & (p.max(2) > 150)) | ((p.min(2) > 200) & (r - g < 16))).astype(np.uint8),
            cv2.MORPH_CLOSE,
            el(3),
        )
        > 0
    )


WATER = [
    (1060, 40), (1070, 30), (1400, 30), (1400, 92), (1340, 92), (1312, 86), (1292, 76), (1276, 64), (1262, 59),
    (1246, 60), (1230, 62), (1215, 59), (1205, 55), (1195, 57), (1180, 66), (1165, 78), (1150, 88), (1132, 98),
    (1112, 122), (1095, 134), (1060, 110)
]  # 右边那两棵树中间和树顶上面：光点又大又亮，会被当成树，直接说明是水。离晃着的秋树至少十来个像素
OPEN = [
    (1165, 30), (1296, 30), (1296, 92), (1285, 85), (1275, 80), (1264, 81), (1258, 76), (1250, 74), (1240, 76),
    (1232, 79), (1226, 82), (1215, 78), (1209, 74), (1203, 70), (1200, 72), (1194, 77), (1185, 81), (1176, 88),
    (1165, 94)
]  # 春天底图上，右边那棵樱花树的树顶上面也是露着的水：那里画着一片淡淡的亮光，会被当成树。贴着树的那颗光点（1184,69）不动它


def count(a):
    """每个点有多少帧像水；所有帧叠在一起的平均。"""
    S, ts = a
    cv2.setNumThreads(1)
    o = np.load(Path(S) / "autumn/原片.npy", mmap_mode="r")
    n, u = 0, 0
    for t in ts:
        v = np.array(o[t][Y0:Y1, :X1])
        n = n + water(v).astype(np.uint16)
        u = u + v.astype(np.float64)
    return n, u


def land(w, few=3000):
    """不是水的大块（树、灯杆）。水面上单独的闪光、飞过的叶子也不像水，但是小，不算。"""
    n, lb, st, _ = cv2.connectedComponentsWithStats((~w).astype(np.uint8))
    return np.isin(lb, [i for i in range(1, n) if st[i, 4] > few]).astype(np.uint8)


def big(m, few, r):
    n, lb, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_OPEN, el(r)))
    return np.isin(lb, [i for i in range(1, n) if st[i, 4] > few]).astype(np.uint8)


def region(S, step=4):
    ts = list(range(0, N, step))
    with ProcessPoolExecutor(6) as ex:
        q = list(ex.map(count, [(S, ts[i::6]) for i in range(6)]))
        often, mean = sum(a for a, _ in q) / len(ts), (sum(b for _, b in q) / len(ts)).astype(F)
    B = cv2.imdecode(np.fromfile(ASSETS / "spring/scene_empty.png", np.uint8), 1)[Y0:Y1, :X1]
    b = land(water(B))
    old = np.load(Path(S) / "to_winter/海.npy")[Y0:Y1, :X1] > 0
    x = np.arange(X1)
    ok = old.any(0) & (old.argmax(0) < 30)
    top = np.interp(x, x[ok], old.argmax(0)[ok])
    down = (np.arange(Y1 - Y0)[:, None] >= np.floor(top[None])).astype(np.uint8)  # 海平线和前两段一样
    src = big((1 - cv2.dilate(land(often > 0.98), el(14))) * down, 4000, 10)
    keep = cv2.erode(old.astype(np.uint8), el(3))
    keep[:, :1000] = 0
    keep[120:] = 0
    keep[40:, 1145:1400] = 0
    src |= keep
    cv2.fillPoly(src, [np.int32(WATER)], 1)
    src[:, :46] = 0
    see = (1 - cv2.dilate(b, el(2))) * down
    see[:, :40] *= old[:, :40]
    near = cv2.dilate(src, el(60))
    see = big(see * near, 1500, 5)
    at = np.zeros_like(see)
    cv2.fillPoly(at, [np.int32(OPEN)], 1)
    cv2.ellipse(
        at, (1184, 69), (15, 13), 0, 0, 360, 0, -1
    )  # 粉色小树上面那一条在秋冬两段里就在动，留着。最左边挂着几片黄叶，让开。露出水的地方只要挨着会动的水的；树缝里的小块不要
    n, lb, st, _ = cv2.connectedComponentsWithStats(((B.min(2) > 188) & (b == 0)).astype(np.uint8))
    cut = [i for i in np.unique(lb[(cv2.dilate(1 - see, el(2)) > 0) & (lb > 0)]) if st[i, 4] < 5000]
    see = (
        see * (1 - cv2.dilate(np.isin(lb, cut).astype(np.uint8), el(4))) | at
    )  # 底图上贴着树和灯杆的光点整颗留着，不切开
    return see, src, *spots(), mean


DOTS = [
    (306, 35, 9), (340, 191, 10), (360, 201, 10), (392, 116, 10), (416, 117, 11), (428, 117, 10), (416, 201, 11),
    (424, 190, 10), (478, 144, 11), (569, 64, 10), (597, 74, 10), (605, 143, 11), (711, 142, 10), (721, 51, 11),
    (740, 150, 12), (743, 141, 11), (750, 67, 11), (765, 69, 10), (806, 52, 12), (820, 53, 10), (826, 73, 10),
    (836, 40, 10), (845, 55, 10), (870, 72, 12), (885, 38, 10), (904, 56, 11), (936, 77, 9), (954, 57, 10),
    (982, 62, 13), (1004, 74, 14), (1069, 54, 10), (1098, 76, 11), (1118, 68, 11), (1136, 81, 11), (1143, 52, 11),
    (1157, 69, 12), (1282, 56, 12), (1302, 58, 14), (1326, 60, 14), (1341, 51, 11), (1351, 73, 14), (1380, 55, 13),
    (1378, 70, 10), (1403, 51, 11), (1395, 76, 14), (1426, 72, 16), (1439, 77, 14)
]  # 会闪的光点：圆心（y 从 740 算起）和半径，从整支的平均图上量的
GONE = [
    (73, 115, 12), (527, 191, 10), (631, 65, 12), (674, 142, 14), (771, 150, 12), (776, 140, 10), (792, 148, 11),
    (1079, 151, 13), (1185, 68, 12), (1223, 56, 11), (1229, 67, 11), (1254, 66, 11)
]
# 水面上一条淡淡的横光，不是一颗一颗的，别从这里借水，会借成半截亮片。
# DOTS、GONE 里碰到树、灯杆的，还有后面会晃进秋天的树的，不要；底图上画着的那几颗留着
BAND = (1062, 69, 66, 11)


def spots():
    a, b = np.zeros((Y1 - Y0, X1), np.uint8), np.zeros((Y1 - Y0, X1), np.uint8)
    [cv2.circle(a, (x, y), r, 1, -1) for x, y, r in DOTS + GONE]
    [cv2.circle(b, (x, y), r, 1, -1) for x, y, r in DOTS]
    [cv2.ellipse(v, BAND[:2], BAND[2:], 0, 0, 360, 1, -1) for v in (a, b)]
    return a, b


if __name__ == "__main__":
    see, src, dot, whole, mean = region(WORK)
    print(
        "露出水的",
        int(see.sum()),
        "其中原片一直是水的",
        int((see * src).sum()),
        "光点",
        len(DOTS) + len(GONE),
        "留",
        len(DOTS),
    )
    cv2.imencode(".png", np.clip(np.rint(mean), 0, 255).astype(np.uint8))[1].tofile(str(SPRING / "海_左均.png"))
    cv2.imencode(".png", see * 16 + src * 32 + dot * 64 + whole * 128)[1].tofile(str(OUT))
