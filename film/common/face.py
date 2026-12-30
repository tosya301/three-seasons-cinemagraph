"""眼睛和嘴。在贴图上画好，再跟着头一起变形。眼珠的拆层和转动在 pupils.py。

闭眼：眼皮合到下沿，只留一道浅浅的睫毛，不画眼皮线。抬眼：上睫毛往上抬一点，眼珠自己往上看。
嘴：小小的 o；笑是把画上那一笔的嘴角轻轻提起来，不另画嘴形。坐标是 u（人物区放大到 2048 宽）。
"""

import cv2, numpy as np
from film.common.pupils import Ball, lift
from film.common.files import ASSETS, read

N = 2416
KT = N / 2048
M = 3
TX0, TY0, TX1, TY1 = 1104, 632, 1460, 860
Q = KT * M
CUT = (1840, 1040)  # face.png 是从生图上裁下来的脸，左上角在原图的这个位置


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


SHAPE = (TY1 - TY0) * M, (TX1 - TX0) * M


def pts(p):
    return np.int32(np.rint((np.array(p, float) * Q - [TX0 * M, TY0 * M]) * 16))


def fill(*ps, soft=0):
    m = np.zeros(SHAPE, np.uint8)
    for p in ps:
        cv2.fillPoly(m, [pts(p)], 255, cv2.LINE_AA, 4)
    m = m.astype(np.float32) / 255
    return cv2.GaussianBlur(m, (0, 0), soft * Q) if soft else m


HAIR = [
    [(900, 500), (968, 554), (969, 578), (972, 592.5), (975, 612), (980.5, 628), (994.5, 645), (1000, 760), (900, 760)],
    [(900, 500), (985, 500), (985, 540), (985.5, 551), (982, 561), (979.5, 576), (978.8, 581), (978, 594), (974, 590), (971, 583), (966, 560)],
    [(985.5, 500), (985.5, 550), (988, 556), (991, 570), (994.5, 577.5), (998, 579), (1001, 576), (1003.5, 578.5), (1008, 580), (1006.5, 571), (1003.5, 562.5), (1002.5, 500)],
    [(1015, 500), (1017, 554), (1020, 569), (1022.5, 576), (1027, 584.5), (1030, 587.5), (1031.5, 585), (1035, 590.5), (1038, 594.5), (1041, 590), (1044, 588), (1048, 579), (1051, 561.5), (1053, 562.5), (1052, 576), (1050, 590), (1048, 595), (1060, 590), (1100, 560), (1100, 500)],
    [(1199.8, 500), (1200.2, 581), (1199, 594), (1196, 612), (1191, 627.5), (1183, 644), (1170, 680), (1260, 680), (1260, 500)]
]
ZONE = [
    [(969, 578), (985, 566), (1046, 566), (1046, 612), (1040, 628), (1004, 628), (985, 618), (972, 607)],
    [(1115, 594), (1121, 574), (1140, 568), (1154, 557), (1174, 557), (1180, 568), (1205, 570), (1213, 588), (1204, 612), (1192, 622), (1178, 628), (1145, 628), (1128, 618), (1120, 602)]
]
CREASE = [
    [(1002, 558), (1024, 558), (1024, 571), (1002, 569)],
    [(1118, 556), (1160, 554), (1160, 565), (1140, 569), (1120, 574)],
]
BALL = [
    [(980, 592), (985, 584), (1000, 578), (1022, 578), (1036, 590), (1040, 602), (1038, 616), (1033, 623), (1018, 626), (1008, 625), (996, 619), (986, 608)],
    [(1124, 592), (1132, 582), (1150, 577), (1175, 578), (1193, 587), (1197, 595), (1193, 608), (1184, 618), (1172, 624), (1146, 624), (1132, 614), (1125, 602)]
]
# 睫毛中线：睁开、闭上
LASH = [
    ([(979, 588), (985, 579), (995, 575.5), (1008, 575), (1020, 577), (1031, 584), (1038, 592)], [(979, 602.5), (986, 607.6), (996, 611.6), (1008, 613.4), (1020, 612.8), (1031, 610), (1040.5, 605.5)]),
    ([(1120, 588), (1133, 578), (1148, 574), (1162, 573), (1178, 576), (1190, 581), (1200, 588)], [(1121, 605.5), (1131, 610.4), (1143, 613.2), (1156, 613.6), (1170, 611), (1184, 605.6), (1199, 597)])
]
# 闭眼时眼睛边上的几缕头发：睁眼时被睫毛压着、透着，合上以后把边线和发梢补完整。每缕：发色填在哪儿、描哪几条边（x、y、粗细，在原画上量的）
LOCKS = [
    ([(969, 560), (982.5, 556), (981, 566), (979.4, 578), (978.8, 588), (978.4, 597), (974.6, 591), (971.2, 584), (969, 575)], [[(984.4, 548, 3), (982.9, 554, 3), (981.5, 562, 2.9), (980, 570, 2.5), (979.3, 579, 2.3), (978.9, 588, 1.6), (978.3, 597.4, 0.4)], [(970.6, 583, 0.6), (974, 590.4, 1.2), (978.3, 597.4, 0.4)]]),
    ([(962, 582), (966.6, 582), (967.6, 590), (962, 590)], []),
    ([(988.6, 557), (1003.4, 557), (1004.4, 566), (1006.4, 576), (1008.4, 585), (1009, 592.6), (1002.4, 586.6), (997, 579.6), (993, 572), (990.6, 565)], [[(986.6, 549, 3), (988, 554, 3.1), (989.5, 562, 2.8), (991.9, 570, 2.4), (995.4, 577.6, 2.1), (1001, 585.6, 1.6), (1009, 592.8, 0.4)], [(1003.2, 549, 2.3), (1003.5, 557, 2.2), (1004.2, 564, 2), (1005.5, 570, 1.9), (1007.3, 577, 1.8), (1008.8, 585, 1.4), (1009, 592.8, 0.4)]]),
    ([(1020, 562), (1049, 566), (1047.4, 577), (1044.4, 586), (1041.6, 598), (1035, 593), (1030, 588), (1025.4, 581), (1022, 572)], [[(1017.8, 550, 2.8), (1019, 558, 2.8), (1020.6, 566, 2.7), (1022.4, 574, 2.5), (1025.4, 582, 2.2), (1030, 588.6, 1.7), (1035.4, 594, 1.2), (1041.4, 598.4, 0.4)], [(1050.8, 566, 2), (1049.2, 573, 2.2), (1047.6, 578, 2.4), (1046.2, 582, 2.2), (1044.2, 586.6, 1.8), (1042.4, 592.6, 1.2), (1041.4, 598.4, 0.4)]]),
    ([(1201, 574), (1211.2, 574), (1210.2, 582), (1209.4, 588), (1207.8, 594), (1206.4, 600), (1197.6, 602), (1199.4, 592)], [[(1201.7, 556, 2.4), (1201.2, 570, 2.4), (1200.4, 582, 2.4), (1199.2, 592, 2.4), (1197.5, 602, 2.4), (1195.2, 612, 2.4), (1191.9, 624, 2.4), (1189, 633, 2.4)]])
]
# 这里露着睁眼时的红睫毛，合上以后是皮肤
GONE = [(971.6, 585), (976, 592), (979, 599), (979, 606), (974.6, 605), (972.6, 597)]


def spline(p, n=70):
    p = np.array(p, float)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    s /= s[-1]
    from scipy.interpolate import CubicSpline

    return CubicSpline(s, p)(np.linspace(0, 1, n))


def stroke(p, soft=0, grow=0):
    """一笔有粗有细的线。"""
    p = np.array(p, float)
    c = spline(p, 60)
    np.r_[0, np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))]
    d = np.gradient(c[:, :2], axis=0)
    n = np.stack([-d[:, 1], d[:, 0]], 1) / np.hypot(*d.T)[:, None]
    w = np.maximum(c[:, 2:3], 0.25) / 2 + grow
    return fill(np.r_[c[:, :2] - n * w, (c[:, :2] + n * w)[::-1]], soft=soft)


MOUTH = (1083.5, 693.5)
# 平时嘴上那两小撇：x、中线高度、粗细，在原画上量的
LIPS = [
    (1059.2, 692, 0.8), (1062, 693.7, 3), (1065, 694.4, 2.6), (1068, 695.3, 1.8), (1072, 696.2, 0.4),
    (1077, 696.8, 0), (1082, 696.9, 0.1), (1086, 696.7, 1.1), (1089, 696.3, 1.6), (1095, 695.2, 2.2),
    (1101, 693.3, 3), (1104, 692, 3.2), (1107.4, 690.8, 0.8)
]
SMILE = (1.6, 0.7, 0.045)  # 笑的幅度：嘴角提多少、中间沉多少、拉宽多少


class Face:
    def __init__(s):
        g = read(ASSETS / "autumn/face.png")
        r = 4096 / N / M
        A = np.float32([[r, 0, (TX0 * M + 0.5) * r - 0.5 - CUT[0]], [0, r, (TY0 * M + 0.5) * r - 0.5 - CUT[1]]])
        s.o = cv2.warpAffine(g, A, SHAPE[::-1], flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP).astype(np.float32)
        s.hair = fill(*HAIR)
        mx, my = MOUTH
        s.mbox = [(mx - 34, my - 9), (mx + 34, my - 9), (mx + 34, my + 10), (mx - 34, my + 10)]
        z = fill(*ZONE, *CREASE, s.mbox)
        lab = cv2.cvtColor(np.clip(s.o, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(int)
        skin = (
            (cv2.dilate((z > 0.02).astype(np.uint8), np.ones((9, 9))) == 0)
            & (cv2.dilate(s.hair, np.ones((13, 13))) < 0.02)
            & (lab[..., 0] > 185)
            & (lab[..., 1] > 134)
            & (lab[..., 2] > 146)
            & (lab[..., 2] < 172)
        )
        w = skin.astype(np.float32)
        num = den = 0
        for sg in (7, 18, 60):
            b = lambda v: cv2.GaussianBlur(v, (0, 0), sg * Q / 2)
            num = num + b(s.o * w[..., None]) * [1, 0.02, 0.0004][(7, 18, 60).index(sg)]
            den = den + b(w) * [1, 0.02, 0.0004][(7, 18, 60).index(sg)]
        s.skin = (num / np.maximum(den, 1e-9)[..., None]).astype(np.float32)
        s.zone = [fill(z, soft=1.1) for z in ZONE]
        s.crease = [fill(z, soft=1.5) for z in CREASE]
        s.ball = [fill(z, soft=0.35) for z in BALL]
        s.mz = fill(s.mbox, soft=1.6)
        s.smile = SMILE
        hp = (np.abs(s.o - np.float32([111, 126, 152])).max(-1) < 11).astype(np.float32)
        num = den = 0
        for sg, a in ((6, 1), (18, 0.02), (60, 0.0004)):
            b = lambda v: cv2.GaussianBlur(v, (0, 0), sg * Q / 2)
            num = num + b(s.o * hp[..., None]) * a
            den = den + b(hp) * a
        base = num / np.maximum(den, 1e-9)[..., None]
        s.lk, la = base.astype(np.float32), np.zeros(SHAPE, np.float32)
        for poly, lines in LOCKS:
            la = np.maximum(la, fill(poly, soft=0.3))
            for q in lines:
                m = stroke(q)
                s.lk = s.lk + (np.float32([22, 28, 54]) - s.lk) * m[..., None]
                la = np.maximum(la, m)
        s.la = la
        s.shut = s.hair * (1 - fill(GONE, soft=0.4))
        s.X, s.Y = np.meshgrid((np.arange(SHAPE[1]) + 0.5 + TX0 * M) / Q, (np.arange(SHAPE[0]) + 0.5 + TY0 * M) / Q)
        s.X, s.Y = s.X.astype(np.float32), s.Y.astype(np.float32)
        s.eye = [Ball(s.o, s.hair, i, fill, stroke, Q, s.Y) for i in (0, 1)]
        s.base = s.o
        for e in s.eye:
            s.base = e.clean(s.base, stroke)

    def look(s, gx, gy, w):
        """睁着眼的画面：眼珠挪 (gx, gy)，上睫毛抬 w。刘海还没盖上去。"""
        im = s.base
        L = lambda a, b, m: a + (b - a) * m[..., None]
        if w > 0:
            dy = np.zeros(SHAPE, np.float32)
            for i in (0, 1):
                p = spline(LASH[i][0])
                yl = np.interp(s.X, p[:, 0], p[:, 1])
                dy += w * lift(i, s.X) * smooth(yl - 26, yl - 6, s.Y) * (1 - smooth(yl + 10, yl + 22, s.Y))
            im = cv2.remap(
                im,
                (s.X * Q - TX0 * M - 0.5).astype(np.float32),
                ((s.Y + dy) * Q - TY0 * M - 0.5).astype(np.float32),
                cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
        for e in s.eye:
            im = L(L(im, e.draw(gx, gy), e.open(w, gx)), e.lowc, e.low)
        return im

    def draw(s, c=0.0, w=0.0, o=0.0, sm=0.0, gx=0.0, gy=0.0):
        """c 闭眼，w 抬眼，o 嘴张成小圆，sm 笑，(gx, gy) 眼珠往哪边看（u）。"""
        L = lambda a, b, m: a + (b - a) * m[..., None]
        eyes = s.look(gx, gy, w)
        im = was = L(eyes, s.o, s.hair)
        if c > 0:
            im = eyes
            for i in (0, 1):
                a, b = (spline(q) for q in LASH[i])
                a[:, 1] -= w * lift(i, a[:, 0])
                e = c
                p = a + (b - a) * e
                yl = np.interp(s.X, p[:, 0], p[:, 1])
                im = L(im, s.skin, s.zone[i])
                im = L(im, s.skin, s.crease[i] * smooth(0.1, 0.6, c))
                see = (
                    np.maximum(s.ball[i], s.eye[i].open(w, gx))
                    * np.clip((s.Y - yl) * Q / 2 + 0.5, 0, 1)
                    * (1 - smooth(0.86, 1, c))
                )
                im = L(im, eyes, see)
                u = np.linspace(0, 1, len(p)) if i else np.linspace(1, 0, len(p))
                th = (1 - e) * np.interp(u, [0, 0.12, 0.4, 0.7, 1], [2, 7, 12, 12, 9]) + e * np.interp(
                    u, [0, 0.1, 0.35, 0.7, 0.92, 1], [1.2, 3.4, 6.0, 6.6, 4.6, 1.4]
                )
                n = np.gradient(p, axis=0)
                n = np.stack([-n[:, 1], n[:, 0]], 1) / np.hypot(*n.T)[:, None]
                m = fill(np.r_[p - n * th[:, None] * 0.5, (p + n * th[:, None] * 0.5)[::-1]])
                f = np.clip((s.X - p[0, 0]) / (p[-1, 0] - p[0, 0]), 0, 1)
                inner = 1 - smooth(0.02, 0.34, f) if i else smooth(0.7, 0.98, f) * 0.6
                im = L(
                    im,
                    np.float32([18, 14, 24])
                    + (np.float32([34, 44, 104]) - np.float32([18, 14, 24])) * inner[..., None],
                    m,
                )
            im = L(L(im, s.o, s.shut), s.lk, s.la)
            if c < 0.3:
                im = was + (im - was) * float(smooth(0, 0.3, c))
        mx, my = MOUTH
        if o > 0:
            im = L(im, L(s.o, s.skin, s.mz * smooth(0, 0.25, o)), s.mz)
        if sm > 0:  # 笑：还是原画那一笔，嘴角提一点、中间沉一点、稍微拉宽
            f = np.clip((s.X - mx) / 24, -1.35, 1.35)
            w = s.mz * sm
            dx = (s.X - mx) * (1 - 1 / (1 + s.smile[2])) * w
            dy = (s.smile[0] * f * f - s.smile[1] * np.clip(1 - f * f, 0, 1)) * w
            im = cv2.remap(
                im,
                ((s.X - dx) * Q - TX0 * M - 0.5).astype(np.float32),
                ((s.Y + dy) * Q - TY0 * M - 0.5).astype(np.float32),
                cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
        if o > 0:
            rx, ry = 10.2 * o**0.6, 10.4 * o
            d = np.sqrt(((s.X - mx - 1) / rx) ** 2 + ((s.Y - my - 1.5) / ry) ** 2)
            a = np.clip((1 - d) * rx * Q / 1.6 + 0.5, 0, 1)
            core = np.clip((0.80 - d) * rx * Q / 2.5 + 0.5, 0, 1)
            ton = (
                np.clip(
                    (0.62 - np.sqrt(((s.X - mx - 1) / rx) ** 2 + ((s.Y - my - 1.5 - ry * 0.62) / (ry * 0.9)) ** 2))
                    * rx
                    * Q
                    / 3
                    + 0.5,
                    0,
                    1,
                )
                * core
            )
            col = L(
                np.full(SHAPE + (3,), 1, np.float32) * np.float32([28, 30, 82]),
                np.full(SHAPE + (3,), 1, np.float32) * np.float32([52, 58, 128]),
                core,
            )
            col = L(col, np.full(SHAPE + (3,), 1, np.float32) * np.float32([104, 112, 198]), ton)
            im = L(im, col, a)
        return np.clip(np.rint(cv2.resize(im, (TX1 - TX0, TY1 - TY0), interpolation=cv2.INTER_AREA)), 0, 255).astype(
            np.uint8
        )
