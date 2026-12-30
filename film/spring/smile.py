"""笑：在她原来那张脸上改，不另画嘴形。

嘴    还是画上那两小撇，嘴角提起来、中间沉下去、拉宽一点；张嘴的那种，上沿仍然是这一笔，下面开一道小月牙
眼睛  眯起来时眼皮弯成浅浅的弧（往上拱），线的粗细、颜色和眨眼时同一套；弧度压平，不画小睫毛。睁着笑时下眼皮往上托一点
脸颊  淡淡的一块红，只染在皮肤上
坐标是 u（2048 宽），见 common/face.py。
"""

import cv2, numpy as np
from film.common.face import Face, LASH, LIPS, MOUTH, TX0, TY0, TX1, TY1, SHAPE, fill, spline, stroke, smooth

F = np.float32
col = lambda b, g, r: np.ones(SHAPE + (3,), F) * F([b, g, r])
ARC = [
    [(980.5, 609.5), (989, 602.6), (1000, 598.2), (1011, 597), (1022, 598.4), (1032, 602.4), (1040.5, 609)],
    [(1121.5, 608.4), (1131, 601.6), (1143, 597.2), (1157, 595.6), (1171, 596.6), (1185, 600), (1198, 605.6)],
]  # 眯眼笑时两只眼睛的弧线
LOW = [
    [(980, 608), (988, 614.6), (998, 619), (1012, 620.6), (1026, 619.4), (1036, 614.6), (1040, 609)],
    [(1124, 606), (1130, 612), (1143, 617.8), (1160, 619.8), (1174, 618.8), (1181, 616.4), (1185.4, 611)],
]  # 睁着笑：下眼皮托到哪里（原画的眼珠底在 622 上下）
UNDER = [
    [(1008.4, 619.8, 0.5), (1012, 620.6, 1.7), (1019, 620.6, 2.3), (1026, 619.4, 2.2), (1031.6, 617.2, 1.7), (1035.6, 614.4, 0.5)],
    [(1144.6, 618, 0.5), (1149, 619.2, 1.8), (1156, 619.8, 2.3), (1164, 619.7, 2.3), (1172, 619, 1.8), (1178.6, 617.2, 0.5)]
]  # 只在眼珠底下描一笔，和原画一样，不描满整只眼睛
CHEEK = [(1010, 652, 23, 10.5, -4), (1160, 651, 24, 11, 5)]  # 脸颊那块红：中心、半宽、半高、倾角


def lip(up, down, wide):
    """原画嘴上那一笔的每个点：嘴角提 up，中间沉 down，拉宽 wide。"""
    mx, my = MOUTH
    p = np.float64(LIPS)
    f = (p[:, 0] - mx) / 24
    q = p.copy()
    q[:, 0] = mx + (p[:, 0] - mx) * (1 + wide)
    q[:, 1] = p[:, 1] - up * f * f + down * np.clip(1 - f * f, 0, 1)
    return q


class Happy(Face):
    def __init__(s):
        super().__init__()
        mx, my = MOUTH
        s.big = fill([(mx - 42, my - 15), (mx + 42, my - 15), (mx + 42, my + 20), (mx - 42, my + 20)], soft=2.2)
        X, Y = s.X, s.Y
        b = np.zeros(SHAPE, F)
        for x, y, a, c, r in CHEEK:
            t = np.radians(r)
            u, v = (X - x) * np.cos(t) + (Y - y) * np.sin(t), -(X - x) * np.sin(t) + (Y - y) * np.cos(t)
            b = np.maximum(b, np.exp(-((np.sqrt((u / a) ** 2 + (v / c) ** 2)) ** 2.6)))
        hairy = (np.abs(s.o - s.lk).max(-1) < 26).astype(np.uint8)
        s.blush = b * (
            1
            - cv2.GaussianBlur(
                cv2.morphologyEx(hairy, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(F), (0, 0), 1.2
            )
        )  # 头发不染，皮肤和墨线照染，线旁边不会留一圈白

    def happy(s, shut=0.0, smile=1.0, gap=0.0, red=1.0):
        """shut 0 睁着、1 眯成弧；smile 笑多少；gap 嘴张多少；red 脸颊红多少。"""
        L = lambda a, b, m: a + (b - a) * m[..., None]
        eyes = s.look(0, 0, 0)
        im = eyes
        if shut > 0:
            for i in (0, 1):
                a, b = spline(LASH[i][0]), spline(ARC[i])
                p = a + (b - a) * shut
                np.interp(s.X, p[:, 0], p[:, 1])
                im = L(im, s.skin, s.zone[i])
                im = L(im, s.skin, s.crease[i] * smooth(0.1, 0.6, shut))
                u = np.linspace(0, 1, len(p)) if i else np.linspace(1, 0, len(p))
                th = np.interp(u, [0, 0.1, 0.35, 0.7, 0.92, 1], [1.4, 3.6, 6.0, 6.6, 4.8, 1.8])
                n = np.gradient(p, axis=0)
                n = np.stack([-n[:, 1], n[:, 0]], 1) / np.hypot(*n.T)[:, None]
                m = fill(np.r_[p - n * th[:, None] * 0.5, (p + n * th[:, None] * 0.5)[::-1]])
                f = np.clip((s.X - p[0, 0]) / (p[-1, 0] - p[0, 0]), 0, 1)
                inner = 1 - smooth(0.02, 0.34, f) if i else smooth(0.7, 0.98, f) * 0.6
                im = L(im, F([18, 14, 24]) + (F([34, 44, 104]) - F([18, 14, 24])) * inner[..., None], m)
            im = L(L(im, s.o, s.shut), s.lk, s.la)
        else:
            for i in (0, 1):  # 下眼皮往上托：这条线以下都是皮肤，再描一道细线
                p = spline(LOW[i])
                e = fill(np.r_[p, [(p[-1, 0] - 1.6, 627), (p[0, 0] - 0.5, 629)]], soft=0.2)
                im = L(im, s.skin, e)
                im = L(im, col(30, 40, 78), stroke(UNDER[i]))
            im = L(im, s.o, s.hair)
        k = (s.blush * red)[..., None] * F([0.13, 0.15, 0.015])
        q = lip(3.8 * smile, 1.9 * smile, 0.13 * smile) if gap <= 0 else lip(3.4 * smile, 0.3 * smile, 0.06 * smile)
        im = L(im, s.skin, s.big) * (1 - k)
        if gap > 0:  # 月牙：上沿是嘴那一笔，左右嘴角往里收一点点就张开
            c = spline(q[:, :2], 80)
            c = c[(c[:, 0] > q[0, 0] + 3.2) & (c[:, 0] < q[-1, 0] - 3.6)]
            f = np.linspace(-1, 1, len(c))
            low = c.copy()
            low[:, 1] += 12.5 * gap * np.clip(1 - np.abs(f + 0.04) ** 2.3, 0, 1) ** 0.8
            a = fill(np.r_[c, low[::-1]])
            mx, my = MOUTH[0] + 0.6, low[:, 1].max()
            ton = (
                np.clip(
                    (1 - np.sqrt(((s.X - mx) / 13.5) ** 2 + ((s.Y - my - 1.8) / (5.6 * gap + 0.01)) ** 2)) * 5 + 0.5,
                    0,
                    1,
                )
                * a
            )
            im = L(im, col(60, 64, 146), a)
            im = L(im, col(118, 128, 214), ton)
            w = np.interp(np.linspace(0, 1, 9), [0, 0.15, 0.5, 0.85, 1], [1.2, 1.7, 2.2, 1.7, 1.2])
            im = L(im, col(28, 34, 94), stroke(np.c_[low[np.linspace(0, len(low) - 1, 9).astype(int)], w]))
            q = q.copy()
            q[:, 2] = np.maximum(q[:, 2] * 0.95, 1.9)
            q[[0, -1], 2] = 0.8
            im = L(im, col(26, 32, 92), stroke(q))
        else:
            n = int(np.argmin(q[:, 2]))
            for r in (q[:n], q[n + 1 :]):
                im = L(im, col(26, 32, 92), stroke(r))
        return np.clip(np.rint(cv2.resize(im, (TX1 - TX0, TY1 - TY0), interpolation=cv2.INTER_AREA)), 0, 255).astype(
            np.uint8
        )
