"""春天的脸：眨眼（common/face.py）和笑（smile.py）接成一条，中间每一帧都画得出来。

闭着的眼睛只有一条线，先从往下弯慢慢变成往上弯，再从这条线往上下两边打开；眼珠一直藏在这条线后面，露出来时已经在看镜头。

用法：Look().draw(c=闭眼多少, gaze=((左眼), (右眼)), arc=闭着的线弯成笑眼多少, lid=从笑眼睁开多少, lips=笑多少, red=脸红多少, o=嘴张成小圆多少)
"""

import sys
from film.spring.smile import *
from film.common.face import MOUTH as MT, Q


class Look(Happy):
    def balls(s, g):
        im = s.base
        L = lambda a, b, m: a + (b - a) * m[..., None]
        for e, (gx, gy) in zip(s.eye, g):
            im = L(L(im, e.draw(gx, gy), e.open(0, gx)), e.lowc, e.low)
        return im

    def beam(s, g):
        """睁着笑：下眼皮托上来。"""
        L = lambda a, b, m: a + (b - a) * m[..., None]
        im = s.balls(g)
        for i in (0, 1):
            p = spline(LOW[i])
            im = L(im, s.skin, fill(np.r_[p, [(p[-1, 0] - 1.6, 627), (p[0, 0] - 0.5, 629)]], soft=0.2))
            im = L(im, col(30, 40, 78), stroke(UNDER[i]))
        return L(im, s.o, s.hair)

    def lids(s, g, c, arc, lid):
        """眼睛。c 平时的开合；arc、lid 只在闭着以后用。"""
        L = lambda a, b, m: a + (b - a) * m[..., None]
        up = lid > 0
        shut = 1 - lid if up else c
        eyes = s.balls(g)
        was = s.beam(g) if up else L(eyes, s.o, s.hair)
        if shut <= 0:
            return was
        im = eyes
        for i in (0, 1):
            a, b = (spline(q) for q in LASH[i])
            r = spline(ARC[i])
            z = b + (r - b) * arc
            p = r + (a - r) * lid if up else a + (z - a) * c
            yl = np.interp(s.X, p[:, 0], p[:, 1])
            im = L(im, s.skin, s.zone[i])
            im = L(im, s.skin, s.crease[i] * smooth(0.1, 0.6, shut))
            see = (
                np.maximum(s.ball[i], s.eye[i].open(0, g[i][0]))
                * np.clip((s.Y - yl) * Q / 2 + 0.5, 0, 1)
                * (1 - smooth(0.86, 1, shut))
            )
            if up:
                w = spline(LOW[i])
                y2 = np.interp(s.X, r[:, 0], r[:, 1])
                y2 = y2 + (np.interp(s.X, w[:, 0], w[:, 1]) - y2) * smooth(0, 0.9, lid)
                see = see * np.clip((y2 - s.Y) * Q / 2 + 0.5, 0, 1)
            im = L(im, eyes, see)
            if up:
                q = np.float64(UNDER[i])
                q[:, 1] += np.interp(q[:, 0], s.X[0], y2[0]) - np.interp(q[:, 0], w[:, 0], w[:, 1])
                im = L(
                    im, col(30, 40, 78), stroke(q) * float(smooth(0.08, 0.3, lid))
                )  # 半睁的笑眼：下眼皮那一笔跟着往下走，不然眼珠底下像被切平
            u = np.linspace(0, 1, len(p)) if i else np.linspace(1, 0, len(p))
            th = (1 - shut) * np.interp(u, [0, 0.12, 0.4, 0.7, 1], [2, 7, 12, 12, 9]) + shut * np.interp(
                u, [0, 0.1, 0.35, 0.7, 0.92, 1],
                [1.2 + 0.2 * arc, 3.4 + 0.2 * arc, 6.0, 6.6, 4.6 + 0.2 * arc, 1.4 + 0.4 * arc]
            )
            n = np.gradient(p, axis=0)
            n = np.stack([-n[:, 1], n[:, 0]], 1) / np.hypot(*n.T)[:, None]
            m = fill(np.r_[p - n * th[:, None] * 0.5, (p + n * th[:, None] * 0.5)[::-1]])
            f = np.clip((s.X - p[0, 0]) / (p[-1, 0] - p[0, 0]), 0, 1)
            inner = 1 - smooth(0.02, 0.34, f) if i else smooth(0.7, 0.98, f) * 0.6
            im = L(im, F([18, 14, 24]) + (F([34, 44, 104]) - F([18, 14, 24])) * inner[..., None], m)
        return (
            L(L(im, s.o, s.shut), s.lk, s.la) if shut >= 0.13 else was
        )  # 差一点点就全睁开的那一帧直接用睁开的画；两张叠着淡过去，睫毛会出现两道

    def draw(s, c=0.0, gaze=((0, 0), (0, 0)), arc=0.0, lid=0.0, lips=0.0, red=0.0, o=0.0):
        L = lambda a, b, m: a + (b - a) * m[..., None]
        im = s.lids(gaze, c, arc, lid)
        mx, my = MT
        if lips > 0:  # 嘴：从原画那一笔接到笑，头几帧淡过去
            q = lip(3.8 * lips, 1.9 * lips, 0.13 * lips)
            n = int(np.argmin(q[:, 2]))
            w = L(im, s.skin, s.big)
            for r in (q[:n], q[n + 1 :]):
                w = L(w, col(26, 32, 92), stroke(r))
            im = im + (w - im) * float(smooth(0, 0.12, lips))
        if o > 0:  # 小小的圆嘴，秋天那支里用过的
            im = L(im, L(s.o, s.skin, s.mz * smooth(0, 0.25, o)), s.mz)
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
            v = L(L(col(28, 30, 82), col(52, 58, 128), core), col(104, 112, 198), ton)
            im = L(im, v, a)
        if red > 0:
            im = im * (1 - (s.blush * red)[..., None] * F([0.13, 0.15, 0.015]))
        return np.clip(np.rint(cv2.resize(im, (TX1 - TX0, TY1 - TY0), interpolation=cv2.INTER_AREA)), 0, 255).astype(
            np.uint8
        )


if __name__ == "__main__":  # 把各种表情摆成一张表：python -m film.spring.face 表情.png
    s = Look()
    G = ((2.4, 3.4), (-2.8, 3.4))
    r = [
        *(s.draw(c, G) for c in (0, 0.2, 0.6)),
        s.draw(1),
        *(s.draw(1, arc=a, lips=b, red=c) for a, b, c in ((0.35, 0, 0), (0.7, 0.4, 0), (1, 1, 1))),
        *(s.draw(1, arc=1, lid=a, lips=1, red=1) for a in (0.25, 0.5, 0.75, 1)),
        *(s.draw(1, arc=a, o=b) for a, b in ((0, 0.5), (0, 0.78), (0.5, 0.3), (0.5, 0))),
        s.draw(0.55, G, o=0.4),
    ]
    cv2.imencode(".png", np.vstack([np.hstack(r[i : i + 4]) for i in range(0, 16, 4)]))[1].tofile(sys.argv[1])
