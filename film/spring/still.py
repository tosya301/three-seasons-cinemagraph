"""从生成的图得到没有人的清晨背景：先把她按冬天第 0 帧的姿势画一遍，量出她盖住哪里，再把那些地方按白天底图补上。

只在 assets/spring/scene_empty.png 不存在的时候，由 scene.empty() 调用。
"""

import cv2, numpy as np
from film.winter import night_light as 夜光

夜光.gain = lambda tex, body=False: np.ones(tex.shape[:2] + (3,), np.float32)
夜光.shade = lambda tex, M: tex.copy()
夜光.palette = lambda P: P  # 人物保持白天的颜色
from film.spring.clear_branches import behind
from film.winter import scene as winter_scene
from film.winter.scene import HAIR, ORDER, REG, box_of
from film.common.locks import Locks, split
from film.common.strands import Strands
from film.common.motion import *
from film.winter.motion import Winter
from film.common.files import figure

F = np.float32
W, H = 2880, 2168
NEW = ("右后发", "左后发", "衣", "头", "侧发")


class Still(winter_scene.Scene):
    def __init__(s, bg):
        s.q = 4
        s.M = Winter()
        s.hair = Strands(s.M)
        s.locks = Locks(s.M, s.hair)
        s.bg = bg
        old = figure("秋")
        r = split(old["右"])
        r["中"], r["丝"] = old["中"], old["丝"]
        L = figure("春")
        s.tex = {**{n: r[n] for n in HAIR}, **{n: L[n] for n in NEW}}
        s.box = {n: box_of(v[..., 3], (36, 14, 14, 16)) for n, v in s.tex.items()}

    def draw(s, c, t, names=None):
        M = s.M
        fl = M.fields(t)
        lk = s.locks.fields(t)
        mv = {**{n: fl["右"] + lk[n] for n in ORDER}, "丝": fl["丝"] + lk["丝"]}
        mv["中"] = mv["丝"] + (mv["主"] - mv["丝"]) * M.wm[..., None]
        mv["右后发"] = fl["右"]
        for n in ("左后发", "衣", "头", "侧发"):
            mv[n] = fl["主体"]
        B = fl["主体"]
        root = lambda x, y: (
            2
            * cv2.remap(
                B, F([[((672 + x) / 2 - GX[0]) / STEP]]), F([[((992 + y) / 2 - GY[0]) / STEP]]), cv2.INTER_LINEAR
            )[0, 0]
        )
        put = lambda n: s.put(c, s.tex[n], maps(invert(mv[n]), *s.box[n], s.q, 400, 480, 4), s.box[n])
        for n in HAIR:
            put(n)
        v = s.hair.draw(t, root)
        a = v[..., 3:] / 255
        c[:] = c * (1 - a) + np.minimum(v[..., :3], v[..., 3:])
        for n in NEW:
            put(n)
        return c

    def alpha(s, t):
        """这一帧她盖住的地方（0–1）。"""
        c = np.zeros((REG[0].stop - REG[0].start, REG[1].stop - REG[1].start, 3), F)
        d = np.full_like(c, 255)
        s.draw(c, t)
        s.draw(d, t)
        return 1 - np.clip((d - c).mean(2) / 255, 0, 1)

    def frame(s, t):
        f = s.bg.copy()
        c = f[REG].astype(F)
        f[REG] = np.clip(np.rint(s.draw(c, t)), 0, 255).astype(np.uint8)
        return f


def plate(im, a):
    """把生图里的她抹掉：她和她的头发往外放宽一圈，后面的背景按白天底图补（clear_branches.behind）。"""
    from film.winter.layers import el

    m = np.zeros((H, W), np.uint8)
    m[REG] = a > 0.02
    m = cv2.dilate(m, el(9))
    m[1400:1452, 1300:1350] = 1
    return behind(im, m)
