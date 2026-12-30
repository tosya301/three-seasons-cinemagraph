"""给生图用的底稿：白天的港口（路灯不亮、灯杆修直）＋ 双手插兜的她（白天的颜色）＋ 冬天那几根树枝。

三个季节的形状都从这一张来，春天的花就开在冬天那几根树枝上。

用法：python -m film.spring.base_picture      写 work/spring/底稿.png、底稿_没有人.png（仓库里压缩过的副本：assets/spring/generated/base.webp、base_empty.webp）
"""

import sys

import cv2, numpy as np
from film.winter import night_light as 夜光

夜光.gain = lambda tex, body=False: np.ones(tex.shape[:2] + (3,), np.float32)
夜光.shade = lambda tex, M: tex.copy()
夜光.palette = lambda P: P
夜光.nose = lambda im, *a: im.astype(np.float32)  # 人物保持白天的颜色
from film.winter import scene as winter_scene
from film.to_winter.plates import day
from film.to_winter.bare_branches import bare
from film.common.files import SPRING, WORK, write

F = np.float32
W, H = 2880, 2168


class NoSnow:
    def __init__(s, *a):
        pass

    def draw(s, *a, **k):
        pass


def shut(*a, **k):
    sys.exit("缺了前面几步算好的文件。先照 docs/10-拼接检查导出.md 里的顺序跑完「秋走进冬」那几步")


def main(S):
    save, np.save = np.save, shut  # 灯和灯杆的零件缺文件时会自己重算、写回 work/，这里不许
    try:
        D = day(S).astype(F)
    finally:
        np.save = save
    G = lambda v, s: cv2.GaussianBlur(v, (0, 0), s)
    L = S / "to_winter"
    N = np.load(L / "夜枝.npy").astype(F) * np.exp(np.load(L / "昼比.npy").astype(F))  # N：叶子落光、没有雪的白天
    m = cv2.dilate(np.load(L / "枝叶.npy"), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))).astype(F)
    m = G(m, 9)[..., None]
    bg = np.clip(D * (1 - m) + N * m, 0, 255)  # 镜头前虚焦的枫叶拿掉

    class Day(winter_scene.Scene):
        def plate(s, S):
            s.sea = None

        def back(s, t):
            return np.rint(bg).astype(np.uint8)

        def branches(s, im, t):
            a, _, _ = bare()
            c = F([70, 74, 92])
            z = im[: a.shape[0]].astype(F)
            a = G(a, 3.0)[..., None] * 0.92
            im[: a.shape[0]] = np.rint(z * (1 - a) + c * a).astype(np.uint8)

    winter_scene.Snow = NoSnow
    sc = Day(str(S), 4)
    im = sc.frame(0)
    return bg, im


if __name__ == "__main__":
    bg, im = main(WORK)
    for n, v in {"底稿": im, "底稿_没有人": bg}.items():
        write(SPRING / f"{n}.png", np.clip(np.rint(v), 0, 255).astype(np.uint8))
