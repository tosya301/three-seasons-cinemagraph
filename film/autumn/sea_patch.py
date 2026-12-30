"""外套左边、扣绳后面那一小片海。

原画的外套、头发几乎一直挡着它。真露出来过的点取各帧的中位数，从没露出过的一行一行往右接过去。

用法：python -m film.autumn.sea_patch      写 work/autumn/海面.npz（底 = 干净的海面，权 = 盖多少，有 = 可以拿来对比、擦掉暗影的范围，框）
"""

import warnings
from concurrent.futures import ProcessPoolExecutor

import cv2, numpy as np

from film.autumn import scene as Q
from film.common.files import AUTUMN

X0, Y0, X1, Y1 = 390, 690, 540, 850  # 要看的一块（人物区两倍图的像素）
BOX = x0, y0, x1, y1 = 408, 720, 526, 842  # 真正会贴上去的一块
el = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def covered(ts):
    """这几帧里，原画的人挡住了哪里。"""
    cv2.setNumThreads(1)
    s = Q.Scene(str(AUTUMN), 2)
    out = []
    for t in ts:
        inv = {n: Q.invert(v) for n, v in s.M.fields(t).items() if n in Q.OLD.values()}
        a = np.zeros((Q.H2, Q.W2), np.uint8)
        for n in ("右", "丝", "左下", "左上", "主体_旧", "衣摆"):
            mx, my = Q.maps(inv[Q.OLD[n]], Q.RX0, Q.RY0, Q.RX1, Q.RY1, 2, 400, 480, 2)
            a = np.maximum(a, cv2.remap(s.old[n + "_实"], mx, my, cv2.INTER_LINEAR))
        out.append((t, a[Y0:Y1, X0:X1] > 40))
    return out


def patch(med, free):
    ok = cv2.erode((free >= 4).astype(np.uint8), el(11), borderType=cv2.BORDER_REPLICATE)
    h, w = Y1 - Y0, X1 - X0
    row, last = np.zeros((h, 3), np.float32), np.zeros(h, int)
    for y in range(h):  # 每一行：露出来过的最右边十个点，平均成这一行往右接的颜色
        v = np.where(ok[y])[0]
        v = v[v > 45]
        last[y] = v.max() if len(v) else -1
        if len(v):
            row[y] = med[y, v[-10:]].mean(0)
    row = cv2.filter2D(row, -1, np.float32([1, 4, 6, 4, 1])[:, None] / 16, borderType=cv2.BORDER_REPLICATE)
    a = np.clip((np.arange(w)[None] - (last[:, None] - 9)) / 9, 0, 1).astype(np.float32)
    a = cv2.GaussianBlur(a * a * (3 - 2 * a), (0, 0), 1.0)[..., None]
    keep = (1 - a) * ok[..., None]
    f = med * keep + row[:, None] * (1 - keep)
    f = np.where(a > 0.02, cv2.GaussianBlur(f, (3, 7), 0.9), f)
    m = np.zeros((h, w), np.uint8)
    out = [(468, 722), (521, 722), (521, 838), (451, 838), (450, 800), (452, 785), (457, 777), (468, 771)]
    cv2.fillPoly(m, [np.int32(out) - np.int32([X0, Y0])], 255)
    m = cv2.GaussianBlur(cv2.erode(m, np.ones((3, 3), np.uint8)), (0, 0), 2.2)
    near = np.zeros((h, w), np.uint8)
    near[728 - Y0 : 782 - Y0, 408 - X0 : 504 - X0] = 1
    z = np.s_[y0 - Y0 : y1 - Y0, x0 - X0 : x1 - X0]
    return dict(底=np.clip(np.rint(f[z]), 0, 255).astype(np.uint8), 权=m[z], 有=(near * ok)[z], 框=np.int32(BOX))


if __name__ == "__main__":
    ts = list(range(0, 840, 2))
    with ProcessPoolExecutor(12) as ex:
        got = dict(sum(ex.map(covered, [ts[i::12] for i in range(12)]), []))
    o = np.load(AUTUMN / "原片.npy", mmap_mode="r")
    im = np.stack([o[t][992 + Y0 : 992 + Y1, 672 + X0 : 672 + X1] for t in ts]).astype(np.float32)
    k = el(7)
    hide = np.stack([cv2.dilate(got[t].astype(np.uint8), k) > 0 for t in ts])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med = np.nan_to_num(np.nanmedian(np.where(hide[..., None], np.nan, im), 0)).astype(np.float32)
    free = (~hide).sum(0)
    np.savez_compressed(AUTUMN / "海面.npz", **patch(med, free))
    print("从没露出过的点", int((free < 4).sum()), "共", free.size)
