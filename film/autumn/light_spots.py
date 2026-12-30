"""左边羽毛旁边那块浅蓝的光斑：原来那撮翘起的头发一直横在它前面，逐帧补会留下细痕。

光斑跟着整棵树晃。先量出它每一帧的位置和形变，全部对齐到第 300 帧，没被挡住的像素取中位数，拼成一块干净的，再按量到的变形放回去。

用法：python -m film.autumn.light_spots      写 work/autumn/光斑.npz（底、权、变形、框）
"""

import cv2, numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from concurrent.futures import ThreadPoolExecutor
from film.autumn import scene as Q
from film.common.motion import *
from film.common.files import AUTUMN

S = str(AUTUMN)
X0, Y0, X1, Y1 = 516, 86, 744, 274
h, w = Y1 - Y0, X1 - X0  # 人物区 2 倍图的像素
R = 300  # 都对齐到这一帧
cv2.setNumThreads(1)
o = np.load(Path(S) / "原片.npy", mmap_mode="r")
V = np.stack([o[t][Q.RY0 * 2 + Y0 : Q.RY0 * 2 + Y1, Q.RX0 * 2 + X0 : Q.RX0 * 2 + X1] for t in range(840)])
M = Motion()
old = np.load(Path(S) / "旧人物.npz")
er = old["呆毛_实"]
hd = np.maximum(old["主体_旧_实"], old["右_实"])
bx = (Q.RX0 + X0 // 2, Q.RY0 + Y0 // 2, Q.RX0 + X1 // 2, Q.RY0 + Y1 // 2)


def mask(t):
    d = invert(M.fields(t)["主体_旧"])
    m = cv2.remap(hd, *maps(d, *bx, 2, 400, 480, 2), cv2.INTER_LINEAR)
    v = M.z["呆毛"][t]
    r = M.z["头参"][0][t]
    k = cv2.remap(er, *maps(d - (v - r)[None, None], *bx, 2, 400, 480, 2), cv2.INTER_LINEAR)
    return cv2.dilate((np.maximum(m, k) > 20).astype(np.uint8), Q.el(6))


g = [cv2.GaussianBlur(cv2.cvtColor(v, cv2.COLOR_BGR2GRAY), (0, 0), 1.2).astype(np.float32) for v in V]
tx0, ty0, tx1, ty1 = 566 - X0, 126 - Y0, 640 - X0, 214 - Y0
T = g[R][ty0:ty1, tx0:tx1]
mx, my = 46, 36


def align(t):
    q = cv2.matchTemplate(g[t][ty0 - my : ty1 + my, tx0 - mx : tx1 + mx], T, cv2.TM_CCOEFF_NORMED)
    _, c, _, (i, j) = cv2.minMaxLoc(q)
    a = np.float32([[1, 0, i - mx], [0, 1, j - my]])  # 先整块找位置，再让它稍微拉伸、转动
    k = (cv2.dilate(K[t], Q.el(2)) == 0).astype(np.uint8)
    b = np.float32([[1, 0, tx0], [0, 1, ty0]])
    z = np.vstack([a, [0, 0, 1]]) @ np.vstack([b, [0, 0, 1]])
    try:
        c2, u = cv2.findTransformECC(T, g[t], z[:2].astype(np.float32), cv2.MOTION_AFFINE, (3, 60, 1e-5), k, 3)
    except cv2.error:
        return a, c, 0.0
    u = (np.vstack([u, [0, 0, 1]]) @ np.linalg.inv(np.vstack([b, [0, 0, 1]])))[:2]
    far = np.abs((u - a) @ np.float32([[600 - X0, 640 - X0], [170 - Y0, 200 - Y0], [1, 1]])).max()
    return (u, c, c2) if far < 9 else (a, c, 0.0)


with ThreadPoolExecutor(14) as ex:
    K = np.stack(list(ex.map(mask, range(840))))
    r = list(ex.map(align, range(840)))
A = np.stack([a for a, _, _ in r]).astype(np.float64)
c = np.array([[b, d] for _, b, d in r])
pts = np.float64([[600 - X0, 640 - X0], [170 - Y0, 200 - Y0], [1, 1]])
D = A @ pts
bad = c[:, 1] < 0.9
sm = np.stack(
    [
        np.median(D[max(0, t - 4) : t + 5][~bad[max(0, t - 4) : t + 5]], 0)
        if (~bad[max(0, t - 4) : t + 5]).any()
        else D[t]
        for t in range(840)
    ]
)
bad |= np.abs(D - sm).max((1, 2)) > 3.0
good = np.where(~bad)[0]
A = np.stack([np.interp(np.arange(840), good, A[good, i, k]) for i in range(2) for k in range(3)], 1).reshape(
    840, 2, 3
)
Y = A.copy()
j = np.abs(np.diff(Y @ pts, axis=0)).max((1, 2))
A = gaussian_filter1d(A, 1.4, axis=0, mode="nearest")


def back(t):
    f = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    return cv2.warpAffine(V[t], A[t], (w, h), flags=f, borderMode=cv2.BORDER_REPLICATE), cv2.warpAffine(
        K[t], A[t], (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=1
    ) > 0


with ThreadPoolExecutor(14) as ex:
    q = list(ex.map(back, range(0, 840, 2)))
I, B = np.stack([a for a, _ in q]), np.stack([b for _, b in q])
n = (~B).sum(0)
v = np.sort(np.where(B[..., None], 255, I), 0)
med = np.take_along_axis(v, np.broadcast_to(np.minimum(n // 2, len(v) - 1)[None, ..., None], (1, h, w, 3)), 0)[
    0
].astype(np.float32)
ok = (n > 10).astype(np.float32)
bl = lambda x, s: cv2.GaussianBlur(x, (0, 0), s)
fill = (
    sum(k * bl(med * ok[..., None], s) for s, k in ((3, 1), (12, 1e-3)))
    / np.maximum(sum(k * bl(ok, s) for s, k in ((3, 1), (12, 1e-3))), 1e-6)[..., None]
)
e = np.clip(cv2.distanceTransform(ok.astype(np.uint8), cv2.DIST_L2, 5) / 5, 0, 1)[..., None]
plate = med * e + fill * (1 - e)
W = np.zeros((h, w), np.uint8)
cv2.fillPoly(
    W,
    [np.int32(np.float32([(588, 176), (598, 160), (616, 148), (640, 136), (704, 124), (704, 256), (640, 256), (612, 238), (592, 206)])- [X0, Y0])],
    255
)
W = cv2.GaussianBlur(W, (0, 0), 4)
np.savez(
    Path(S) / "光斑.npz",
    底=np.clip(plate, 0, 255).astype(np.uint8),
    权=W,
    变形=A.astype(np.float32),
    框=[X0, Y0, X1, Y1],
)
D = Y @ pts - pts[:2]
print(
    "最大位移",
    D.min((0, 2)).round(1),
    D.max((0, 2)).round(1),
    "帧间最大跳",
    j.max().round(2),
    "在",
    int(j.argmax()),
    "相关 最低",
    c[:, 0].min().round(3),
    "插值的帧",
    np.where(bad)[0].tolist(),
    "没样本的像素",
    int((ok == 0).sum()),
)
