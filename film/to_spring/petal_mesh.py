"""一片会翻的花瓣。先在空间里搭一片弯的小网格（顺着长度弯、左右往里兜、还带一点扭），转到这一帧的角度，再按光画成动画片那样的几块平涂：

迎着光的一面发白，背着光的一面透出粉，侧着的地方是灰粉；外面一圈细墨线。同一片花瓣翻着翻着就会一明一暗，叠在一起也分得开。
太阳在画面右上方的远处，所以光是从花瓣后面来的。颜色顺序 BGR，坐标是成片像素。
"""

import cv2, numpy as np
from scipy.interpolate import PchipInterpolator

F = np.float32
rgb = lambda *c: F(c[::-1])
T2 = 2 * np.pi
HW = PchipInterpolator(
    [0, 0.1, 0.25, 0.45, 0.65, 0.82, 0.93, 1.0], [0.03, 0.088, 0.205, 0.35, 0.425, 0.41, 0.345, 0.25]
)  # 从根到顶，半边有多宽
TOP = PchipInterpolator(
    [0, 0.13, 0.30, 0.55, 0.80, 1.0], [0.90, 0.968, 1.0, 0.985, 0.935, 0.86]
)  # 顶上那条边：正中一个小缺口，两边圆下去
SUN3 = F([0.60, -0.46, -0.655])
SUN3 = SUN3 / np.linalg.norm(SUN3)  # 朝太阳的方向：往右、往上、往远处
# 每一档：迎光、透光、背光、墨线
INKS = {
    "白": (rgb(255, 248, 246), rgb(252, 226, 231), rgb(224, 184, 202), rgb(150, 92, 112)),
    "粉": (rgb(255, 236, 238), rgb(248, 204, 214), rgb(210, 154, 178), rgb(140, 78, 100)),
    "玫": (rgb(250, 214, 221), rgb(236, 164, 182), rgb(182, 114, 144), rgb(116, 58, 84)),
    "影": (rgb(222, 190, 204), rgb(196, 148, 170), rgb(136, 98, 128), rgb(84, 54, 80)),
}
NIGHT = F([0.80, 0.70, 0.80])  # 天没亮时花瓣暗到几成：比四周亮，看得出是花瓣


def mesh(L=1.0, bend=0.9, cup=1.6, twist=0.0, nv=9, nu=8):
    """网格上每个点在空间里的位置（根到顶长 1，中心在 0），和它离根多远。"""
    s = np.linspace(0, 1, nv + 1)[:, None]
    u = np.linspace(-1, 1, nu + 1)[None]
    X = u * HW(s)
    Y = s * TOP(np.abs(u))
    a = bend * (Y - 0.5)
    b = cup * X
    lambda f, c: f / c if abs(c) > 1e-3 else f
    y = np.sin(a) / bend if abs(bend) > 1e-3 else Y - 0.5
    z = ((1 - np.cos(a)) / bend if abs(bend) > 1e-3 else 0 * Y) + (1 - np.cos(b)) / cup
    x = np.sin(b) / cup
    c, d = np.cos(twist * (Y - 0.5)), np.sin(twist * (Y - 0.5))
    P = np.stack([x * c - z * d, y, x * d + z * c], -1)
    return P - P.reshape(-1, 3).mean(0), Y


def turn(a, b, c):
    """绕自己的长轴翻 a，前后仰 b，在画面里转 c。"""
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
    return (
        np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
        @ np.array([[1, 0, 0], [0, cb, -sb], [0, sb, cb]])
        @ np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]])
    )


def rim(P):
    return np.concatenate([P[0], P[1:, -1], P[-1, ::-1][1:], P[1:-1, 0][::-1]])  # 网格最外一圈


def outline(o, R, L):
    return (rim(o["mesh"][0]) @ R.T)[:, :2] * L


def tile(p, L, R, o, tone=1.0, blur=0.0, lw=None):
    """画出来的一小块。p 中心；o 带着 mesh、ink；tone 是这一刻的光（BGR 各乘多少）。返回 (左上角, 预乘 BGRA)。"""
    P, V = o["mesh"]
    S = 3 if L > 44 else 4
    q = 1
    lw = float(np.interp(L, [14, 40, 120, 260], [0.8, 1.25, 2.0, 2.6])) if lw is None else lw
    if blur > 8:
        q, S = 2, 2  # 很虚的先画小一半
    Q = P @ R.T
    e = int(np.ceil((np.abs(Q[..., :2]).max() * L + lw + blur * 2.8 + 2) / q)) * q
    x0, y0 = int(np.floor(p[0])) - e, int(np.floor(p[1])) - e
    n = 2 * e // q
    k = S / q
    at = (Q[..., :2] * L + [p[0] - x0, p[1] - y0]) * k
    I = np.int32(np.rint(at * 16))
    quad = lambda a: np.stack([a[:-1, :-1], a[:-1, 1:], a[1:, 1:], a[1:, :-1]], 2).reshape(-1, 4, *a.shape[2:])
    q3, qi, qv = quad(Q), quad(I), quad(V).mean(1)
    N = np.cross(q3[:, 2] - q3[:, 0], q3[:, 3] - q3[:, 1])
    N /= np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
    N *= np.where(N[:, 2:] < 0, -1, 1)
    d = N @ SUN3
    lit = np.clip((d + 0.05) / 0.52, 0, 1)
    thru = np.clip(-d, 0, 1)
    g = n * S
    bl, br, vv, m = (np.zeros((g, g), np.uint8) for _ in range(4))
    val = lambda v: np.clip(v * 255, 0, 255).astype(int)
    A, B, C = val(lit), val(thru), val(qv)
    for i in np.argsort(q3[..., 2].mean(1)):
        poly = qi[i]
        cv2.fillConvexPoly(bl, poly, int(A[i]), cv2.LINE_8, 4)
        cv2.fillConvexPoly(br, poly, int(B[i]), cv2.LINE_8, 4)
        cv2.fillConvexPoly(vv, poly, int(C[i]), cv2.LINE_8, 4)
        cv2.fillConvexPoly(m, poly, 255, cv2.LINE_8, 4)
    w = max(L * k * 0.050, 0.6)
    G = lambda v: cv2.GaussianBlur(v.astype(F) / 255, (0, 0), w)
    mk = np.maximum(G(m), 0.02)
    a, b, v = (G(z) / mk for z in (bl, br, vv))
    st = lambda lo, hi, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - lo) / (hi - lo), 0, 1))
    hi, mid, lo, ink = INKS[o["ink"]]
    a, b, v = a[..., None], b[..., None], v[..., None]
    c = lo + (mid - lo) * (0.25 * st(0.10, 0.46, b) + 0.75 * st(0.40, 0.52, b))
    c = c + (hi - c) * (0.30 * st(0.05, 0.7, a) + 0.70 * st(0.34, 0.46, a))
    c = c + (mid * 0.94 - c) * (np.clip(1 - v * 2.6, 0, 1) ** 1.2 * 0.55)
    c = c + (hi - c) * (np.clip((v - 0.62) * 2.4, 0, 1) * 0.30)
    if L > 66 and blur < 3:  # 大一点的，看得出几条很淡的脉
        z = np.zeros((g, g), np.uint8)
        nu = P.shape[1] - 1
        for j in (nu // 4, nu // 2, nu - nu // 4):
            cv2.polylines(z, [np.ascontiguousarray(I[1:-2, j])], False, 255, max(int(S * 0.6), 1), cv2.LINE_AA, 4)
        c = c + (lo * 0.5 + mid * 0.5 - c) * (z.astype(F)[..., None] / 255 * 0.30)
    r = max(lw * k, 0.5)
    out = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(r)) + 1,) * 2))
    inn = m[..., None] > 0
    c = np.where(inn, c, ink)
    im = np.dstack([np.clip(c * tone, 0, 255) * (out[..., None] > 0), out.astype(F)]).astype(F)
    im = cv2.resize(im, (n, n), interpolation=cv2.INTER_AREA)
    if blur > 0.3:
        im = cv2.GaussianBlur(im, (0, 0), blur / q)
    if q > 1:
        im = cv2.resize(im, (n * q, n * q), interpolation=cv2.INTER_LINEAR)
    return (x0, y0), im


def shape(r, L, flat=1.0):
    """随机一片：弯多少、兜多少、扭多少。小的网格粗一点。"""
    nv, nu = (9, 8) if L > 44 else (6, 6) if L > 24 else (4, 4)
    return dict(
        mesh=mesh(
            1.0,
            r.choice([-1, 1], p=[0.35, 0.65]) * r.uniform(0.5, 1.7) * flat,
            r.uniform(1.0, 2.9) * flat,
            r.uniform(-0.8, 0.8) * flat,
            nv,
            nu,
        )
    )
