"""小雪：远、中、近三层，慢慢往左下飘，起风时一起斜一点。14 秒一圈，每一片都严格接得上。

每片雪走自己的一条路，一圈里整整走 m/K 趟，所以循环没有接缝；风带来的左右漂移是风的累计，去掉平均值以后也是一圈一回。坐标是成片像素（2880×2168）。
"""

import numpy as np

N, W, H = 840, 2880, 2168
T2 = 2 * np.pi
F = np.float32
LAMPS = F([(654, 763), (625, 1132), (2600, 1512), (2117, 1578), (2788, 1866)])  # 路灯：旁边的雪花被照暖、照亮
COOL, WARM = F([250, 241, 232]), F([168, 218, 255])  # BGR
FACE = (1268, 1150, 1610, 1470)  # 她的脸：身前的雪花绕开这里，免得像脸上的脏点
BODY = (1150, 1080, 1800, 2168)  # 最近那层虚焦的大雪花绕开她整个人，不然像衣服上糊了一块
KIND = {  # 片数、半径、浓度、边缘软硬、一圈走几趟 (m, K)、平时往左斜多少、跟风漂多少、左右晃多少
    "远": dict(
        n=200, r=(2.2, 4.2), a=(0.45, 0.78), soft=1.6, go=((2, 3), (1, 1), (4, 3)), lean=(0.26, 0.46), wind=5.2,
        sway=(4, 11)
    ),
    "中": dict(
        n=84, r=(5.0, 9.2), a=(0.76, 0.96), soft=2.6, go=((3, 2), (2, 1), (5, 2)), lean=(0.26, 0.5), wind=9.5,
        sway=(9, 26)
    ),
    "前": dict(
        n=20, r=(6.0, 10.0), a=(0.78, 0.95), soft=3.0, go=((5, 2), (3, 1)), lean=(0.28, 0.5), wind=11.0, sway=(10, 28)
    ),
    "近": dict(
        n=12, r=(15, 28), a=(0.28, 0.46), soft=16.0, go=((4, 1), (5, 1)), lean=(0.3, 0.52), wind=17.0, sway=(22, 50)
    ),
}
# 她看的那几片：什么时候在哪儿（帧、x、y），半径、一圈里往下走多快（像素每帧）
SEEN = [
    dict(t=250, x=1062, y=1196, r=8.8, v=3.3, z="中"),
    dict(t=560, x=1500, y=760, r=8.4, v=3.5, z="中"),
    dict(t=640, x=1650, y=850, r=7.8, v=3.7, z="中"),
    dict(t=600, x=1330, y=640, r=7.2, v=3.4, z="中"),
]


class Snow:
    def __init__(s, wind, seed=11):
        r = np.random.default_rng(seed)
        g = np.cumsum(wind - wind.mean())
        s.g = g - g.mean()
        s.it = {k: [] for k in KIND}
        t = np.arange(N)
        for k, q in KIND.items():
            u = lambda v: r.uniform(*v)
            i = 0
            while i < q["n"]:
                m, K = q["go"][r.integers(len(q["go"]))]
                L = H + u((90, 420))
                rad = u(q["r"])
                o = dict(
                    r=rad,
                    a=u(q["a"]),
                    soft=q["soft"],
                    L=L,
                    y0=-rad - 20 - r.uniform(0, L - H - 2 * rad - 40),
                    rate=m / K / N,
                    wind=q["wind"] * r.uniform(0.85, 1.15),
                    lean=u(q["lean"]),
                    sw=u(q["sway"]),
                    nw=L / r.uniform(420, 900),
                    pw=r.uniform(0, T2),
                    x0=r.uniform(-160, W + 0.5 * L + 160),
                    ph=r.uniform(0, 1),
                )
                grp = [
                    dict(o, ph=(o["ph"] + j / K) % 1) for j in range(K)
                ]  # K 片走同一条路、隔开相同的距离，合起来才是一圈
                if k in ("前", "近") and any(s.hits(p, t, FACE if k == "前" else BODY) for p in grp):
                    continue
                s.it[k] += grp
                i += K
        for q in SEEN:  # 她看的雪花：一圈只走一趟
            L = q["v"] * N
            rad = q["r"]
            o = dict(
                r=rad,
                a=0.97,
                soft=2.2,
                L=L,
                y0=-rad - 30,
                rate=1 / N,
                wind=7.5,
                lean=0.33,
                sw=13.0,
                nw=L / 760,
                pw=1.1 * len(s.it["中"]),
                x0=0.0,
                ph=0.0,
            )
            o["ph"] = ((q["y"] - o["y0"]) / L - q["t"] / N) % 1
            o["x0"] = q["x"] - s.at(o, q["t"])[0]
            s.it[q["z"]].append(o)

    def at(s, o, t):
        p = (o["ph"] + o["rate"] * t) % 1
        y = o["y0"] + p * o["L"]
        return o["x0"] - o["lean"] * p * o["L"] - o["wind"] * s.g[np.asarray(t) % N] + o["sw"] * np.sin(
            T2 * o["nw"] * p + o["pw"]
        ), y

    def hits(s, o, t, b):
        x, y = s.at(o, t)
        d = o["r"] + o["soft"] * 0.4
        return bool(((x > b[0] - d) & (x < b[2] + d) & (y > b[1] - d) & (y < b[3] + d)).any())

    def draw(s, im, t, kinds, cover=None):
        """画进 im（uint8，整幅）。cover：这些地方在雪花前面（近处的石柱、栏杆），只挡远处的雪。"""
        for k in kinds:
            for o in s.it[k]:
                x, y = s.at(o, t)
                r, f = o["r"], o["soft"]
                e = int(r + f + 2)
                x0, y0, x1, y1 = (
                    max(int(x) - e, 0),
                    max(int(y) - e, 0),
                    min(int(x) + e + 1, W),
                    min(int(y) + e + 1, H),
                )
                if x1 - x0 < 1 or y1 - y0 < 1:
                    continue
                d = np.hypot(
                    np.arange(x0, x1, dtype=F)[None] + 0.5 - F(x), np.arange(y0, y1, dtype=F)[:, None] + 0.5 - F(y)
                )
                v = np.clip((r + f / 2 - d) / f, 0, 1)
                v = v * v * (3 - 2 * v)
                w = 0.0 if k == "近" else float(np.exp(-(((LAMPS - F([x, y])) ** 2).sum(1) / (2 * 150.0**2))).max())
                a = v * min(o["a"] * (1 + 0.35 * w), 1.0)
                if cover is not None:
                    a = a * (1 - cover[y0:y1, x0:x1])
                c = COOL + (WARM - COOL) * (0.9 * w)
                z = im[y0:y1, x0:x1]
                z[:] = np.rint(z + (c - z) * a[..., None]).astype(np.uint8)
