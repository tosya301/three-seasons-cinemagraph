"""示例的背景：清晨的海湾，全部用代码画，没有用生图。

出四张图：background.png 是天、山、海；tree.png 是她身后的树；rail.png 是栏杆；bush.png 是最前面的花丛。
树和花丛单独放一层，风来的时候才能跟着摇。改了颜色再跑一次就行：python starter/demo/background.py
"""

from pathlib import Path

import cv2, numpy as np

W, H, SS = 1080, 1350, 2  # 先画大一倍再缩小，边缘才细
HERE = Path(__file__).parent
r = np.random.default_rng(12)
Y, X = np.mgrid[0 : H * SS, 0 : W * SS].astype(np.float32) / SS


def rgb(s):
    return np.float32([int(s[i : i + 2], 16) for i in (4, 2, 0)])


class Sheet:
    """一张画布：颜色和透明度分开记。"""

    def __init__(s, base=None):
        s.c = np.zeros((H * SS, W * SS, 3), np.uint8) if base is None else np.clip(np.rint(base), 0, 255).astype(np.uint8)
        s.a = np.full((H * SS, W * SS), 0 if base is None else 255, np.uint8)

    def fill(s, shapes, color):
        for p in shapes:
            q = [np.int32(np.float32(p) * SS * 16)]
            cv2.fillPoly(s.c, q, rgb(color).tolist(), cv2.LINE_AA, 4)
            cv2.fillPoly(s.a, q, 255, cv2.LINE_AA, 4)

    def tint(s, color, k):
        """整片罩一层颜色，k 是每个点罩多浓。"""
        s.c = np.clip(np.rint(s.c + (rgb(color) - s.c) * k[..., None]), 0, 255).astype(np.uint8)

    def save(s, name, solid=False):
        a = cv2.resize(s.a, (W, H), interpolation=cv2.INTER_AREA)
        c = cv2.resize(s.c, (W, H), interpolation=cv2.INTER_AREA)
        if not solid:  # 边缘上的颜色混进了黑底，从里面往外铺一圈再存
            m = (a > 250).astype(np.float32)
            b = lambda v: cv2.GaussianBlur(v, (0, 0), 2)
            f = b(c * m[..., None]) / np.maximum(b(m), 1e-4)[..., None]
            c = np.dstack([np.where(a[..., None] > 250, c, np.clip(f, 0, 255)).astype(np.uint8), a])
        cv2.imencode(".png", c)[1].tofile(str(HERE / name))


def blob(x, y, a, b, turn=None):
    """圆角的不规则色块。"""
    t = np.linspace(0, 2 * np.pi, 26, endpoint=False)
    q = 1 + 0.17 * np.sin(2 * t + r.uniform(0, 6)) + 0.12 * np.sin(3 * t + r.uniform(0, 6))
    c = r.uniform(-0.7, 0.7) if turn is None else turn
    p = np.stack([np.cos(t) * a * q, np.sin(t) * b * q], 1)
    return p @ np.float32([[np.cos(c), np.sin(c)], [-np.sin(c), np.cos(c)]]) + [x, y]


def streak(x, y, w, h):
    """两头尖的长条，云和水纹都用它。"""
    u = np.linspace(-1, 1, 25)
    up = h * (1 - u**2) ** 0.8 * (1 + 0.35 * np.sin(5 * u + r.uniform(0, 6)))
    down = 0.45 * h * (1 - u**2) ** 0.8 * (1 + 0.3 * np.sin(4 * u + r.uniform(0, 6)))
    return np.r_[np.stack([x + u * w, y - up], 1), np.stack([x + u * w, y + down], 1)[::-1]]


def ridge(base, high, seed, waves=((1.1, 1), (2.7, 0.45), (6.1, 0.16))):
    q, x = np.random.default_rng(seed), np.linspace(-20, W + 20, 220)
    y = base - high * sum(k * np.sin(x / W * f * 2 * np.pi + q.uniform(0, 6)) for f, k in waves)
    return np.r_[np.stack([x, y], 1), [[W + 20, H], [-20, H]]]


def leaves(s, clumps, tones, size, light=(0.46, -0.6)):
    """一团一团从后往前画：边缘毛毛的暗底，再往受光那边一层层叠亮的叶子。clumps 是（x, y, 半径）。"""
    for x, y, q in sorted(clumps, key=lambda c: c[1]):
        t = np.arange(0, 2 * np.pi, 1.15 * size / q)
        rim = q * r.uniform(0.9, 1.04, len(t))
        s.fill([blob(x, y, q, q)] + [blob(x + np.cos(a) * d, y + np.sin(a) * d, size, size * 0.8) for a, d in zip(t, rim)], tones[0])
        for i, c in enumerate(tones[1:], 1):
            big = q * (0.92 - 0.2 * i)
            for _ in range(int(2.1 * (big / size) ** 2 / i**0.5)):
                a, d = r.uniform(0, 2 * np.pi), big * r.random() ** 0.55
                z = size * r.uniform(0.6, 1.05) * (1.05 - 0.13 * i)
                s.fill([blob(x + light[0] * q * 0.2 * i + np.cos(a) * d, y + light[1] * q * 0.2 * i + np.sin(a) * d, z * 1.2, z * 0.8)], c)


def heap(line, count, q, spread):
    """沿着一条折线堆出一溜团。"""
    line = np.float32(line)
    u = np.sort(r.random(count)) * (len(line) - 1)
    p = np.stack([np.interp(u, np.arange(len(line)), line[:, i]) for i in (0, 1)], 1) + r.normal(0, spread, (count, 2))
    return [(x, y, r.uniform(*q)) for x, y in p]


# 天：上面淡蓝紫，往下是日出的粉和金
k = np.clip(Y / 520, 0, 1) * 3
sky = sum(rgb(c) * np.clip(1 - np.abs(k - i), 0, 1)[..., None] for i, c in enumerate(("bccbe8", "dfd6e6", "f7d9d2", "ffe8ca")))
s = Sheet(sky)
s.tint("fff4dc", 0.9 * np.exp(-((X - 250) ** 2 / 330**2 + (Y - 420) ** 2 / 170**2)))
for y0, y1, n, c, w in ((60, 190, 12, "d9d5ea", (90, 260)), (190, 330, 13, "f6e2e2", (70, 220)), (330, 420, 12, "fff0dc", (50, 160))):
    s.fill([streak(r.uniform(-60, W + 60), r.uniform(y0, y1), r.uniform(*w), r.uniform(3, 9)) for _ in range(n)], c)
# 远山两层，山脚有雾；对岸的小房子
s.fill([ridge(448, 34, 5)], "b6c0dd")
s.fill([ridge(494, 22, 9)], "9bb5cb")
s.tint("dce8e6", 0.75 * np.clip((Y - 452) / 82, 0, 1) * (Y < 531))
for c, n in (("f6ebe2", 30), ("8ba6bb", 26)):
    s.fill([blob(x, y, r.uniform(3, 8), r.uniform(2, 4), 0) for x, y in zip(r.uniform(-10, 560, n), r.normal(511, 7, n))], c)
# 海：越近越深，水纹是一条条扁的
k = np.clip((Y - 530) / 600, 0, 1)[..., None] * 3
sea = sum(rgb(c) * np.clip(1 - np.abs(k - i), 0, 1) for i, c in enumerate(("d9ebe4", "a6d0d0", "80b5be", "5f98a8")))
s.c = np.where((Y > 530)[..., None], np.rint(sea), s.c).astype(np.uint8)
for c, n in (("8cbcc4", 170), ("6ba3b0", 120), ("eaf6ef", 150)):
    for _ in range(n):
        y = 534 + 640 * r.random() ** 1.4
        z = (y - 490) / 300
        s.fill([streak(r.uniform(-40, W), y, r.uniform(14, 58) * (0.3 + z), 0.5 + 1.3 * z)], c)
s.tint("fff2d8", 0.55 * np.exp(-((X - 250) ** 2 / 150**2 + (Y - 545) ** 2 / 60**2)) * (Y > 530))  # 海面映着太阳的那一块
s.save("background.png", solid=True)

# 她身后的树：安静的深绿，白花和羽毛才跳得出来
t = Sheet()
green = ("3d676c", "4f7f7e", "6d9f8c", "a3c394")
t.fill([[(400, 1010), (470, 860), (560, 760), (640, 620), (760, 440), (900, 350), (1090, 320), (1090, 1360), (380, 1360)]], green[0])
leaves(t, heap([(500, 860), (560, 720), (700, 560), (760, 420), (900, 330), (1070, 300)], 26, (52, 92), 22), green, 13)
leaves(t, heap([(520, 940), (700, 780), (820, 620), (930, 500), (1080, 450)], 24, (56, 96), 30), green, 13)
leaves(t, heap([(470, 1010), (720, 940), (900, 800), (1080, 660)], 22, (60, 100), 30), green, 14)
leaves(t, heap([(440, 1100), (700, 1080), (960, 1000), (1090, 880)], 22, (60, 100), 26), green, 14)
leaves(t, heap([(410, 1290), (700, 1240), (1090, 1150)], 16, (60, 100), 26), green, 14)
t.save("tree.png")

# 栏杆
b = Sheet()
for y, w in ((1150, 10), (1236, 7)):
    b.fill([[(-5, y), (W + 5, y - 6), (W + 5, y - 6 + w), (-5, y + w)]], "3c4a5e")
    b.fill([[(-5, y), (W + 5, y - 6), (W + 5, y - 3.5), (-5, y + 2.5)]], "d8c3c4")
for x in (112, 1016):
    b.fill([[(x, 1130), (x + 14, 1130), (x + 14, H), (x, H)]], "3c4a5e")
    b.fill([[(x, 1130), (x + 3.5, 1130), (x + 3.5, H), (x, H)]], "d8c3c4")
b.save("rail.png")

# 最前面的樱花丛
b = Sheet()
pink = ("a57f9c", "cf9db4", "edc2cd", "fdebea")
leaves(b, heap([(-10, 1180), (90, 1240), (190, 1310)], 11, (44, 74), 16), pink, 11)
leaves(b, heap([(-10, 1290), (120, 1330), (270, 1370)], 10, (46, 72), 12), pink, 12)
leaves(b, heap([(1090, 1200), (1010, 1262), (930, 1330)], 10, (44, 70), 14), pink, 11)
leaves(b, heap([(1090, 1310), (980, 1345), (880, 1376)], 9, (42, 64), 10), pink, 12)
b.save("bush.png")
