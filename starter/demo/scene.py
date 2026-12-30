"""示例场景：谁在哪一层、怎么动，都写在这里。

坐标是图上的像素，左上角是 (0, 0)。时间都是秒。
"""

import numpy as np
from kit import Clock, Fall, Glitter, Head, Lock, Sway, blink

# 12 秒一圈，两阵风，往左吹（180 度）。五个数：开始、吹满、开始停、停住、多大
CLOCK = Clock(seconds=12, fps=30, gusts=[(1.4, 2.3, 4.2, 6.2, 1.0), (7.6, 8.4, 9.0, 10.4, 0.55)], toward=180)
BACKGROUND = "background.png"

EYES = blink([(4.7, 4.82), (9.9, 10.0)])  # 眨两次眼，都在风停下来的时候

HEAD = Head(pivot=(668, 560), turn=-2.2, shift=(-6, 1.5))

# 画里连在一起的两束（右边的 3 和 4、5 和 6）用同一个动作，连着的地方才不会错开
RIGHT_IN = Lock([(850, 607), (911, 715), (953, 866), (904, 968)], follow=0.10, wave=4)
RIGHT_OUT = Lock([(850, 607), (930, 715), (999, 856), (944, 932)], follow=0.12, wave=5)

# 从后往前写。每层一张透明 PNG，和背景一样大
LAYERS = [
    "glitter",
    "fall far",
    dict(file="tree.png", move=Sway(fixed=1250, moving=300, shift=(-9, 2), wave=2.0)),
    dict(file="rail.png"),
    # 右边的头发，往下垂，风里往左后方飘一点
    dict(file="hair_right_1.png", on="head.png", move=Lock([(850, 629), (875, 723), (876, 834)], follow=0.10, wave=4)),
    dict(file="hair_right_2.png", on="head.png", move=Lock([(850, 607), (900, 700), (925, 810), (873, 910)], follow=0.12, wave=4)),
    dict(file="hair_right_3.png", on="head.png", move=RIGHT_IN),
    dict(file="hair_right_4.png", on="head.png", move=RIGHT_IN),
    dict(file="hair_right_5.png", on="head.png", move=RIGHT_OUT),
    dict(file="hair_right_6.png", on="head.png", move=RIGHT_OUT),
    # 左边的头发，本来就在飘，一束一层，各飘各的
    dict(file="hair_left_1.png", on="head.png", move=Lock([(425, 788), (290, 890), (187, 938)], follow=0.55, wave=11)),
    dict(file="hair_left_2.png", on="head.png", move=Lock([(530, 660), (372, 825), (198, 904)], follow=0.50, wave=9)),
    dict(file="hair_left_3.png", on="head.png", move=Lock([(535, 594), (426, 678), (312, 801), (125, 825)], follow=0.46, wave=8)),
    dict(file="hair_left_4.png", on="head.png", move=Lock([(480, 585), (345, 658), (231, 661), (167, 594)], follow=0.40, wave=11)),
    dict(file="hair_left_5.png", on="head.png", move=Lock([(471, 574), (359, 626), (257, 585), (266, 495)], follow=0.22, wave=11)),
    dict(file="hair_left_6.png", on="head.png", move=Lock([(537, 552), (416, 614), (290, 708), (99, 744)], follow=0.44, wave=8)),
    dict(file="hair_left_7.png", on="head.png", move=Lock([(497, 444), (436, 554), (315, 616), (154, 737)], follow=0.40, wave=8)),
    dict(file="hair_back_right.png", on="head.png", move=Lock([(759, 517), (820, 600), (870, 700)], follow=0.04, wave=1.5)),
    dict(file="hair_back_left.png", on="head.png"),
    dict(file="body.png", move=Sway(fixed=1350, moving=560, shift=(-4, 0), breath=2.0)),
    dict(file="head.png", on="body.png", move=HEAD),
    dict(file="eyes_half.png", on="head.png", when=EYES["half"]),
    dict(file="eyes_closed.png", on="head.png", when=EYES["closed"]),
    dict(file="hair_front.png", on="head.png", move=Lock([(685, 510), (654, 590), (588, 751)], follow=0.16, wave=4)),
    "fall mid",
    "fall front",
    dict(file="bush.png", move=Sway(fixed=1400, moving=1110, shift=(-10, 2), wave=3.0)),
    "fall near",
]

FALL = Fall(CLOCK, size=(1080, 1350), kind="petal", amount=1.0, drift=90, keep=(480, 330, 780, 560))

r = np.random.default_rng(5)
GLITTER = Glitter(CLOCK, [(x, y, 1.2 + (y - 530) / 260) for x, y in zip(r.uniform(0, 470, 70), 536 + 560 * r.random(70) ** 1.6)])
