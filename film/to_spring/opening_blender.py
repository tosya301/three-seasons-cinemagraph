"""镜头前那几枝樱花从小花苞一点点打开：用 blossoms_blender.py 的同一批花、同一组随机数，多渲几档没开全的样子。最后一档不渲，直接用 assets/spring/blossoms/。

每一档只改四样：花瓣收拢多少、整朵多大、颜色多深（花苞颜色深，开了才变浅）、花柄多长（花苞贴着枝头，开的时候才伸出来）。位置、朝向、几朵都一样，所以一档一档接得上。

用法：blender -b --python film/to_spring/opening_blender.py -- 输出目录 [缩放=.5] [采样=96] [哪几档…]      写 输出目录/0…12/*.png；输出目录用 work/to_spring/花
"""

import sys
from pathlib import Path

A = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
OUT = Path(A[0])
SCALE = float(A[1]) if len(A) > 1 else 0.5
SPP = int(A[2]) if len(A) > 2 else 96
ONLY = list(map(int, A[3:])) or list(range(13))
sys.dont_write_bytecode = True
sys.argv = ["blossoms_blender", "--", str(OUT), str(SCALE), str(SPP)]
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from film.spring import blossoms_blender as H
from mathutils import Matrix

#       整朵多大、打开几成（0 = 紧紧收着）、颜色（1 = 开全的）、嫩叶多大、花柄多长
STEP = [
    (0.18, 0.0, 0.30, 0.08, 0.26), (0.34, 0.0, 0.36, 0.18, 0.40), (0.50, 0.08, 0.46, 0.32, 0.56),
    (0.64, 0.28, 0.60, 0.48, 0.70), (0.76, 0.52, 0.74, 0.64, 0.82), (0.86, 0.72, 0.86, 0.80, 0.91),
    (0.94, 0.88, 0.95, 0.92, 0.97)
]
STEP = [
    tuple(np.interp(i / 2, range(7), v) for v in zip(*STEP)) for i in range(13)
]  # 中间再各插一档，一档一档混的时候看不出重影
SHUT = -0.45  # blossoms_blender.flower 的 opening 取这个数时花瓣正好收成一个花苞
BOX = {
    "片": (1066, 3040, 0, 600), "左一": (0, 340, 0, 310), "左二": (180, 710, 14, 455), "左三": (560, 1135, 160, 716),
    "左四": (890, 1484, 0, 540), "左五": (1250, 1675, 190, 634), "右一": (1674, 2350, 480, 936),
    "右二": (2545, 3040, 256, 735), "右三": (2616, 3040, 344, 1006)
}  # 每一层在 3040×1040 里占哪一块（x0, x1, y0, y1）
flower, bud, leaf, petal = H.flower, H.bud, H.leaf, H.petal


def grow(me, k, hold=0.0):
    """整朵缩小；hold 是花托底，留在花柄上不动。"""
    me.transform(Matrix.Translation((0, 0, -hold * (1 - k))) @ Matrix.Scale(k, 4))
    me.update()
    return me


add = H.Stage.add
STALK = [1.0]


def short(s, col, me, M):
    """blossoms_blender.py 每加完一朵就加它的花柄。加花柄时把它从枝头那一端缩短，那朵花跟着挪回来。"""
    if me.name.startswith("柄"):
        n = len(me.vertices)
        v = np.empty(n * 3)
        me.vertices.foreach_get("co", v)
        v = v.reshape(-1, 3)
        a, b = v[: n // 2].mean(0), v[n // 2 :].mean(0)
        me.vertices.foreach_set("co", (a + (v - a) * STALK[0]).ravel())
        me.update()
        s.last.matrix_world = Matrix.Translation((b - a) * (STALK[0] - 1)) @ s.last.matrix_world
    s.last = add(s, col, me, M)
    return s.last


H.Stage.add = short


def stage(i):
    k, o, c, lf, STALK[0] = STEP[i]
    H.rng = np.random.default_rng(11)
    H.U = H.rng.uniform
    H.OUT = OUT / str(i)
    H.OUT.mkdir(parents=True, exist_ok=True)
    H.petal = lambda *a, **q: (lambda P, f, u: (P, f, u * c))(*petal(*a, **q))
    H.flower = lambda n, m, op: grow(flower(n, m, SHUT + (op - SHUT) * o), k, 0.28)
    H.bud = lambda n, m: grow(bud(n, m), k**0.8, 0.26)
    H.leaf = lambda n, m: grow(leaf(n, m), lf)
    S = H.build()
    r = S.sc.render
    r.use_border, r.use_crop_to_border = True, False
    for n in S.layers:
        x0, x1, y0, y1 = BOX[n]
        r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = (
            x0 / 3040, x1 / 3040, 1 - y1 / 1040, 1 - y0 / 1040
        )
        S.render(n)
    print("第", i, "档好了", flush=True)


for i in ONLY:
    stage(i)
