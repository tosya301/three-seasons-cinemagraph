"""镜头前那几枝樱花：在 Blender 里搭出真的花，太阳从背后右边照过来，用大光圈镜头拍虚，渲成带透明的几层。

平面画出来的花再怎么抹糊都像贴纸。真镜头虚出来的才会透光、零碎、化得开，所以这里按真的来。
位置用成片像素说话：离镜头 D 米、画面 (x, y) 处的点 = at(x, y, D)。虚多少由光圈定：离镜头 1.2 米的花，一个光点化成约 38 像素的圆。

用法：blender -b --python film/spring/blossoms_blender.py -- 输出目录 [缩放=1] [采样=160] [只渲哪几层…]
"""

import sys, math
from pathlib import Path
import bpy, numpy as np
from mathutils import Vector, Matrix

A = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
OUT = Path(A[0])
SCALE = float(A[1]) if len(A) > 1 else 1.0
SPP = int(A[2]) if len(A) > 2 else 160
ONLY = A[3:]
FILE = {
    "片": "patch", "左一": "left_1", "左二": "left_2", "左三": "left_3", "左四": "left_4", "左五": "left_5", "右一": "right_1",
    "右二": "right_2", "右三": "right_3"
}  # 每一层的文件名，和 common/files.py 里的 BLOSSOM 一样（Blender 自带的 Python 没有 OpenCV，读不了那个文件）
W, H, OX, OY = 3040, 1040, 80, 120
FOCAL, SENSOR, FSTOP = 0.085, 0.036, 13.5  # 比画面左右各多渲 80、上面多 120 像素，风吹着晃也不露边
PX = SENSOR / (FOCAL * W)
rng = np.random.default_rng(11)
U = rng.uniform


def at(x, y, d):
    return Vector(((x + OX - W / 2) * d * PX, d, -(y + OY - H / 2) * d * PX))


lin = lambda h: (
    [
        ((int(h[i : i + 2], 16) / 255 + 0.055) / 1.055) ** 2.4
        if int(h[i : i + 2], 16) > 10
        else int(h[i : i + 2], 16) / 255 / 12.92
        for i in (1, 3, 5)
    ]
    + [1.0]
)


# ── 材料：花瓣薄，光从背后透过来
def petal_material():
    m = bpy.data.materials.new("花瓣")
    m.use_nodes = True
    n, l = m.node_tree.nodes, m.node_tree.links
    n.clear()
    out = n.new("ShaderNodeOutputMaterial")
    mix = n.new("ShaderNodeMixShader")
    mix.inputs[0].default_value = 0.56
    di, tr = n.new("ShaderNodeBsdfDiffuse"), n.new("ShaderNodeBsdfTranslucent")
    at_ = n.new("ShaderNodeAttribute")
    at_.attribute_name = "深浅"
    info = n.new("ShaderNodeObjectInfo")
    for sh, stops in ((di, ("#d67091", "#f3b6c8", "#fce0e8")), (tr, ("#de7098", "#f8bacb", "#ffe7ec"))):
        r = n.new("ShaderNodeValToRGB")
        r.color_ramp.elements[0].position = 0.06
        r.color_ramp.elements[0].color = lin(stops[0])
        r.color_ramp.elements[1].position = 1.0
        r.color_ramp.elements[1].color = lin(stops[2])
        e = r.color_ramp.elements.new(0.36)
        e.color = lin(stops[1])
        l.new(at_.outputs["Fac"], r.inputs[0])
        h = n.new("ShaderNodeHueSaturation")
        h.inputs["Saturation"].default_value = 1.0
        mr = n.new("ShaderNodeMapRange")
        mr.inputs["To Min"].default_value = 0.86
        mr.inputs["To Max"].default_value = 1.06
        l.new(info.outputs["Random"], mr.inputs["Value"])
        l.new(mr.outputs[0], h.inputs["Value"])
        l.new(r.outputs[0], h.inputs["Color"])
        l.new(h.outputs[0], sh.inputs["Color"])
    l.new(di.outputs[0], mix.inputs[1])
    l.new(tr.outputs[0], mix.inputs[2])
    l.new(mix.outputs[0], out.inputs[0])
    return m


def plain(name, col, trans=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n, l = m.node_tree.nodes, m.node_tree.links
    n.clear()
    out = n.new("ShaderNodeOutputMaterial")
    d = n.new("ShaderNodeBsdfDiffuse")
    d.inputs[0].default_value = lin(col)
    t = n.new("ShaderNodeBsdfTranslucent")
    t.inputs[0].default_value = lin(col)
    x = n.new("ShaderNodeMixShader")
    x.inputs[0].default_value = trans
    l.new(d.outputs[0], x.inputs[1])
    l.new(t.outputs[0], x.inputs[2])
    l.new(x.outputs[0], out.inputs[0])
    return m


# ── 形状：单位是“花瓣长 = 1”，花心在原点，花朝 +Z
def petal(wide, cup, notch, nu=13, nv=9):
    k = np.array([0, 0.16, 0.34, 0.55, 0.74, 0.89, 0.97, 1.0])
    w = np.array([0.03, 0.10, 0.21, 0.32, 0.355, 0.30, 0.20, 0.13]) * wide
    u = np.linspace(0.03, 1, nu)[:, None]
    v = np.linspace(-1, 1, nv)[None]
    y = v * np.interp(u, k, w)
    x = u * (1 - 0.05 * v**2 * u**3) - notch * u**7 * np.exp(-((y / 0.055) ** 2))
    z = cup * (-0.10 * u + 0.46 * u * u) + 0.42 * y * y + 0.035 * np.sin(5 * u + 3 * v + U(0, 6)) * u
    P = np.stack([x, y, z], -1).reshape(-1, 3)
    f = [
        (i * nv + j, i * nv + j + 1, (i + 1) * nv + j + 1, (i + 1) * nv + j)
        for i in range(nu - 1)
        for j in range(nv - 1)
    ]
    return P, f, np.repeat(u, nv, 1).ravel()


def rot(a, ax):
    return np.array(Matrix.Rotation(a, 3, ax))


def tube(p, q, r0, r1, n=6):
    p, q = np.array(p, float), np.array(q, float)
    d = (q - p) / max(np.linalg.norm(q - p), 1e-9)
    a = np.cross(d, [0, 0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(d, a)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)[:, None]
    ring = lambda c, r: c + r * (np.cos(t) * a + np.sin(t) * b)
    return np.r_[ring(p, r0), ring(q, r1)], [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]


def ball(c, r):
    v = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)], float) * r + c
    return v, [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]


def mesh(name, parts, mats):
    V, Fc, mi, sh = [], [], [], []
    o = 0
    for P, f, m, s in parts:
        V.append(P)
        Fc += [tuple(i + o for i in q) for q in f]
        mi += [m] * len(f)
        sh.append(np.broadcast_to(s, (len(P),)))
        o += len(P)
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.concatenate(V).tolist(), [], Fc)
    me.polygons.foreach_set("material_index", mi)
    me.polygons.foreach_set("use_smooth", [True] * len(Fc))
    a = me.attributes.new("深浅", "FLOAT", "POINT")
    a.data.foreach_set("value", np.concatenate(sh).astype(np.float32))
    [me.materials.append(m) for m in mats]
    me.update()
    return me


def flower(name, mats, opening):
    """opening：1 全开，.5 半开。"""
    parts = []
    lift = math.radians(14 + 48 * (1 - opening))
    base = U(0, 72)
    for i in range(5):
        P, f, u = petal(U(1.02, 1.18), U(0.55, 0.95) * (1.35 - 0.6 * opening), U(0.12, 0.17))
        P = P * U(0.94, 1.05)
        M = (
            rot(math.radians(base + i * 72 + U(-7, 7)), "Z")
            @ rot(-lift * U(0.7, 1.3), "Y")
            @ rot(U(-0.14, 0.14), "X")
        )
        parts.append((P @ M.T + [0, 0, 0.012 * i], f, 0, u))
    for i in range(20):
        a, e, r = U(0, 2 * np.pi), math.radians(U(38, 80)), U(0.34, 0.52)
        q = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]) * r
        parts += [(*tube([0, 0, 0.02], q, 0.006, 0.005, 3), 1, 0.3), (*ball(q, 0.022), 2, 0.3)]
    parts += [(*tube([0, 0, 0.05], [0, 0, -0.30], 0.10, 0.055), 3, 0.1)]
    return mesh(name, parts, mats)


def bud(name, mats):
    t = np.linspace(0, 1, 9)[:, None]
    a = np.linspace(0, 2 * np.pi, 12, endpoint=False)[None]
    r = 0.24 * np.sin(np.pi * t**0.8) * (1 + 0.06 * np.cos(5 * a))
    P = np.stack([r * np.cos(a), r * np.sin(a), np.repeat(t * 0.72, 12, 1)], -1).reshape(-1, 3)
    f = [
        (i * 12 + j, i * 12 + (j + 1) % 12, (i + 1) * 12 + (j + 1) % 12, (i + 1) * 12 + j)
        for i in range(8)
        for j in range(12)
    ]
    return mesh(
        name,
        [
            (P, f, 0, np.repeat(0.12 + 0.5 * t, 12, 1).ravel()),
            (*tube([0, 0, 0.16], [0, 0, -0.26], 0.15, 0.055), 3, 0.1),
        ],
        mats,
    )


def leaf(name, mats):
    u = np.linspace(0, 1, 12)[:, None]
    v = np.linspace(-1, 1, 5)[None]
    w = 0.23 * np.sin(np.pi * u**0.75) ** 0.9
    P = np.stack(
        [np.repeat(u, 5, 1), v * w, 0.30 * np.abs(v) * w * 2 - 0.35 * u * u + 0.02 * np.sin(14 * u)], -1
    ).reshape(-1, 3)
    f = [(i * 5 + j, i * 5 + j + 1, (i + 1) * 5 + j + 1, (i + 1) * 5 + j) for i in range(11) for j in range(4)]
    return mesh(name, [(P, f, 0, 0.5)], [mats])


# ── 一簇：从枝头那一点散出几根花柄，每根顶着一朵
def face(axis, spin):
    q = Vector(axis).normalized().to_track_quat("Z", "Y")
    return q.to_matrix().to_4x4() @ Matrix.Rotation(spin, 4, "Z")


def setup():
    """空场景，Cycles 渲染，透明底。颜色原样输出，不要电影感的压暗：后面要和手绘的画面合在一起。"""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    p = bpy.context.preferences.addons["cycles"].preferences
    p.kernel_optimization_level = "OFF"  # 不然每个新场景先编译好几分钟
    for kind in ("METAL", "OPTIX", "CUDA", "HIP"):  # 有显卡就用显卡，没有就用处理器
        try:
            p.compute_device_type = kind
        except TypeError:
            continue
        p.get_devices()
        for d in p.devices:
            d.use = d.type == kind
        s.cycles.device = "GPU"
        break
    s.cycles.samples = SPP
    s.cycles.use_adaptive_sampling = True
    s.cycles.use_denoising = True
    s.render.use_persistent_data = True
    s.render.resolution_x, s.render.resolution_y = int(W * SCALE), int(H * SCALE)
    s.render.resolution_percentage = 100
    s.render.film_transparent = True
    s.render.image_settings.file_format = "PNG"
    s.render.image_settings.color_mode = "RGBA"
    s.display_settings.display_device = "sRGB"
    s.view_settings.view_transform = "Standard"
    s.view_settings.look = "None"
    return s


class Stage:
    def __init__(s):
        s.sc = setup()
        s.sc.render.image_settings.color_depth = "16"
        s.sc.cycles.max_bounces = 7
        s.sc.cycles.transmission_bounces = 5
        s.sc.cycles.diffuse_bounces = 5
        P = petal_material()
        K = [P, plain("花丝", "#f3c6cc", 0.4), plain("花药", "#e8c27a"), plain("花萼", "#7a3346")]
        s.stem = plain("花柄", "#8a4a4a")
        s.full = [flower(f"花{i}", K, o) for i, o in enumerate((1.0, 0.96, 0.92, 0.88, 1.0, 0.84))]
        s.half = [flower(f"半开{i}", K, o) for i, o in enumerate((0.55, 0.42, 0.66))]
        s.buds = [bud(f"苞{i}", K) for i in range(2)]
        s.leaves = [
            leaf(f"叶{i}", m) for i, m in enumerate((plain("嫩叶", "#a99a4a", 0.5), plain("铜叶", "#a4704a", 0.5)))
        ]
        s.layers = {}
        c = bpy.data.cameras.new("镜头")
        c.lens, c.sensor_width, c.sensor_fit = FOCAL * 1000, SENSOR * 1000, "HORIZONTAL"
        c.dof.use_dof = True
        c.dof.focus_distance = 90.0
        c.dof.aperture_fstop = FSTOP
        c.dof.aperture_blades = 0
        c.clip_start = 0.05
        o = bpy.data.objects.new("镜头", c)
        o.matrix_world = Matrix.Rotation(math.pi / 2, 4, "X")
        s.sc.collection.objects.link(o)
        s.sc.camera = o
        s.light()

    def light(s):
        """太阳在画面里偏右、刚出山头：主光从花的背后右边来；背后的天右边金、左边蓝紫；镜头这一侧只有很弱的冷光。"""
        L = bpy.data.lights.new("太阳", "SUN")
        L.energy = 4.6
        L.angle = math.radians(5)
        L.color = (1.0, 0.88, 0.76)
        o = bpy.data.objects.new("太阳", L)
        d = Vector((0.58, 0.74, 0.36)).normalized()
        o.matrix_world = d.to_track_quat("Z", "Y").to_matrix().to_4x4()
        s.sc.collection.objects.link(o)
        w = bpy.data.worlds.new("天")
        s.sc.world = w
        w.use_nodes = True
        n, l = w.node_tree.nodes, w.node_tree.links
        n.clear()
        out, bg, tc, sep = (
            n.new("ShaderNodeOutputWorld"),
            n.new("ShaderNodeBackground"),
            n.new("ShaderNodeTexCoord"),
            n.new("ShaderNodeSeparateXYZ"),
        )
        l.new(tc.outputs["Generated"], sep.inputs[0])
        mix = lambda a, b, f: (
            lambda m: (
                setattr(m, "data_type", "RGBA"),
                l.new(f, m.inputs[0]),
                [
                    m.inputs[i].__setattr__("default_value", v) if not hasattr(v, "links") else l.new(v, m.inputs[i])
                    for i, v in ((6, a), (7, b))
                ],
                m.outputs[2],
            )[-1]
        )(n.new("ShaderNodeMix"))

        def ramp(sock, a, b):
            r = n.new("ShaderNodeMapRange")
            r.interpolation_type = "SMOOTHSTEP"
            r.inputs[1].default_value, r.inputs[2].default_value = a, b
            l.new(sock, r.inputs[0])
            return r.outputs[0]

        back = mix((0.52, 0.60, 0.86, 1), (1.25, 0.98, 0.74, 1), ramp(sep.outputs[0], -0.55, 0.55))
        front = mix((0.62, 0.62, 0.76, 1), back, ramp(sep.outputs[1], -0.35, 0.45))
        l.new(mix(front, (0.98, 0.90, 1.02, 1), ramp(sep.outputs[2], 0.1, 0.95)), bg.inputs[0])
        bg.inputs[1].default_value = 0.92
        l.new(bg.outputs[0], out.inputs[0])

    def layer(s, n):
        if n not in s.layers:
            s.layers[n] = bpy.data.collections.new(n)
            s.sc.collection.children.link(s.layers[n])
        return s.layers[n]

    def add(s, col, me, M):
        o = bpy.data.objects.new(me.name, me)
        o.matrix_world = M
        col.objects.link(o)
        return o

    def umbel(s, name, x, y, d, n, size=0.0158, spread=1.0, down=0.55, halves=0.22, buds=1, leaves=1):
        """(x,y)：花柄散开的那一点；size：花瓣长（米）；spread：花柄多长。"""
        col = s.layer(name)
        P0 = at(x, y, d)
        a0 = U(0, 6.28)
        for i in range(n + buds):
            a = a0 + i * 6.283 / max(n + buds, 1) * 1.05 + U(-0.35, 0.35)
            v = Vector((math.cos(a) * U(0.75, 1.05), U(-0.55, 0.35), math.sin(a) * 0.85 - down)).normalized()
            L = size * spread * U(0.95, 1.55)
            q = P0 + v * L
            isb = i >= n
            ax = v * (0.62 if not isb else 1.2) + Vector((U(-0.35, 0.35), -0.85 if not isb else -0.1, U(-0.30, 0.40)))
            sz = size * U(0.90, 1.10)
            me = s.buds[i % 2] if isb else (s.half[rng.integers(3)] if U(0, 1) < halves else s.full[rng.integers(6)])
            s.add(col, me, Matrix.Translation(q) @ face(ax, U(0, 6.28)) @ Matrix.Scale(sz, 4))
            e = q - Vector(ax).normalized() * sz * 0.28
            V, f = tube(P0, e, size * 0.045, size * 0.035, 5)
            s.add(col, mesh("柄", [(V, f, 0, 0.1)], [s.stem]), Matrix())
        for i in range(leaves):
            a = U(-2.6, -0.5)
            v = Vector((math.cos(a), U(-0.4, 0.1), math.sin(a) * 0.8 + 0.35)).normalized()
            s.add(
                col,
                s.leaves[rng.integers(2)],
                Matrix.Translation(P0)
                @ Matrix.Rotation(-math.atan2(v.z, v.x), 4, "Y")
                @ Matrix.Rotation(U(0.5, 1.7), 4, "X")
                @ Matrix.Scale(size * U(1.5, 2.0), 4),
            )

    def render(s, n):
        for k, c in s.layers.items():
            c.hide_render = k != n and n != "全部"
        s.sc.render.filepath = str(OUT / f"{FILE[n]}.png")
        bpy.ops.render.render(write_still=True)


# 每一簇：层名、枝头位置、离镜头多远、几朵。位置都落在 bare_branches.py 的枝头上
SPRAY = [
    ("左一", 40, -26, 1.15, 3, {}), ("左二", 366, 84, 1.12, 4, {}), ("左三", 736, 176, 1.20, 3, dict(size=0.0150)),
    ("左三", 790, 344, 1.04, 4, {}), ("左四", 1062, -20, 1.15, 3, {}), ("左四", 1166, 182, 1.10, 4, {}),
    ("左五", 1390, 256, 1.16, 3, {}), ("右一", 1974, 520, 0.92, 4, dict(size=0.0168, buds=2)),
    ("右一", 1806, 506, 1.30, 1, dict(size=0.0140, leaves=0)), ("右二", 2756, 318, 1.00, 4, {}),
    ("右三", 2872, 560, 0.86, 4, dict(size=0.0165))
]
MASS = [
    [(1270, -130), (1360, -40), (1480, 10), (1620, 34), (1760, 60), (1890, 76), (1980, 40), (2060, -40), (2110, -130)],
    [(2800, -150), (2806, -30), (2850, 100), (2900, 190), (3010, 240), (3010, -150)]
]
TOPS = [
    (2236, -196), (2420, -226), (2600, -222), (2724, -180)
]  # 右上角那一大片分两块，中间是日出，只从画面上边垂下来几朵


def inside(p, poly):
    x, y = p
    r = False
    for (a, b), (c, d) in zip(poly, poly[1:] + poly[:1]):
        if (b > y) != (d > y) and x < (c - a) * (y - b) / (d - b) + a:
            r = not r
    return r


def build():
    S = Stage()
    for n, x, y, d, k, kw in SPRAY:
        S.umbel(n, x, y, d, k, **kw)
    pts = []
    for _ in range(6000):
        p = (U(1250, 3000), U(-150, 260))
        if any(inside(p, m) for m in MASS) and all(math.hypot(p[0] - q[0], (p[1] - q[1]) * 1.15) > 66 for q in pts):
            pts.append(p)
    for i, (x, y) in enumerate(pts + TOPS):
        S.umbel(
            "片", x, y - 26, U(0.62, 0.92), 3, size=0.0135, spread=1.0, halves=0.3, buds=int(U(0, 1) < 0.4),
            leaves=int(U(0, 1) < 0.30)
        )
    print("那一大片", len(pts), "簇")
    return S


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    S = build()
    [S.render(n) for n in (ONLY or [*S.layers])]
