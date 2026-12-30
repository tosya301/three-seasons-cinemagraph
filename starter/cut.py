"""一张画 + 几张蒙版 → 能动的图层。

  python starter/cut.py 画.png 蒙版文件夹 starter/我的场景
  python starter/cut.py 画.png 蒙版文件夹 starter/我的场景 --empty 空背景.png

蒙版是和画一样大的黑白图，白的地方归这一层。文件名按从后往前编号：01_hair.png、02_body.png、03_head.png。
只要涂看得见的地方。被前面挡住的部分，这里会顺着头发、衣褶的走向往里接一截。
空背景是同一个地方没有人的画，可以让生图模型画。不给也行，会拿周围的颜色糊上，动作小的时候够用。

做完会得到 background.png、每层一张透明 PNG、一张带坐标的 grid.png 和一份 scene.py，接着去改 scene.py 就行。
"""

import argparse
from pathlib import Path

import cv2, numpy as np

F = np.float32
SCENE = '''"""从后往前，一层一行。先什么都不加，出一张静帧，确认叠回去和原画一样；再一层一层加动作。

坐标看 grid.png，每 100 像素一条线。
"""

from kit import Clock, Fall, Glitter, Head, Lock, Sway, blink

CLOCK = Clock(seconds=12, fps=30, gusts=[(1.4, 2.3, 4.2, 6.2, 1.0), (7.6, 8.4, 9.0, 10.4, 0.55)], toward=180)
BACKGROUND = "background.png"

LAYERS = [
%s]

# 能加的动作（把文件名和坐标换成你的）：
#   身体    move=Sway(fixed=%d, moving=肩膀的高度, shift=(-4, 0), breath=2)
#   头      on="身体.png", move=Head(pivot=(脖子根), turn=-2, shift=(-5, 1))
#   头发    on="头.png", move=Lock([(根), (中间), (梢)], follow=0.2, wave=4)
#   裙摆    on="身体.png", move=Sway(fixed=腰的高度, moving=裙边的高度, shift=(-14, 0), wave=3)
#   眨眼    EYES = blink([(4.7, 4.82)])，再加一层 dict(file="eyes_closed.png", on="头.png", when=EYES["closed"])
#   飘落    在 LAYERS 里插 "fall far"、"fall mid"、"fall front"、"fall near"，再写一行：
#           FALL = Fall(CLOCK, size=(%d, %d), kind="petal")      kind 可以是 petal、leaf、snow
#   水面    在 LAYERS 里插 "glitter"，再写 GLITTER = Glitter(CLOCK, [(x, y, 半径), ...])
'''


def read(p, flag=cv2.IMREAD_COLOR):
    v = cv2.imdecode(np.fromfile(str(p), np.uint8), flag)
    if v is None:
        raise SystemExit(f"读不出这张图：{p}")
    return v.astype(F)


def write(p, v):
    cv2.imencode(".png", np.clip(np.rint(v), 0, 255).astype(np.uint8))[1].tofile(str(p))


def nearest(c, known):
    """known 之外的每个点，换成离它最近的已知点的颜色。"""
    _, lab = cv2.distanceTransformWithLabels((~known).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(known)
    at = np.zeros(lab.max() + 1, np.int64)
    at[lab[ys, xs]] = np.arange(len(ys))
    k = at[lab]
    return c[ys[k], xs[k]]


def spread(c, w, size):
    """只用 w 大的地方的颜色，往四周糊开。"""
    n = d = 0
    for g, q in ((size, 1.0), (size * 4, 1e-2), (size * 16, 1e-4)):
        n = n + q * cv2.GaussianBlur(c * w[..., None], (0, 0), g)
        d = d + q * cv2.GaussianBlur(w, (0, 0), g)
    return n / np.maximum(d, 1e-12)[..., None]


def away(m):
    """每个点离 m 有多远（像素）。"""
    return cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)


def heading(im, ok, front, side, size):
    """每个点的图案朝哪个方向接到前面那层底下去，能接多深（0–1）。头发、褶子顺着自己的走向；看不出走向的地方垂直往里。"""
    b = lambda v, k=size: cv2.GaussianBlur(v.astype(F), (0, 0), k)
    n = np.dstack([cv2.Sobel(b(front, 4), cv2.CV_32F, *d) for d in ((1, 0), (0, 1))])
    n = n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6)  # 垂直往里
    g = cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    x, y = (cv2.Scharr(g, cv2.CV_32F, *d) for d in ((1, 0), (0, 1)))
    xx, xy, yy = b(x * x * ok), b(x * y * ok), b(y * y * ok)
    a = 0.5 * np.arctan2(2 * xy, xx - yy)
    d = np.dstack([-np.sin(a), np.cos(a)])  # 和明暗变化垂直，就是线条的走向
    d = d * np.where((d * n).sum(2, keepdims=True) < 0, -1, 1)
    sure = np.clip((np.hypot(xx - yy, 2 * xy) / np.maximum(xx + yy, 1e-3) - 0.25) / 0.4, 0, 1)[..., None]
    # 钻进去的可以接满；在靠近背景的边上（side）只是并排挨着的，底下多半没有东西，少接一点
    deep = 1 - side[..., None] * sure * (1 - np.clip(((d * n).sum(2, keepdims=True) - 0.1) / 0.4, 0.2, 1))
    d = n + (d - n) * sure
    d = d + n * np.maximum(0.45 - (d * n).sum(2, keepdims=True), 0)  # 和边几乎平行的，也要往里走一点
    return np.dstack([d / np.maximum(np.linalg.norm(d, axis=2, keepdims=True), 1e-6), deep])


def layer(im, m, front, under):
    """切一层。m 是它看得见的地方，front 是挡在它前面的东西。"""
    h, w = m.shape
    box = np.ones((3, 3), np.uint8)
    solid, hid = m > 0.9, front > 0.5
    if not solid.any():
        raise SystemExit("有一张蒙版没有涂白的地方，或者整个被前面的挡住了")
    empty = cv2.morphologyEx((m + front < 0.5).astype(np.uint8), cv2.MORPH_OPEN, box) > 0  # 两层都没有的地方，就是背景
    f, d = away(hid), away(m >= 0.5)
    e = away(empty) / under if empty.any() else np.full((h, w), 9, F)  # 离背景有多远
    ok = solid & (f > 2.5)  # 紧挨着前面那层的一圈带着它的描边色，不拿来接
    ok = ok if ok.any() else solid
    edge = ok & (f < 8)
    way = nearest(heading(im, ok, front, np.clip(2 - 4 * e, 0, 1), max(under / 6, 3)), edge if edge.any() else ok)
    way = cv2.GaussianBlur(way, (0, 0), 5)
    way, deep = way[..., :2] / np.maximum(np.linalg.norm(way[..., :2], axis=2, keepdims=True), 1e-6), way[..., 2] * under

    # 被挡住的每个点，顺着走向一步一步退回去：退到自己身上，就接着画那里的颜色；退到背景上，说明这里本来没有东西
    clean = cv2.GaussianBlur(im * ok[..., None], (0, 0), 1.2) / np.maximum(cv2.GaussianBlur(ok.astype(F), (0, 0), 1.2), 1e-3)[..., None]
    c, a, far = clean.copy(), np.zeros((h, w), F), np.zeros((h, w), F)
    ys, xs = np.nonzero(~ok & ~empty & (d < under))
    p = np.stack([xs, ys], 1).astype(F)
    todo = np.arange(len(xs))
    for i in range(1, under + 4):
        q = np.rint(p[todo]).astype(int)
        p[todo] -= way[q[:, 1], q[:, 0]]
        q = np.rint(p[todo]).astype(int)
        inside = ((q >= 0) & (q < (w, h))).all(1)
        q = np.clip(q, 0, (w - 1, h - 1))
        got = inside & ok[q[:, 1], q[:, 0]]
        k = ys[todo[got]], xs[todo[got]]
        c[k], a[k], far[k] = clean[q[got, 1], q[got, 0]], 1, i
        todo = todo[inside & ~got & ~empty[q[:, 1], q[:, 0]]]
    c = np.where((a > 0)[..., None], c, nearest(c, ok | (a > 0)))
    c = c + (cv2.GaussianBlur(c, (0, 0), 2.5) - c) * np.clip((far - 4) / 20, 0, 1)[..., None]  # 越深越软
    a = np.maximum(a * np.clip((deep - far) / 6, 0, 1), ~ok & (e > 0.6)).astype(F)  # 四周都是自己的，没退回去的点也补上
    a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(under // 5, 2) + 1,) * 2))  # 几块之间的缝合上

    # 看得见的地方原样不动；靠着背景的边缘是半透明的，混进了背景色，换成最近的里面的颜色
    near = cv2.dilate(hid.astype(np.uint8), box).astype(bool)
    c = np.where(near[..., None], c, np.where(solid[..., None], im, nearest(im, solid)))
    # 补的只能藏在前面的东西底下，离它的外轮廓留一点距离，不然它一动就露馅；和本体不连着的不要
    both = (m + front > 0.5).astype(np.uint8)
    inset = cv2.erode(both, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(round(under / 8), 2) + 1,) * 2))
    a = a * inset * np.clip((under - d) / 6, 0, 1)
    _, lab = cv2.connectedComponents(((a > 0.5) | solid).astype(np.uint8))
    a = a * np.isin(lab, np.unique(lab[solid]))
    hide = np.maximum(cv2.GaussianBlur(a, (0, 0), 1.0), cv2.erode(both, box) * (d < 2.5))
    return np.dstack([c, np.maximum(m, hide * (front > 0.02)) * 255])


def background(im, all_, empty):
    out = cv2.dilate((all_ > 0.02).astype(np.uint8), np.ones((9, 9), np.uint8))
    k = cv2.GaussianBlur(out.astype(F), (0, 0), 2.0)[..., None]
    k = np.maximum(k, (all_ > 0.02)[..., None])
    if empty is None:
        z = max(max(im.shape[:2]) // 480, 1)
        s = cv2.resize(im, None, fx=1 / z, fy=1 / z, interpolation=cv2.INTER_AREA).astype(np.uint8)
        q = cv2.resize(out, s.shape[1::-1], interpolation=cv2.INTER_AREA)
        fill = cv2.resize(cv2.inpaint(s, (q > 0).astype(np.uint8), 5, cv2.INPAINT_TELEA), im.shape[1::-1], interpolation=cv2.INTER_CUBIC).astype(F)
    else:  # 生图画出来的空背景颜色总会偏一点，拿没被挡住的地方对一遍
        fill = empty + spread(im - empty, 1 - out.astype(F), 12)
    return im * (1 - k) + fill * k


def grid(im):
    v = cv2.addWeighted(im, 0.75, np.full_like(im, 255), 0.25, 0).astype(np.uint8)
    h, w = v.shape[:2]
    f = max(w, h) / 2400
    for i in range(0, max(w, h), 100):
        k = 2 if i % 500 == 0 else 1
        cv2.line(v, (i, 0), (i, h), (60, 60, 220), k)
        cv2.line(v, (0, i), (w, i), (60, 60, 220), k)
    for y in range(0, h, 200):
        for x in range(0, w, 200):
            cv2.putText(v, f"{x},{y}", (x + 4, y + int(26 * f) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.85 * f, (30, 30, 160), max(round(2 * f), 1), cv2.LINE_AA)
    return v


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("picture")
    a.add_argument("masks", help="放蒙版的文件夹")
    a.add_argument("out", help="新场景的文件夹")
    a.add_argument("--empty", help="同一个地方没有人的背景")
    a.add_argument("--under", type=int, default=0, help="往前面的东西底下最多接多少像素，默认画面长边的 5%%")
    a = a.parse_args()
    im, out = read(a.picture), Path(a.out)
    h, w = im.shape[:2]
    files = sorted(p for p in Path(a.masks).iterdir() if p.suffix.lower() in (".png", ".jpg", ".webp") and not p.name.startswith("."))
    if not files:
        raise SystemExit("蒙版文件夹里没有图")
    M = []
    for p in files:
        m = read(p, cv2.IMREAD_GRAYSCALE) / 255
        if m.shape != (h, w):
            raise SystemExit(f"{p.name} 要和画一样大：{w}×{h}")
        if ((m > 0.02) & (m < 0.98)).mean() < 1e-4:
            m = np.maximum(m, cv2.GaussianBlur(m, (0, 0), 0.7))  # 硬边的蒙版：涂白的一点不动，外面加一圈柔边
        M.append(m)
    seen, front = [], np.zeros((h, w), F)
    for m in reversed(M):  # 从最前面往后算：每层真正看得见多少，前面挡了多少
        seen.append((np.minimum(m, 1 - front), front))
        front = np.minimum(front + m, 1)
    empty = None if a.empty is None else cv2.resize(read(a.empty), (w, h), interpolation=cv2.INTER_AREA)
    out.mkdir(parents=True, exist_ok=True)
    back = background(im, front, empty)
    write(out / "background.png", back)
    write(out / "grid.png", grid(im))
    c = back.copy()
    for p, (m, f) in zip(files, reversed(seen)):
        v = layer(im, m, f, a.under or round(max(w, h) * 0.05))
        write(out / f"{p.stem}.png", v)
        c += (v[..., :3] - c) * v[..., 3:] / 255
        print(f"{p.stem}.png")
    if (out / "scene.py").exists():
        print("scene.py 已经有了，没有动它")
    else:
        lines = "".join(f'    dict(file="{p.stem}.png"),\n' for p in files)
        (out / "scene.py").write_text(SCENE % (lines, h, w, h), encoding="utf8")
    d = np.abs(c - im).max(-1)
    print(f"叠回去和原画比：平均差 {d.mean():.2f}（满分 255），差得明显的点占 {(d > 24).mean() * 100:.2f}%")
