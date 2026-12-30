"""秋：逐帧合成。背景照原片自己动，只把人换掉。

每一帧：原片放大两倍的画面 → 擦掉原来的人、补上露出来的背景 → 新人物几层跟着量好的动作变形（左边长头发由 strands.py 一缕一缕现画，右边长头发由 locks.py 拆成几缕各自弯）→ 飞过她身前的叶子盖回最上面。

用法：python -m film.autumn.scene 静帧 0 165 480      每帧一张 PNG，写到 work/autumn/预览/
      python -m film.autumn.scene 全片                写 work/autumn/人物.npy（只有人物周围那一块）
背景和飞叶只和原片有关，第一次算好存成 底_景.npy、底_叶.npy，再跑只要二三十秒。改了擦除、补背景、取叶子的代码，要先删掉这两个文件和 底_好.txt。
"""

import cv2, numpy as np, sys, os, json
from pathlib import Path
from film.common.motion import *
from film.common.face import Face, TX0, TY0, TX1, TY1
from film.common.strands import Strands, shoulder, trim
from film.common.locks import Locks, ORDER, split
from film.common.files import AUTUMN, figure, write

NEW = (*ORDER, "中", "丝", "摆后", "左发", "主体", "衣摆")  # 从后到前。左发是现画的，其余是生成的图拆出来的
OLD = {
    "右": "右_旧", "丝": "丝_旧", "左下": "左下_旧", "左上": "左上_旧", "主体_旧": "主体_旧", "蝴蝶结": "主体_旧", "呆毛": "主体_旧", "衣摆": "衣摆_旧"
}
W2, H2 = (RX1 - RX0) * 2, (RY1 - RY0) * 2
el = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def box_of(a, ts, pad):
    y, x = np.where(a > 0)
    x0, x1, y0, y1 = (
        x.min() / ts + 400 - pad[0],
        x.max() / ts + 400 + pad[1],
        y.min() / ts + 480 - pad[2],
        y.max() / ts + 480 + pad[3],
    )
    return max(RX0, int(x0)), max(RY0, int(y0)), min(RX1, int(np.ceil(x1))), min(RY1, int(np.ceil(y1)))


N, TAIL = 840, 20


def fade(t):
    w = np.clip((t - (N - TAIL) + 1) / (TAIL + 1), 0, 1)
    return float(w * w * (3 - 2 * w))


# 落到头上的那片枫叶：每隔几帧它的中心（整幅 2 倍图的像素）
LT = np.float32(
    [(424, 1608, 969), (429, 1578, 1019), (433, 1557, 1057), (437, 1538, 1089), (441, 1519, 1127), (444, 1499, 1152), (448, 1492, 1162), (460, 1492, 1158), (600, 1492, 1158), (620, 1500, 1155), (636, 1500, 1152), (641, 1490, 1127), (644, 1475, 1108), (647, 1457, 1095), (650, 1451, 1071), (653, 1428, 1048), (656, 1407, 1018), (660, 1366, 977), (664, 1330, 930)]
)
FLY = json.loads(
    (Path(__file__).parent / "flying_leaves.json").read_text()
)  # 真的飞过她身前的叶子：[帧, x, y]，人物区 2 倍图的像素


def at(T, t, more=2):
    T = np.float32(T)
    if not T[0, 0] - more <= t <= T[-1, 0] + more:
        return None
    0 if t < T[0, 0] else -2
    k = min(len(T) - 1, 4)
    v = (
        (T[k, 1:] - T[0, 1:]) / (T[k, 0] - T[0, 0])
        if t < T[0, 0]
        else (T[-1, 1:] - T[-1 - k, 1:]) / (T[-1, 0] - T[-1 - k, 0])
    )
    e = T[0] if t < T[0, 0] else T[-1]
    return (
        e[1:] + v * (t - e[0])
        if t < T[0, 0] or t > T[-1, 0]
        else np.array([np.interp(t, T[:, 0], T[:, 1]), np.interp(t, T[:, 0], T[:, 2])])
    )


class Scene:
    def __init__(s, S, q=4):
        s.q = q
        s.M = Motion()
        s.src = np.load(Path(S) / "原片.npy", mmap_mode="r")
        s.face = Face()
        s.lay = figure("秋")
        s.old = dict(np.load(Path(S) / "旧人物.npz"))
        f = Path(S) / "底图.npz"
        s.st = dict(np.load(f)) if f.exists() else None
        f = Path(S) / "光斑.npz"
        s.sp = dict(np.load(f)) if f.exists() else None
        # 包的右边、下摆底下：原片里从头到尾都是干净背景，旧头发没伸进去过。这两处只贴着旧轮廓擦一圈，其余保留当帧画面（光影、虚焦的叶子才对得上）
        from film.autumn import layers as FC

        off = np.zeros(
            s.old["衣摆_实"].shape, np.uint8
        )  # 旧蒙版在外套右下角、下摆左角多圈了十几个像素的背景，按量好的真轮廓切掉
        for q in FC.outside(np.array(s.src[0][960:2168, 800:2008]), 1.0):
            cv2.fillPoly(off, [np.int32(np.rint((np.array(q) - [128, -32]) * 16))], 1, 0, 4)
        for n in ("主体_旧", "衣摆"):
            s.old[n + "_窄"] = cv2.dilate(s.old[n + "_实"] * (1 - off), el(3))
        v = np.s_[755 + 32 : 830 + 32, 430 - 128 : 510 - 128]
        g = s.old["景"][v].astype(np.uint8)
        s.old["景"] = s.old["景"].copy()
        s.old["景有"] = s.old["景有"].copy()
        s.old["景"][v] = cv2.inpaint(
            np.ascontiguousarray(g), (s.old["景有"][v] == 0).astype(np.uint8), 3, cv2.INPAINT_TELEA
        )
        s.old["景有"][v] = 1  # 围巾和头发中间露出的那块海面：有几十个像素哪一帧都没露出过干净背景，从旁边接过来
        s.old["尖"] = cv2.ellipse(
            np.zeros(s.old["衣摆_实"].shape, np.uint8), (418 - 128, 993 + 32), (22, 30), 0, 0, 360, 255, -1
        )  # 旧裙子左边的尖角比量到的动作多甩几个像素，在这一圈里顺着连着的深色往外擦
        s.old["尖2"] = cv2.ellipse(
            np.zeros(s.old["衣摆_实"].shape, np.uint8), (411 - 128, 1076 + 32), (17, 13), 0, 0, 360, 255, -1
        )  # 裙子最左下的浅色尖角，第 217–223 帧甩得更远
        q = np.zeros(s.old["衣摆_实"].shape, np.uint8)
        q[1132 + 32 :, 985 - 128 : 1045 - 128] = 1
        s.old["主体_旧_窄"] = np.maximum(
            s.old["主体_旧_窄"], cv2.dilate(s.old["主体_旧_实"] * (1 - off), el(10)) * q
        )  # 右下丝带的尖角，第 344–354 帧比量到的宽几个像素
        q = np.zeros(s.old["衣摆_实"].shape, np.uint8)
        q[925 + 32 : 1002 + 32, 1074 - 128 : 1132 - 128] = 1
        s.old["主体_旧_窄"] = np.maximum(
            s.old["主体_旧_窄"], cv2.dilate(s.old["主体_旧_实"] * (1 - off), el(13)) * q
        )  # 包的右边和右下角的小钩，有时比量到的多摆 5–8 个像素（254–276、673 帧前后）；那里是一片平的墙，可以擦宽一点
        m = np.zeros(s.old["衣摆_实"].shape, np.uint8)
        s.old["摆底"] = cv2.fillPoly(
            m,
            [np.int32([(646, 872), (418, 872), (412, 862), (396, 862), (352, 880), (340, 960), (340, 1012), (646, 1012)])- np.int32([128, -32])],
            255
        )
        s.z3 = np.zeros((H2, W2), bool)
        s.z3[888:966, 520:616] = True
        s.z1 = (
            cv2.fillPoly(
                np.zeros((H2, W2), np.uint8),
                [np.int32([(990, 808), (1190, 808), (1190, H2), (800, H2), (800, 1040), (990, 960)])],
                1,
            )
            > 0
        )
        s.z4 = (
            cv2.fillPoly(
                np.zeros((H2, W2), np.uint8), [np.int32([(330, 1008), (530, 1008), (530, 1060), (330, 1042)])], 1
            )
            > 0
        )  # 裙角上方、栏杆上沿以上是会晃的树丛：不能当成不动的背景盖上去，也只贴着旧轮廓擦一圈
        s.lay.update(split(s.lay["右"]))
        s.lay["主体"] = trim(s.lay["主体"])
        s.lay["衣摆"] = shoulder(s.lay["衣摆"])
        s.sea = dict(np.load(Path(S) / "海面.npz"))
        pad = {
            **{n: (36, 14, 14, 16) for n in (*ORDER, "中", "丝")},
            "主体": (22, 12, 18, 14),
            "衣摆": (38, 8, 28, 12),
            "摆后": (38, 8, 28, 12),
        }
        s.box = {n: box_of(s.lay[n][..., 3], 4, pad[n]) for n in NEW if n != "左发"}
        s.hair = Strands(s.M)
        s.locks = Locks(s.M, s.hair)
        s.S = Path(S)
        f = s.S / "底_好.txt"
        s.cache = [np.load(s.S / f"底_{n}.npy", mmap_mode="r") for n in ("景", "叶")] if f.exists() else None

    def warp(s, tex, d, b, q, ts, flag=cv2.INTER_CUBIC):
        mx, my = maps(d, *b, q, 400, 480, ts)
        return cv2.remap(tex, mx, my, flag, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def clean(s, t, I, inv):
        """擦掉旧人物。返回（干净背景，旧人物的预测画面，预测有效的地方）。"""
        R = (RX0, RY0, RX1, RY1)
        era = np.zeros((H2, W2), np.uint8)
        nar = era.copy()
        pred = np.zeros((H2, W2, 3), np.float32)
        pv = np.zeros((H2, W2), np.float32)
        o = s.old
        for n in ("右", "丝", "左下", "左上", "主体_旧", "蝴蝶结", "呆毛", "衣摆"):
            d = inv[OLD[n]]
            if n in ("呆毛", "蝴蝶结"):  # 这两样在原片里自己还会晃
                v = s.M.z[n][t]
                r = s.M.z["头参"][int(n == "蝴蝶结")][t]
                d = d - (v - r)[None, None]
            mx, my = maps(d, *R, 2, 400, 480, 2)
            m = cv2.remap(o[n + "_擦"], mx, my, cv2.INTER_LINEAR)
            era = np.maximum(era, m)
            if n + "_窄" in o:
                q = cv2.remap(o[n + "_窄"], mx, my, cv2.INTER_LINEAR)
                nar = np.maximum(nar, q)
                sk = q > 40 if n == "主体_旧" else sk
            if n == "主体_旧":
                tip = cv2.remap(o["尖"], mx, my, cv2.INTER_LINEAR) > 127
                tip2 = cv2.remap(o["尖2"], mx, my, cv2.INTER_LINEAR) > 127 if 217 <= t <= 223 else None
            if n == "衣摆":
                z2 = cv2.remap(o["摆底"], mx, my, cv2.INTER_LINEAR) > 127
                zn = s.z1 | z2 | s.z4
            a = cv2.remap(o[n + "_实"], mx, my, cv2.INTER_LINEAR).astype(np.float32) / 255
            c = cv2.remap(o["图"], mx, my, cv2.INTER_LINEAR).astype(np.float32)
            pred = pred * (1 - a[..., None]) + c * a[..., None]
            pv = np.maximum(pv, a)
        If = I.astype(np.float32)
        x0, y0 = (400 - RX0) * 2, (RY0 - 480) * 2
        ph = np.zeros((H2, W2, 3), np.float32)
        pw = np.zeros((H2, W2), np.float32)
        hh = min(H2, 1284 - y0)
        ph[:hh, x0 : x0 + 1208] = o["景"][y0 : y0 + hh]
        pw[:hh, x0 : x0 + 1208] = o["景有"][y0 : y0 + hh]
        solid = np.zeros((H2, W2), bool)
        if s.st is not None:
            q = s.st["有"] > 0
            ph[q] = s.st["底"][q]
            pw[q] = 1
            solid = (s.st["有"] == 1) & ~s.z4
        if s.sp is not None:  # 羽毛旁边的浅蓝光斑：整块换成对齐过的干净背景
            x, y, x1, y1 = s.sp["框"]
            pt = cv2.warpAffine(
                s.sp["底"],
                s.sp["变形"][t],
                (int(x1 - x), int(y1 - y)),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            ).astype(np.float32)
            sw = s.sp["权"].astype(np.float32) / 255
            lv = If[y:y1, x:x1]
            yl = ((lv[..., 2] - lv[..., 0] > 100) & (lv[..., 1] - lv[..., 0] > 40)).astype(np.uint8)
            sw = sw * (
                1
                - cv2.GaussianBlur(
                    cv2.dilate(cv2.morphologyEx(yl, cv2.MORPH_OPEN, el(1)), el(3)).astype(np.float32), (0, 0), 1.2
                )
            )
            q = sw > 0.02
            ph[y:y1, x:x1][q] = pt[q]
            pw[y:y1, x:x1][q] = 1
        hole = np.where(zn, nar, era) > 40
        g = np.abs(cv2.GaussianBlur(If, (0, 0), 0.8) - ph).max(2)
        red = (If[..., 2] - If[..., 0] > 60) & (If[..., 2] - If[..., 1] > 18)
        ex = (cv2.dilate(hole.astype(np.uint8), el(11)) > 0) & ~hole & (pw > 0) & (g > 26) & ~red
        leaf = cv2.dilate(cv2.morphologyEx((red & (g > 30)).astype(np.uint8), cv2.MORPH_OPEN, el(2)), el(5)) > 0
        leaf &= If.min(2) < 150
        leaf[700:762, 326:414] |= 208 <= t <= 212
        ex |= (cv2.dilate(hole.astype(np.uint8), el(12)) > 0) & solid
        hole |= (cv2.dilate(ex.astype(np.uint8), el(1)) > 0) & ~leaf & ~zn  # 擦漏的旧发丝：和干净背景对不上的也擦掉
        # 下摆底下：裙子上沿、下摆掀开后露出来的旧外套黑边，比量到的动作多走几个像素。顺着黑线再擦一点
        dk = (
            (If.max(2) < 68)
            & ~hole
            & (
                s.z3
                | (z2 & (cv2.dilate(sk.astype(np.uint8), el(8)) > 0))
                | (s.z4 & (cv2.dilate(sk.astype(np.uint8), el(4)) > 0))
            )
        ).astype(np.uint8)
        cur = hole.astype(np.uint8)
        k3 = np.ones((3, 3), np.uint8)
        bx = np.s_[860:1064, 380:660]
        c = cur[bx]
        e = dk[bx]
        for i in range(45):
            c = c | (cv2.dilate(c, k3) & e)
        hole[bx] |= cv2.dilate(((c > 0) & ~hole[bx]).astype(np.uint8), el(3)) > 0
        # 裙子左边的深色尖角、最左下的浅色尖角：都要和已经擦掉的范围连着才擦，不然旁边背景叶子的黑线也会被带掉
        c = hole.astype(np.uint8)
        e = (tip & (If.max(2) < 72)).astype(np.uint8)
        bt = np.s_[900:1060, 370:470]
        u = c[bt]
        for i in range(12):
            u = u | (cv2.dilate(u, k3) & e[bt])
        hole[bt] |= cv2.dilate(((u > 0) & ~hole[bt]).astype(np.uint8), el(3)) > 0
        if tip2 is not None:
            th = tip2 & (cv2.morphologyEx(cv2.GaussianBlur(If.mean(2), (0, 0), 0.7), cv2.MORPH_BLACKHAT, el(6)) > 34)
            lb = cv2.connectedComponents(th.astype(np.uint8))[1]
            q = np.unique(lb[th & (cv2.dilate(hole.astype(np.uint8), el(2)) > 0)])
            hole |= cv2.dilate(np.isin(lb, q[q > 0]).astype(np.uint8), el(3)) > 0
        # 旧裙子上沿：擦的边正好切在黑线外侧的虚边上，会留一串小黑点。紧贴着、又明显比外面暗的，再擦掉一圈
        v = np.where(hole, 0, If.max(2)).astype(np.float32)
        rg = (
            ~hole
            & (cv2.dilate(hole.astype(np.uint8), el(2)) > 0)
            & (cv2.dilate(v, el(4)) - v > 34)
            & (z2 | s.z4)
            & (cv2.dilate(sk.astype(np.uint8), el(8)) > 0)
        )
        rg[:900] = rg[1064:] = False
        rg[:, 480:] = False
        hole |= cv2.dilate(rg.astype(np.uint8), el(1)) > 0
        if 696 <= t <= 714:
            hole[762:822, 438:502] = True  # 围巾和头发中间露出的海面：有个暗影飘过，擦成一半会闪，整块换成干净背景
        hole[405:423, 943:989] = True  # 右边蝴蝶结旁：擦的范围里漏了几个像素，原片那块浅色会露成一粒小亮点
        if 446 <= t <= 640:
            s.open_sky(t, If, hole)
        if t == 160:
            hole[626:645, 1019:1035] = True  # 飞叶旁边夹着的一小片旧头发，颜色和叶子接近，上面认不出
        pw = np.where(
            solid & (cv2.dilate((~hole).astype(np.uint8), el(5)) > 0), 1, cv2.GaussianBlur(pw, (0, 0), 2) * (pw > 0)
        )
        ok = (~hole).astype(np.float32)
        acc = np.zeros_like(If)
        wt = np.zeros((H2, W2), np.float32)
        small = cv2.resize(If * ok[..., None], None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        so = cv2.resize(ok, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        for sg, w in ((1.2, 1), (3, 0.03), (8, 0.001), (22, 1e-5)):
            a, b = cv2.GaussianBlur(small, (0, 0), sg), cv2.GaussianBlur(so, (0, 0), sg)
            acc += w * cv2.resize(a, (W2, H2), interpolation=cv2.INTER_LINEAR)
            wt += w * cv2.resize(b, (W2, H2), interpolation=cv2.INTER_LINEAR)
        f = acc / np.maximum(wt, 1e-9)[..., None]
        pb = (pw * (1 - cv2.GaussianBlur(zn.astype(np.float32), (0, 0), 1.5) * zn))[..., None]
        fb = f * (1 - pb) + ph * pb
        f = f * (1 - pw[..., None]) + ph * pw[..., None]
        fb[1096:1118, 942:1012] = If[1098:1120, 966:1036]
        fb[806:858, 1026:1066] = If[806:858, 1033:1073]
        fb[1136:H2, 984:1044] = If[np.minimum(np.arange(1136, H2) + 2, H2 - 1)][
            :, 1008:1068
        ]  # 丝带搭在栏杆上的角、手肘旁边：背景的线在这里是横的，拿右边的画面接过来，比四周揉匀清楚
        h = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 1.2)
        h = np.where(hole, 1, h)[..., None]
        bg = If * (1 - h) + fb * h
        if s.sp is not None:
            bg[y:y1, x:x1] = bg[y:y1, x:x1] * (1 - sw[..., None]) + pt * sw[..., None]
        full = np.where(pw[..., None] > 0.5, ph, f)
        return bg, pred * pv[..., None] + full * (1 - pv[..., None]), hole

    def leaves(s, t, I, pred, hole):
        """飞过人物身前的叶子，三种：虚焦划过的大叶子（半透明，衬在下面）、清楚的叶子、翻着飘的小叶子。"""
        o = s.streak(t, I, pred, hole)
        if o is not None:
            pred = pred * (1 - o[0][..., None]) + o[1] * o[0][..., None]  # 清楚的叶子要和“已经有拖影的底”比，边才干净
        for v in (s.leaves0(t, I, pred, hole), s.tiny(t, I, pred)):
            if v is None:
                continue
            if o is None:
                o = v
            else:
                a = o[0] + v[0] - o[0] * v[0]
                o = (
                    a,
                    (o[1] * (o[0] * (1 - v[0]))[..., None] + v[1] * v[0][..., None]) / np.maximum(a, 1e-4)[..., None],
                )
        return o

    def streak(s, t, I, pred, hole):
        """镜头前虚焦的大叶子（209–227 帧从右划到左）。浓淡按“比没有叶子时多出来的橙色”算。"""
        q = [v for v in FLY["拖影"] if v[0] == t]
        if not q:
            return None
        A, B = np.float32(q[0][1:3]), np.float32(q[0][3:5])
        yy, xx = np.mgrid[0:H2, 0:W2]
        u = np.clip(((xx - A[0]) * (B - A)[0] + (yy - A[1]) * (B - A)[1]) / ((B - A) ** 2).sum(), 0, 1)
        d = np.hypot(xx - A[0] - u * (B - A)[0], yy - A[1] - u * (B - A)[1])
        win = np.clip((66 - d) / 22, 0, 1)
        If = I.astype(np.float32)
        b = lambda v: cv2.GaussianBlur(v, (0, 0), 1.6)
        ch, pc = b(If[..., 2] - If[..., 0]), b(pred[..., 2] - pred[..., 0])
        a = np.clip((ch - pc) / np.maximum(150 - pc, 40), 0, 1)
        a = np.clip((a - 0.055) / 0.945, 0, 1)
        a = cv2.medianBlur(np.rint(a * 255).astype(np.uint8), 9).astype(np.float32) / 255
        mk = np.zeros((H2, W2), np.uint8)
        for p in (at(T, t) for T in FLY["实"]):  # 清楚的叶子先挖掉，用周围的拖影补平
            if p is not None:
                mk |= ((If[..., 2] - If[..., 0] > 116) & (np.hypot(xx - p[0], yy - p[1]) < 68)).astype(np.uint8)
        w = (cv2.dilate(cv2.morphologyEx(mk, cv2.MORPH_OPEN, el(1)), el(8)) == 0).astype(np.float32)
        g = lambda v: cv2.GaussianBlur(v, (0, 0), 7) + 0.02 * cv2.GaussianBlur(v, (0, 0), 20)
        a = np.where(w > 0, a, g(a * w) / np.maximum(g(w), 1e-4))
        If = np.where(w[..., None] > 0, If, np.float32([50, 112, 200]))
        k = smooth(0.6, 0.95, a)[..., None]
        return cv2.GaussianBlur(a * win * hole, (0, 0), 1.5), np.float32([50, 112, 200]) * (1 - k) + cv2.GaussianBlur(
            If, (0, 0), 2
        ) * k

    def tiny(s, t, I, pred):
        """翻着飘的小黄叶（266–295 帧）：沿着量好的路线，只在它周围一小圈里找。"""
        p = [v for v in FLY["小"] if v[0] == t]
        if not p:
            return None
        x, y = p[0][1:]
        x0, y0, x1, y1 = max(x - 48, 0), max(y - 44, 0), min(x + 48, W2), min(y + 44, H2)
        i, q = I[y0:y1, x0:x1].astype(np.float32), pred[y0:y1, x0:x1]
        b = lambda v, g=0.7: cv2.GaussianBlur(v, (0, 0), g)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        win = np.clip(2.4 - np.hypot((xx - x) / 20, (yy - y) / 18), 0, 1)
        w = b((i[..., 2] - i[..., 0]) - (q[..., 2] - q[..., 0]))
        thin = t in (278, 279, 280, 292)  # 侧过来只剩一条细边的几帧，颜色发白，按亮度差找
        win = win * (xx > 455) if t == 292 else win
        a = (
            np.clip((w - 16) / 50, 0, 1) * np.clip((b(i[..., 2]) - 104) / 34, 0, 1) * win
            if not thin
            else np.clip((np.maximum(w, 0.75 * b((i - q).max(2))) - 16) / 50, 0, 1) * win
        )
        n, lb, st, ce = cv2.connectedComponentsWithStats((a > (0.14 if thin else 0.3)).astype(np.uint8))
        keep = [j for j in range(1, n) if st[j, 4] >= 10 and np.hypot(ce[j][0] + x0 - x, ce[j][1] + y0 - y) < 26]
        if not keep:
            return None
        a = a * b((cv2.dilate(np.isin(lb, keep).astype(np.uint8), el(3)) > 0).astype(np.float32), 1.0)
        core = ((a > 0.8) & (w > 60)).astype(np.float32)
        F = np.clip(q + (i - q) / np.maximum(a, 0.35)[..., None], 0, 255)
        if core.sum() > 12:
            m = np.maximum(b(core, 5), 1e-5)[..., None]
            g = b(i * core[..., None], 5) / m
            k = b(core, 0.8)[..., None]
            F = i * k + g * (1 - k)
        O = np.zeros((H2, W2), np.float32)
        C = np.zeros((H2, W2, 3), np.float32)
        O[y0:y1, x0:x1] = a
        C[y0:y1, x0:x1] = F
        return O, C

    def leaves0(s, t, I, pred, hole):
        """和“没有叶子的旧人物”相减，又红又橙的留下。"""
        c = at(FLY["虚"], t, 0)
        if c is not None:  # 镜头前虚焦的大叶子：半透明，按“多出来的橙色”算浓淡
            If = I.astype(np.float32)
            yy, xx = np.mgrid[0:H2, 0:W2]
            win = np.clip(2.4 - np.hypot((xx - c[0]) / 70, (yy - c[1]) / 62), 0, 1)
            pc = cv2.GaussianBlur(pred[..., 2] - pred[..., 0], (0, 0), 1.6)
            ch = cv2.GaussianBlur(If[..., 2] - If[..., 0], (0, 0), 1.6)
            a = np.clip((np.clip((ch - pc) / np.maximum(150 - pc, 40), 0, 1) - 0.09) / 0.91, 0, 1)
            a = cv2.GaussianBlur(
                cv2.medianBlur(np.rint(a * 255).astype(np.uint8), 9).astype(np.float32) / 255 * win * hole,
                (0, 0),
                1.5,
            )
            return a, np.broadcast_to(np.float32([42, 100, 192]), (H2, W2, 3))
        ps = [p for p in (at(T, t) for T in FLY["实"]) if p is not None]
        if not ps:
            return None
        If = I.astype(np.float32)
        b, g, r = If[..., 0], If[..., 1], If[..., 2]
        ch = r - b
        pc = pred[..., 2] - pred[..., 0]
        near = np.zeros((H2, W2), np.uint8)
        for p in ps:
            cv2.circle(near, (int(p[0]), int(p[1])), 135, 1, -1)
        ac = np.clip((ch - pc) / np.maximum(118 - pc, 30), 0, 1) * near
        core = (ac > 0.5) & (ch > 70) & (r - g > 18) & (r > 95)
        core = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_OPEN, el(2))
        n, lb, st, ce = cv2.connectedComponentsWithStats(core)
        keep = np.array(
            [
                j > 0 and st[j, 4] > 40 and min(np.hypot(*(ce[j] - p)) for p in ps) < 46 + np.sqrt(st[j, 4]) * 0.5
                for j in range(n)
            ]
        )
        core = keep[lb]
        if not core.any():
            return None
        leafy = core & (ch > 55) & (b < 135)
        w = leafy.astype(np.float32)
        F = cv2.GaussianBlur(If * w[..., None], (0, 0), 6)
        d = cv2.GaussianBlur(w, (0, 0), 6)
        F2 = cv2.GaussianBlur(If * w[..., None], (0, 0), 30)
        d2 = cv2.GaussianBlur(w, (0, 0), 30)
        F = (F + F2 * 0.02) / np.maximum(d + d2 * 0.02, 1e-5)[..., None]
        full = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_CLOSE, el(4))
        cs, hi = cv2.findContours(full, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        for i, c in enumerate(cs):  # 叶子里面的小洞补上
            if hi[0][i][3] >= 0 and cv2.contourArea(c) < 260:
                cv2.drawContours(full, cs, i, 1, -1)
        ink = (cv2.dilate(full, el(4)) > 0) & (full == 0) & (pred.sum(2) - If.sum(2) > 130) & (If.max(2) < 120)
        m = cv2.morphologyEx(((full > 0) | ink).astype(np.uint8), cv2.MORPH_OPEN, el(1))
        soft = (
            np.clip((cv2.GaussianBlur(ac, (0, 0), 1.2) - 0.15) / 0.6, 0, 1)
            * (cv2.dilate(core.astype(np.uint8), el(8)) > 0)
            * np.clip((cv2.GaussianBlur(ch, (0, 0), 1.0) - 50) / 25, 0, 1)
        )
        a = np.maximum(np.clip((cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.5) - 0.5) * 1.6 + 0.5, 0, 1), soft)
        good = leafy | ink | ((If.max(2) < 120) & (full > 0))
        k = cv2.GaussianBlur(good.astype(np.float32), (0, 0), 0.8)[..., None]
        return a, If * k + F * (1 - k)

    def first(s):
        if not hasattr(s, "b0"):
            I = np.ascontiguousarray(s.src[0][RY0 * 2 : RY1 * 2, RX0 * 2 : RX1 * 2])
            s.b0 = s.clean(0, I, {n: invert(v) for n, v in s.M.fields(0).items()})[0]
        return s.b0

    def clear_sky(s):
        if not hasattr(s, "sky"):
            s.sky = np.median(
                np.stack(
                    [s.src[j][RY0 * 2 : RY0 * 2 + 190, RX0 * 2 + 640 : RX0 * 2 + 940] for j in range(668, 692, 3)]
                ),
                0,
            ).astype(np.float32)
        return s.sky

    def open_sky(s, t, If, hole):
        """头顶那片叶子上方的天：原片这一帧本来就看得见（和叶子飞走以后一样、又和上面连着），不擦，免得叶子边上留一道淡线。"""
        x0, x1, y1 = 808, 880, 160
        d = np.abs(cv2.GaussianBlur(If[:y1, x0:x1], (0, 0), 0.6) - s.clear_sky()[:y1, x0 - 640 : x1 - 640]).max(2)
        lb = cv2.connectedComponents((d < 20).astype(np.uint8), connectivity=4)[1]
        top = np.unique(lb[60][lb[60] > 0])
        hole[:y1, x0:x1] &= ~np.isin(lb, top)

    def headleaf(s, t, I, hole=None):
        """整片取出来盖在最前面（呆毛、羽毛之前），连同它自己的黑边。"""
        if not 424 <= t <= 664:
            return None
        cx, cy = np.interp(t, LT[:, 0], LT[:, 1]) - RX0 * 2, np.interp(t, LT[:, 0], LT[:, 2]) - RY0 * 2
        x0, y0, x1, y1 = [int(v) for v in (max(cx - 84, 0), max(cy - 84, 0), min(cx + 84, W2), min(cy + 84, H2))]
        if y1 - y0 < 8:
            return None
        i = I[y0:y1, x0:x1].astype(np.float32)
        b, g, r = i[..., 0], i[..., 1], i[..., 2]
        c = ((r - b > 70) & (r - g > 46) & (r < 236) & (b < 118)).astype(np.uint8)
        c = cv2.morphologyEx(c, cv2.MORPH_CLOSE, el(1))
        if t <= 640:
            k = cv2.morphologyEx(c, cv2.MORPH_OPEN, el(3))
            c &= cv2.dilate(k, el(6))  # 旧头发上的细金线不要
        n, lb, st, ce = cv2.connectedComponentsWithStats(c)
        if n < 2:
            return None
        d = np.hypot(ce[1:, 0] - (cx - x0), ce[1:, 1] - (cy - y0))
        big = 1 + int(np.argmax(st[1:, 4] * np.exp(-((d / 42) ** 2))))
        near = cv2.dilate((lb == big).astype(np.uint8), el(12)) > 0
        keep = [j for j in range(1, n) if j == big or (st[j, 4] > 5 and d[j - 1] < 74 and near[lb == j].any())]
        c = np.isin(lb, keep).astype(np.uint8)
        if (
            t >= 641 and hole is not None
        ):  # 叶子离开头顶：侧过来只剩一条边，颜色认不全，用飞走以后的干净背景相减，保证整片都在呆毛前面
            s.clear_sky()
            return s.flyoff(t, I, hole, c, (x0, y0, x1, y1), (cx, cy))
        reach = cv2.dilate(c, el(4)) > 0
        tl = np.zeros_like(reach)
        tl[: max(150 - y0, 0), : max(840 - x0, 0)] = t >= 446
        reach &= ~tl | (cv2.dilate(c, el(2)) > 0)
        ink = (i.max(2) < 96) & reach
        m = ((c > 0) | ink).astype(np.uint8)
        m |= cv2.morphologyEx(m, cv2.MORPH_CLOSE, el(2)) & (i.max(2) < 170).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, el(1))
        n, lb, st, _ = cv2.connectedComponentsWithStats(1 - m)
        m |= (np.r_[False, st[1:, 4] < 45][lb]).astype(np.uint8)
        a = np.zeros((H2, W2), np.float32)
        C = I.astype(np.float32).copy()
        a[y0:y1, x0:x1] = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.75)
        edge = (cv2.erode(m, el(1)) == 0) & (cv2.dilate(hole[y0:y1, x0:x1].astype(np.uint8), el(1)) > 0)
        C[y0:y1, x0:x1] = np.where(edge[..., None], cv2.erode(i, el(2)), i)
        return a, C, (x0, y0, x1, y1)

    def flyoff(s, t, I, hole, c, box, at):
        X, Y = 640, 0
        H, W = s.sky.shape[:2]
        i = I[Y : Y + H, X : X + W].astype(np.float32)
        b = lambda v, g: cv2.GaussianBlur(v, (0, 0), g)
        yy, xx = np.mgrid[Y : Y + H, X : X + W]
        win = np.clip(2.6 - np.hypot((xx - at[0]) / 40, (yy - at[1]) / 26), 0, 1)
        free = 1 - b((cv2.dilate(hole[Y : Y + H, X : X + W].astype(np.uint8), el(2)) > 0).astype(np.float32), 0.8)
        d = np.abs(b(i, 0.6) - b(s.sky, 0.6)).max(2)
        a = (
            np.clip((d - 20) / 30, 0, 1)
            * win
            * free
            * np.maximum(
                np.clip((b(i[..., 2] - i[..., 0], 0.6) - 4) / 14, 0, 1), np.clip((104 - b(i.max(2), 0.6)) / 18, 0, 1)
            )
        )
        full = np.zeros((H2, W2), np.uint8)
        full[box[1] : box[3], box[0] : box[2]] = c
        top = full[Y : Y + H, X : X + W]
        old = (free < 0.5) & (top > 0)
        ink = (free < 0.5) & (i.max(2) < 96) & (cv2.dilate(old.astype(np.uint8), el(3)) > 0)
        a = np.maximum(a, b((old | ink).astype(np.float32), 0.7))
        n, lb, st, ce = cv2.connectedComponentsWithStats((a > 0.3).astype(np.uint8))
        main = 1 + int(np.argmax(st[1:, 4]))
        near = cv2.dilate((lb == main).astype(np.uint8), el(7)) > 0
        keep = [
            j
            for j in range(1, n)
            if j == main or (st[j, 4] > 9 and near[lb == j].any() and free[lb == j].mean() > 0.5)
        ]
        a = a * b((cv2.dilate(np.isin(lb, keep).astype(np.uint8), el(2)) > 0).astype(np.float32), 0.8)
        F = np.where(free[..., None] > 0.5, np.clip(s.sky + (i - s.sky) / np.maximum(a, 0.4)[..., None], 0, 255), i)
        A = np.zeros((H2, W2), np.float32)
        C = I.astype(np.float32).copy()
        A[Y : Y + H, X : X + W] = a
        C[Y : Y + H, X : X + W] = F
        return A, C, box

    def patch(s, bg):
        """左边头发后面有一小片海面，原片里从没露出过，补出来的底上留着一道旧发丝的暗影。新头发会让它露出来，用四周的颜色匀过去。"""
        x0, y0, x1, y1 = 470, 390, 650, 560
        v = bg[y0:y1, x0:x1].astype(np.float32)
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(
            m,
            [
                np.int32(
                    [(582, 443), (590, 455), (572, 482), (548, 506), (526, 516), (516, 508), (522, 490), (546, 462), (566, 446)]
                )
                - np.int32([x0, y0]),
                np.int32([(634, 470), (650, 470), (650, 556), (628, 556), (626, 536), (636, 512)])
                - np.int32([x0, y0]),
            ],
            1,
        )
        m = cv2.dilate(m, el(5))
        w = 1 - m.astype(np.float32)
        w[:, 150:] = 0
        a = b = 0
        for g, k in ((5, 1), (14, 0.05), (36, 0.002)):
            a = a + k * cv2.GaussianBlur(v * w[..., None], (0, 0), g)
            b = b + k * cv2.GaussianBlur(w, (0, 0), g)
        h = cv2.GaussianBlur(cv2.dilate(m, el(2)).astype(np.float32), (0, 0), 2.5)[..., None]
        bg[y0:y1, x0:x1] = np.clip(v + (a / np.maximum(b, 1e-6)[..., None] - v) * h, 0, 255)
        return s.sea_patch(bg)

    def sea_patch(s, bg):
        """外套左边那一小截后面的海面：补出来的底上会留着原画外套、头发的颜色，换成从别的帧拼出来的真背景（海面.npz，sea_patch.py 做的）。
        再左边，原片有一道跟着扣绳走的暗影，只擦掉一半会一闪一闪：比干净海面暗、又不是红叶子的地方也换掉。"""
        x0, y0, x1, y1 = s.sea["框"]
        f = s.sea["底"].astype(np.float32)
        w = s.sea["权"][..., None] / np.float32(255)
        v = bg[y0:y1, x0:x1].astype(np.float32)
        v = v * (1 - w) + f * w
        a = ((f - v).mean(2) > 5) & (s.sea["有"] > 0) & (v[..., 2] < v[..., 0] + 10)
        if a.sum() > 4:
            a = cv2.GaussianBlur(cv2.dilate(a.astype(np.uint8), el(2)).astype(np.float32), (0, 0), 1.2)[..., None]
            v = v * (1 - a) + f * a
        bg[y0:y1, x0:x1] = np.rint(v) if bg.dtype == np.uint8 else v
        return bg

    def plate(s, t, dbg=False):
        """擦干净的背景、盖在最上面的叶子。"""
        I = np.ascontiguousarray(s.src[t][RY0 * 2 : RY1 * 2, RX0 * 2 : RX1 * 2])
        inv = {n: invert(v) for n, v in s.M.fields(t).items()}
        bg, pred, hole = s.clean(t, I, inv)
        if t > N - TAIL - 1 and not dbg:
            bg = bg + (s.first() - bg) * fade(t)  # 结尾的背景渐渐变回第 0 帧，人物不参与，免得头发出重影
        bg = s.patch(bg)
        lf = s.leaves(t, I, pred, hole)
        hl = s.headleaf(t, I, hole)
        if hl is not None:
            if lf is not None:
                a = lf[0].copy()
                q = hl[2]
                a[max(q[1] - 30, 0) : q[3] + 30, max(q[0] - 30, 0) : q[2] + 30] = 0
                lf = (np.maximum(a, hl[0]), np.where((hl[0] > 0)[..., None], hl[1], lf[1]))
            else:
                lf = hl[:2]
        return bg, lf, pred, hole, I

    def frame(s, t, dbg=False):
        fl = s.M.fields(t)
        lk = s.locks.fields(t)
        mv = {**{n: fl["右"] + lk[n] for n in ORDER}, "丝": fl["丝"] + lk["丝"]}
        mv["中"] = mv["丝"] + (mv["主"] - mv["丝"]) * s.M.wm[..., None]
        inv = {n: invert(v) for n, v in (*mv.items(), ("主体", fl["主体"]), ("衣摆", fl["衣摆"]))}
        out = {}
        if s.cache and not dbg:
            bg = s.cache[0][t].astype(np.float32)
            v = s.cache[1][t]
            lf = (v[..., 3].astype(np.float32) / 255, v[..., :3].astype(np.float32)) if v[..., 3].any() else None
        else:
            bg, lf, pred, hole, I = s.plate(t, dbg)
        F = fl["主体"]
        root = lambda x, y: (
            2
            * cv2.remap(
                F,
                np.float32([[((672 + x) / 2 - GX[0]) / STEP]]),
                np.float32([[((992 + y) / 2 - GY[0]) / STEP]]),
                cv2.INTER_LINEAR,
            )[0, 0]
        )
        q = s.q
        e = s.M
        fp = (e.eye[t], e.wide[t], e.omouth[t], e.smile[t], *e.gaze[t])
        inv["摆后"] = inv["衣摆"]
        mp = {n: maps(inv[n], *s.box[n], q, 400, 480, 4) for n in s.box}
        c = bg.copy()
        cov = np.zeros((H2, W2), np.float32)
        for n in NEW:
            if n == "左发":
                v = s.hair.draw(t, root)
                a = v[..., 3:] / 255
                c = c * (1 - a) + np.minimum(v[..., :3], v[..., 3:])
                cov = np.maximum(cov, a[..., 0])
                continue
            tex = s.lay[n]
            if n == "主体":
                tex = tex.copy()
                tex[TY0:TY1, TX0:TX1, :3] = s.face.draw(*fp)
            b = s.box[n]
            how = cv2.INTER_LINEAR if q > 2 else cv2.INTER_CUBIC
            v = cv2.remap(tex, *mp[n], how, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            if q > 2:
                v = cv2.resize(v, None, fx=2 / q, fy=2 / q, interpolation=cv2.INTER_AREA)
            v = v.astype(np.float32)
            a = v[..., 3:] / 255
            sl = np.s_[(b[1] - RY0) * 2 : (b[3] - RY0) * 2, (b[0] - RX0) * 2 : (b[2] - RX0) * 2]
            c[sl] = c[sl] * (1 - a) + np.minimum(v[..., :3], v[..., 3:])
            cov[sl] = np.maximum(cov[sl], a[..., 0])
        if lf is not None:
            c = c * (1 - lf[0][..., None]) + lf[1] * lf[0][..., None]
        out = np.clip(np.rint(c), 0, 255).astype(np.uint8)
        return (out, bg, pred, hole, lf, I) if dbg else out


_SC = {}


def scene(S, q):
    """每个进程只搭一次场景（读图、拆头发要六秒）。"""
    cv2.setNumThreads(1)
    if q not in _SC:
        _SC[q] = Scene(S, q)
    return _SC[q]


def work(a):
    S, ts, q = a
    sc = scene(S, q)
    R = np.load(Path(S) / "人物.npy", mmap_mode="r+")
    for t in ts:
        R[t] = sc.frame(t)
    return len(ts)


def bake(a):
    S, ts = a
    sc = scene(S, 2)
    b, l = (np.load(Path(S) / f"底_{n}.npy", mmap_mode="r+") for n in ("景", "叶"))
    for t in ts:
        bg, lf, *_ = sc.plate(t)
        b[t] = np.clip(np.rint(bg), 0, 255)
        if lf is not None:
            l[t] = np.dstack([np.clip(np.rint(lf[1]), 0, 255), np.clip(np.rint(lf[0] * 255), 0, 255)])
    return len(ts)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    S = str(AUTUMN)
    if sys.argv[1] == "静帧":
        sc = Scene(S, int(os.environ.get("Q", 2)))
        for t in map(int, sys.argv[2:]):
            write(AUTUMN / f"预览/{t:03d}.png", sc.frame(t))
    else:
        from concurrent.futures import ProcessPoolExecutor
        import time

        T = time.time()
        q = 4 if len(sys.argv) < 3 else int(sys.argv[2])
        if not Path(f"{S}/底_好.txt").exists():
            for n, c in (("景", 3), ("叶", 4)):
                np.lib.format.open_memmap(
                    f"{S}/底_{n}.npy", mode="w+", dtype=np.uint8, shape=(840, H2, W2, c)
                ).flush()
            with ProcessPoolExecutor(15) as ex:
                print(
                    "背景",
                    sum(ex.map(bake, [(S, range(i, 840, 60)) for i in range(60)])),
                    "帧",
                    round(time.time() - T),
                    "秒",
                    flush=True,
                )
            Path(f"{S}/底_好.txt").write_text("ok")
        np.lib.format.open_memmap(f"{S}/人物.npy", mode="w+", dtype=np.uint8, shape=(840, H2, W2, 3)).flush()
        with ProcessPoolExecutor(15) as ex:
            print(
                sum(ex.map(work, [(S, range(i, 840, 60), q) for i in range(60)])), "帧", round(time.time() - T), "秒"
            )
