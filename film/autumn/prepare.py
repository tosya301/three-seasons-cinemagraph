"""秋天这一段要先准备的三样：逐帧画面、头发两侧没有人的背景、没有人的第 0 帧。

仓库里没有原片，要自己准备两个文件（尺寸、帧数写在 SIZE、N 里）：
  work/autumn/原片.mp4             参考片段，1440×1084，60 帧每秒，840 帧
  work/autumn/原片_放大两倍.mp4    同一段放大两倍。这支片子用的是 Real-ESRGAN 的动漫视频模型 realesr-animevideov3

用法：python -m film.autumn.prepare
第一遍会写出 work/autumn/空背景_小.png。用放大原片的同一个模型把它也放大两倍，存成 空背景_大.png，再跑一遍；
不放大也能跑，会用普通插值顶上，头发旁边那一小块背景会比别处软一点。
"""

import subprocess, warnings

import cv2, numpy as np

from film.common.files import ASSETS, AUTUMN, read, write
from film.common.video import ffmpeg

SIZE, N = (1440, 1084), 840
SIDE = {"左": (430, 630, 700, 910), "右": (790, 720, 950, 920)}  # 头发两侧各取一块背景：x0, y0, x1, y1
WISP = [
    [(485, 745), (520, 735), (545, 750), (515, 775), (505, 830), (515, 890), (560, 940), (640, 965), (560, 985), (480, 900), (470, 800)],
    [(395, 890), (410, 890), (425, 950), (500, 990), (500, 1015), (440, 1000), (400, 950)]
]  # 两根颜色太淡、抠图里没有的细发（u 坐标），也要让开


def decode(src, out, w, h):
    """视频解成一个能随取随用的大数组，不全读进内存。"""
    o = np.lib.format.open_memmap(out, mode="w+", dtype=np.uint8, shape=(N, h, w, 3))
    opt = "-vf scale=in_color_matrix=bt709 -fps_mode passthrough -f rawvideo -pix_fmt bgr24 -".split()
    p = subprocess.Popen([ffmpeg(), "-v", "error", "-i", str(src), *opt], stdout=subprocess.PIPE)
    for t in range(N):
        b = p.stdout.read(w * h * 3)
        if len(b) < w * h * 3:
            raise SystemExit(f"{src} 只有 {t} 帧，要 {N} 帧")
        o[t] = np.frombuffer(b, np.uint8).reshape(h, w, 3)
    o.flush()


def side(v, name):
    """头发会飘开，飘开的那几帧能看见后面。每个点只挑看得见背景的帧，取中位数。"""
    x0, y0, x1, y1 = box = SIDE[name]
    f = np.ascontiguousarray(v[::3, y0:y1, x0:x1]).astype(np.int16)
    m = np.zeros((SIZE[1], SIZE[0]), np.float32)
    m[480:1084, 400:1004] = (
        cv2.resize(read(ASSETS / "autumn/mask.png", 0), (604, 604), interpolation=cv2.INTER_AREA) / 255
    )
    hair = cv2.dilate((m[y0:y1, x0:x1] > 0.08).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if name == "左":
        q = np.zeros((SIZE[1], SIZE[0]), np.uint8)
        cv2.fillPoly(q, [np.int32(np.array(p) * 604 / 2048 + [400, 480]) for p in WISP], 1)
        hair |= q[y0:y1, x0:x1] > 0
    lab = np.stack([cv2.cvtColor(i.astype(np.uint8), cv2.COLOR_BGR2LAB) for i in f]).astype(np.int16)
    light, cool = lab[..., 0] * 100 // 255, lab[..., 2] - 128 < -2
    leaf = (f[..., 2] > f[..., 0] + 60) & (f[..., 2] > 140)  # 正好飞过的红叶、黄叶
    sea = cool & (light > 26) & (light < 78)  # 头发后面是蓝灰色的海和树荫
    still = np.abs(f - f[0]).max(-1) < 14
    ok = np.where(hair, sea, still) & ~leaf
    ok = np.stack([cv2.erode(k.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0 for k in ok]) | (~hair & ok)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = np.nanmedian(np.where(ok[..., None], f, np.nan).astype(np.float32), 0)
    hole = (ok.sum(0) < 10) | np.isnan(p[..., 0])  # 露出来不到 10 次的不可信，照周围补
    p = cv2.inpaint(np.nan_to_num(p).astype(np.uint8), hole.astype(np.uint8), 4, cv2.INPAINT_TELEA)
    p = np.where((hair | hole)[..., None], cv2.medianBlur(p, 5), p)
    print(name, "看不见背景、要补的", f"{hole.mean():.1%}")
    return dict(p=p[..., ::-1], hole=hole, m0=hair, box=box)


if __name__ == "__main__":
    w, h = SIZE
    if not (AUTUMN / "原片_小.npy").exists():
        decode(AUTUMN / "原片.mp4", AUTUMN / "原片_小.npy", w, h)
    if not (AUTUMN / "原片.npy").exists():
        decode(AUTUMN / "原片_放大两倍.mp4", AUTUMN / "原片.npy", w * 2, h * 2)
    v = np.load(AUTUMN / "原片_小.npy", mmap_mode="r")
    im = np.array(v[0])
    for name in SIDE:
        s = side(v, name)
        np.savez(AUTUMN / f"两侧背景_{name}.npz", **s)
        x0, y0, x1, y1 = s["box"]
        im[y0:y1, x0:x1] = s["p"][..., ::-1]
    write(AUTUMN / "空背景_小.png", im)
    big = AUTUMN / "空背景_大.png"
    np.save(
        AUTUMN / "空背景.npy",
        read(big) if big.exists() else cv2.resize(im, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC),
    )
    print("准备好了" if big.exists() else "先用普通插值顶上；把 空背景_小.png 放大成 空背景_大.png 再跑一遍会更清楚")
