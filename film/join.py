"""把五段接成一条：秋 840 帧 → 入冬 480 → 冬夜 840 → 化雪开花 480 → 春晨 840，共 3480 帧，58 秒，60 帧每秒，无声。

取的都是没压缩过的画面。秋、入冬、冬夜、化雪开花读各段渲好的帧，春晨现渲。

用法（在仓库根目录）：
  python -m film.join 接口                 四个接口前后各取几帧，量变化，拼一张对照图 work/四个接口.jpg
  python -m film.join 成片                 final/ 里出 2880 和 1440 两种宽度
  python -m film.join 片段 1320 2160 冬夜.mp4   只出其中一段
"""

import sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2, numpy as np

from film.common.files import ROOT, WORK
from film.common.video import encoder
from film.to_winter.lamps import Lamps
from film.to_winter.poles import CROP

W, H = 2880, 2168
PART = [("秋", 0, 840), ("入冬", 840, 480), ("冬夜", 1320, 840), ("化雪开花", 2160, 480), ("春晨", 2640, 840)]
ALL = 3480
REG = np.s_[992:2168, 672:2128]  # 人物区
# 压缩的关键帧会让整幅极轻地闪一下，挪到本来就动得最大的几帧：起风、大风雪、花瓣最密的时候
KEYS = [0, 192, 674, 1033, 1519, 1927, 2400, 2938]
_IT = {}


def raw(name):
    if name not in _IT:
        _IT[name] = np.load(WORK / name, mmap_mode="r")
    return _IT[name]


def autumn(t):
    """背景用原片，人物区换成渲好的；最后 40 帧用 loop_tail.py 修好的，树和海面一直动到接口。"""
    end = raw("to_winter/秋尾.npy")
    k = t - 840 + len(end)
    if k >= 0:
        f = np.array(end[k])
    else:
        f = np.array(raw("autumn/原片.npy")[t])
        f[REG] = raw("autumn/人物.npy")[t]
    if "灯" not in _IT:
        _IT["灯"] = Lamps(WORK)
    return _IT["灯"](f)  # 五盏路灯换成冬天那种，这时还没亮


def winter(t):
    f = np.array(raw("winter/成片.npy")[t])
    f[CROP] = raw("to_winter/冬杆.npy")[t]  # 右边那根灯杆
    return f


def spring(t):
    from film.spring.scene import film

    return film().frame(t)


def frame(i):
    cv2.setNumThreads(1)
    if i < 840:
        return autumn(i)
    if i < 1320:
        return np.ascontiguousarray(raw("to_winter/成片.npy")[i - 840])
    if i < 2160:
        return winter(i - 1320)
    if i < 2640:
        return np.ascontiguousarray(raw("to_spring/成片.npy")[i - 2160])
    return spring(i - 2640)


def one(i):
    return frame(i).tobytes()


def near(b):
    """接口两边各三帧。返回每对相邻帧平均差多少、变得最多的一小块差多少，再加一条小图：前一帧 | 后一帧 | 差 ×8。"""
    f = [
        cv2.resize(frame(i), (W // 4, H // 4), interpolation=cv2.INTER_AREA).astype(np.int16)
        for i in range(b - 3, b + 3)
    ]
    d = [np.abs(q - p).mean(2) for p, q in zip(f, f[1:])]
    big = [float(cv2.resize(v.astype(np.float32), (16, 12), interpolation=cv2.INTER_AREA).max()) for v in d]
    strip = np.hstack([f[2], f[3], np.clip(np.abs(f[3] - f[2]) * 8, 0, 255)]).astype(np.uint8)
    return b, [round(float(v.mean()), 2) for v in d], [round(v, 2) for v in big], strip


def export(outs, widths, a, b, keys=None):
    t0 = time.time()
    e = encoder(outs, widths, (W, H), keys=keys)
    with ProcessPoolExecutor(8) as ex:
        for v in ex.map(one, range(a, b), chunksize=4):
            e.stdin.write(v)
    e.stdin.close()
    print(
        *[Path(o).name for o in outs],
        b - a,
        "帧",
        "好了" if e.wait() == 0 else "ffmpeg 出错",
        round(time.time() - t0),
        "秒",
    )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    mode = sys.argv[1]
    if mode == "接口":
        with ProcessPoolExecutor(4) as ex:
            r = list(ex.map(near, [p[1] for p in PART[1:]]))
        for (b, m, g, _), (p, q) in zip(r, zip(PART, PART[1:])):
            print(f"{p[0]} → {q[0]}（{b - 1} → {b}）：平均差", m, "｜最大的一块", g, "｜每组第三个数是接口")
        cv2.imwrite(str(WORK / "四个接口.jpg"), np.vstack([v[3] for v in r]), [1, 90])
    elif mode == "成片":
        (ROOT / "final").mkdir(exist_ok=True)
        export([ROOT / f"final/three-seasons_{w}.mp4" for w in (W, W // 2)], [W, W // 2], 0, ALL, KEYS)
    else:
        export([sys.argv[4]], [W], int(sys.argv[2]), int(sys.argv[3]))
