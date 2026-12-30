"""量原片镜头前那片枫叶每一帧被风吹偏多少：几小块模板，在 1/4 图上逐帧匹配（接着上一帧的位置找）。

用法：python -m film.to_winter.measure_sway      写 film/to_winter/sway.npz
"""

import numpy as np, cv2
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from film.common.files import WORK

OUT = Path(__file__).with_name("sway.npz")
PATCH = {
    "左簇": (640, 150, 920, 430), "左上": (140, 0, 520, 130), "左中": (380, 0, 700, 140), "中簇": (1040, 60, 1240, 300),
    "中2": (1330, 190, 1560, 370), "悬叶": (1770, 390, 2200, 670), "光斑1": (2060, 10, 2200, 120),
    "光斑2": (2320, 130, 2480, 270), "光斑3": (2600, 10, 2720, 140), "右叶": (2520, 900, 2740, 1140),
    "右小": (2620, 850, 2780, 930)
}


def one(a):
    S, n, (x0, y0, x1, y1) = a
    o = np.load(Path(S) / "autumn/原片.npy", mmap_mode="r")
    g = lambda t: cv2.GaussianBlur(
        cv2.resize(np.ascontiguousarray(o[t][:1200]), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA),
        (0, 0),
        1.0,
    )
    T0 = g(0)
    x0, y0, x1, y1 = (v // 4 for v in (x0, y0, x1, y1))
    tp = T0[y0:y1, x0:x1]
    px, py = x0, y0
    r = []
    for t in range(0, 252, 3):
        f = g(t)
        a, b = max(px - 14, 0), max(py - 10, 0)
        w = f[b : py + tp.shape[0] + 10, a : px + tp.shape[1] + 14]
        if w.shape[0] < tp.shape[0] or w.shape[1] < tp.shape[1]:
            r.append((t, (px - x0) * 4, (py - y0) * 4, 0))
            continue
        _, v, _, p = cv2.minMaxLoc(cv2.matchTemplate(w, tp, cv2.TM_CCOEFF_NORMED))
        if v > 0.45:
            px, py = a + p[0], b + p[1]
        r.append((t, (px - x0) * 4, (py - y0) * 4, v))
    return n, np.array(r)


if __name__ == "__main__":
    with ProcessPoolExecutor(11) as ex:
        R = dict(ex.map(one, [(WORK, n, b) for n, b in PATCH.items()]))
    np.savez_compressed(OUT, **R)
    print("存好", OUT, {n: int(np.abs(r[:, 1]).max()) for n, r in R.items()})
