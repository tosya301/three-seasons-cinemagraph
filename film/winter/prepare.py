"""把冬天要用的图和海面放进 work/winter/（约 7.4 GB）：底图两张、夜里的海面 840 帧。放好以后就能跑 film.winter.scene。

用法：python -m film.winter.prepare
"""

import cv2, numpy as np, subprocess, sys
from film.common.files import ASSETS, WINTER
from film.common.video import ffmpeg

N, W, H = 840, 2880, 1096
SEA = ASSETS / "winter/sea.mkv"
PIC = {"空背景.npy": ASSETS / "winter/scene_empty.png", "夜景.npy": ASSETS / "winter/scene_night.png"}


def keep(d):
    for a, b in PIC.items():
        cv2.imencode(".png", np.array(np.load(d / a, mmap_mode="r")))[1].tofile(str(b))
    o = np.load(d / "海.npy", mmap_mode="r")
    vf = "scale=in_range=pc:out_range=pc:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int+full_chroma_inp,format=yuv444p"
    cmd = [ffmpeg(), *f"-v error -y -f rawvideo -pix_fmt bgr24 -s {W}x{H} -r 60 -i - -vf {vf}".split()]
    cmd += [*"-c:v libx264 -preset fast -crf 7 -color_range pc -colorspace bt709".split(), str(SEA)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for t in range(N):
        p.stdin.write(memoryview(np.ascontiguousarray(o[t])))
    p.stdin.close()
    assert p.wait() == 0
    print("存好了", f"{SEA.stat().st_size / 1e6:.0f} MB")


def fill(d):
    d.mkdir(parents=True, exist_ok=True)
    (d / "看").mkdir(exist_ok=True)
    for a, b in PIC.items():
        np.save(d / a, cv2.imdecode(np.fromfile(str(b), np.uint8), 1))
    o = np.lib.format.open_memmap(d / "海.npy", mode="w+", dtype=np.uint8, shape=(N, H, W, 3))
    vf = "scale=in_range=pc:out_range=pc:in_color_matrix=bt709:flags=accurate_rnd+full_chroma_int+full_chroma_inp,format=bgr24"
    p = subprocess.Popen(
        [ffmpeg(), *"-v error -i".split(), str(SEA), *f"-vf {vf} -f rawvideo -".split()], stdout=subprocess.PIPE
    )
    n = W * H * 3
    for t in range(N):
        o[t] = np.frombuffer(p.stdout.read(n), np.uint8).reshape(H, W, 3)
    p.stdout.close()
    p.wait()
    o.flush()
    print("放好了", d)


if __name__ == "__main__":
    (keep if sys.argv[1:] == ["存"] else fill)(WINTER)
