"""把一个场景渲成循环视频。

  python starter/run.py starter/demo                     出 starter/out/demo.mp4，顺便检查首尾接不接得上
  python starter/run.py starter/demo --still 0 2.5 7     只出这几秒的静帧
  python starter/run.py starter/demo --fast              小一半，先看动作对不对
"""

import argparse, importlib.util, os, shutil, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2, numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from kit import Scene

_S = {}


def scene(folder):
    if folder not in _S:
        spec = importlib.util.spec_from_file_location("scene_config", Path(folder) / "scene.py")
        cfg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cfg)
        cv2.setNumThreads(1)
        _S[folder] = Scene(cfg, Path(folder))
    return _S[folder]


def shot(a):
    folder, t, half = a
    v = scene(folder).frame(t)
    return cv2.resize(v, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) if half else v


def ffmpeg():
    """先用电脑上装好的；没有就用 requirements.txt 里带的那份。"""
    p = shutil.which("ffmpeg")
    if p:
        return p
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def video(path, w, h, fps):
    cmd = [ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
    # 颜色按 bt709 换算并写进文件，不写的话有的播放器会偏色
    cmd += ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-crf", "16", "-preset", "slow"]
    cmd += "-colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv -movflags +faststart".split()
    return subprocess.Popen([*cmd, str(path)], stdin=subprocess.PIPE)


def check(small, fps):
    """每一帧和前一帧差多少。忽然变大是跳了一下，忽然变小是停了一下。第 0 个数就是「最后一帧 → 第一帧」。"""
    v = np.stack(small).astype(np.int16)
    d = np.abs(v - np.roll(v, 1, 0)).mean((1, 2))
    near = np.median(np.stack([np.roll(d, k) for k in range(-6, 7)]), 0)
    odd = [i for i in range(len(d)) if d[i] > 1.7 * near[i] or d[i] < 0.5 * near[i]]
    print(f"首尾接口变化 {d[0]:.2f}，前后几帧是 {near[0]:.2f}：" + ("要看一下" if 0 in odd else "接得上"))
    print("没有跳帧和停顿" if not odd else "这几帧变化突然，打开看看：" + "、".join(f"第 {i} 帧（{i / fps:.2f} 秒）" for i in odd[:12]))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("folder", help="场景文件夹，里面有 scene.py 和图层")
    a.add_argument("--still", nargs="+", type=float, metavar="秒")
    a.add_argument("--fast", action="store_true")
    a = a.parse_args()
    folder = str(Path(a.folder).resolve())
    s, name, out = scene(folder), Path(folder).name, HERE / "out"
    out.mkdir(exist_ok=True)
    if a.still:
        for k in a.still:
            p = out / f"{name}_{k:g}秒.png"
            cv2.imencode(".png", s.frame(round(k * s.c.fps) % s.c.n))[1].tofile(str(p))
            print(p)
        sys.exit()
    t0, n = time.time(), s.c.n
    w, h = (s.w // 2, s.h // 2) if a.fast else (s.w, s.h)
    w, h = w // 2 * 2, h // 2 * 2  # 视频的宽和高要是双数
    p, small = video(out / f"{name}.mp4", w, h, s.c.fps), []
    with ProcessPoolExecutor(max(os.cpu_count() - 2, 1)) as ex:
        for i, v in enumerate(ex.map(shot, [(folder, t, a.fast) for t in range(n)], chunksize=4)):
            p.stdin.write(np.ascontiguousarray(v[:h, :w]))
            small.append(cv2.resize(cv2.cvtColor(v, cv2.COLOR_BGR2GRAY), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA))
            if i % 30 == 29:
                print(f"\r{i + 1}/{n} 帧", end="", flush=True)
    p.stdin.close()
    if p.wait():
        raise SystemExit("ffmpeg 出错了")
    print(f"\r{out / name}.mp4  {n} 帧，{n / s.c.fps:g} 秒，用了 {time.time() - t0:.0f} 秒")
    check(small, s.c.fps)
