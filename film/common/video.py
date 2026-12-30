"""把一帧帧画面压成视频，一次读，同时出几种大小。"""

import shutil, subprocess

import numpy as np

COLOR = "-colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv -movflags +faststart".split()
# 缩放和换颜色空间。后两个标记不能省：不写的话整幅会偏绿一点点
SCALE = "flags=lanczos+accurate_rnd+full_chroma_inp:out_color_matrix=bt709:out_range=tv,format=yuv420p"


def ffmpeg():
    """先用电脑上装好的，没有就用 requirements.txt 里带的那份。"""
    p = shutil.which("ffmpeg")
    if p:
        return p
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def encoder(outs, widths, size, fps=60, crf=11, preset="medium", keys=None):
    """outs 和 widths 一一对应。size 是喂进来的画面大小（宽，高）。

    keys：压缩的关键帧放在哪几帧。关键帧会让整幅画面极轻地闪一下，要放在画面本来就动得最大的时候，别放在两段的接口上。
    """
    w, h = size
    n = len(outs)
    split = f"[0:v]split={n}" + "".join(f"[i{i}]" for i in range(n))
    sizes = [f"[i{i}]scale={v}:{round(v * h / w / 2) * 2}:{SCALE}[o{i}]" for i, v in enumerate(widths)]
    cmd = [ffmpeg()] + f"-v error -y -f rawvideo -pix_fmt bgr24 -s {w}x{h} -r {fps} -i -".split()
    cmd += ["-filter_complex", ";".join([split, *sizes])]
    gop = ["-x264-params", "keyint=900:min-keyint=1:scenecut=0"]
    if keys:
        gop += ["-force_key_frames", ",".join(f"{max(k - 0.5, 0) / fps:.5f}" for k in keys)]
    for i, o in enumerate(outs):
        cmd += ["-map", f"[o{i}]", "-an", "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-aq-mode", "3"]
        cmd += [*gop, *COLOR, str(o)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def export(outs, widths, frames, size, **kw):
    """frames 一张张给 BGR 画面。"""
    p = encoder(outs, widths, size, **kw)
    n = 0
    for v in frames:
        p.stdin.write(memoryview(np.ascontiguousarray(v)))
        n += 1
    p.stdin.close()
    if p.wait():
        raise SystemExit("ffmpeg 出错了")
    return n
