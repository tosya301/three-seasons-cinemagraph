"""把冬天吹走、把花瓣带来的那阵大风。雪、花瓣、枝头掉的雪、镜头前的树枝都看它。"""

import numpy as np


def sm(a, b, x):
    u = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


def gust(t):
    return sm(14, 84, t) * (1 - sm(236, 330, t)) * (1 + 0.10 * np.sin(t * 0.13) + 0.06 * np.sin(t * 0.29 + 1))


def hit(t):
    """这阵风吹到她头发上有多大（秋天最大的那阵算 1）。花瓣飞到她身边时头发就要扬起来，比 gust 晚三十来帧；闭眼时吹到最大；花瓣稀下去头发也落下来。"""
    return ((0.80 * sm(50, 90, t) + 0.20 * sm(114, 142, t)) * (1 - sm(234, 326, t))) * (
        1 + 0.10 * np.sin((t - 6) * 0.13) + 0.06 * np.sin((t - 6) * 0.29 + 1)
    ) + 0.08 * np.exp(-0.5 * ((t - 206) / np.where(t < 206, 16, 26)) ** 2)


def puff(t):
    """树和花枝吃到的风：一阵一阵的，不是一直压着。"""
    return gust(t) * (0.78 + 0.24 * np.sin(2 * np.pi * t / 84 - 0.6) + 0.12 * np.sin(2 * np.pi * t / 49 + 1))


def calm(t):
    return 1 - sm(300, 420, t)  # 大风过去，树晃几下停住，之后就只剩春天自己的风


_k = np.arange(-60, 700)
_G = np.cumsum(gust(_k))


def travel(a, b):
    return np.interp(b, _k, _G) - np.interp(a, _k, _G)  # 从第 a 帧到第 b 帧一共刮了多少风（按风最大时的帧数算）
