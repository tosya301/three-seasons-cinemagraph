# 三季港口：用代码把插画做成动态插画

![秋天的港口起风，吹成冬夜，雪化了，樱花开](docs/img/preview.webp)

一阵大风把秋天吹成冬夜，雪化了，樱花开了。58 秒，镜头一直没动，也没有剪辑。画是一张一张画好的，动作由 Python 逐帧算出来，没有用视频生成模型。

只有秋天的背景例外：那里的树、海和落叶是 シロナガス 原作里的动画，这里只换了人物，见 [来源和署名](#来源和署名)。

完整的一份在这里：[final/three-seasons_1440x1084.mp4](final/three-seasons_1440x1084.mp4)（60 帧每秒，无声）。

原尺寸 2880×2168 的在这里下载：[three-seasons_2880x2168.mp4](https://github.com/tosya301/three-seasons-cinemagraph/releases/download/v1.0/three-seasons_2880x2168.mp4)（约 370 MB）。

三个季节也可以单独下载，每支 14 秒，首尾相接，能当动态壁纸，同样是 2880×2168：秋（[浅绿外套](https://github.com/tosya301/three-seasons-cinemagraph/releases/download/v1.0/autumn_light-coat_2880x2168.mp4)、[深绿外套](https://github.com/tosya301/three-seasons-cinemagraph/releases/download/v1.0/autumn_dark-coat_2880x2168.mp4)），冬（[深绿外套](https://github.com/tosya301/three-seasons-cinemagraph/releases/download/v1.0/winter_dark-coat_2880x2168.mp4)、[浅绿外套](https://github.com/tosya301/three-seasons-cinemagraph/releases/download/v1.0/winter_light-coat_2880x2168.mp4)），[春](https://github.com/tosya301/three-seasons-cinemagraph/releases/download/v1.0/spring_2880x2168.mp4)。

这个仓库是它的制作教程，也带了一套小工具，可以把你自己的一张画做成循环动画。

## 怎么做的

![六步：画一张、画一张没有人的、拆层、跟着风动、加雪和灯、叠回去](docs/img/flow.webp)

1. **画**。让图片模型照着一个画面改，一张图只干一件事：换人、画空背景、换衣服。
2. **拆**。把人物拆成前后叠着的几层，被挡住的地方补上，人背后要有完整的风景。
3. **动**。一段里只有一条风力曲线。头发、衣服、树都去查它，只是早晚和幅度不同。脸当成一整块来动，不跟着风变形。
4. **叠**。每一帧都从后往前重新叠一遍：背景、海、远处的雪、人、近处的雪、镜头前的树枝。
5. **查**。算每一帧和前一帧差多少，跳帧、停顿、接不上的地方会自己冒出来。

## 先跑起来

要有 Python 3.12 或者更新的版本。先给它单独开一个环境，免得和电脑里别的东西打架：

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

以后每次新开一个终端，先跑一遍中间那条（Windows 上是 `.venv\Scripts\activate`）。

```bash
python starter/run.py starter/demo
```

会得到一段 12 秒、首尾相接的视频 `starter/out/demo.mp4`：

<img src="docs/img/12-demo.webp" width="320" alt="示例：海边的人，头发和花瓣在风里">

换成你自己的画：

```bash
python starter/cut.py 我的画.png 蒙版 starter/我的场景
```

怎么准备蒙版、怎么加动作，见 [第 12 章](docs/12-用自己的图做.md)。

## 教程

想直接做自己的图，先看第 12 章，再按需要看第 3、4、11 章。想看懂整支片子，从第 1 章顺着看。

| 章 | 讲什么 | 代码在哪 |
| --- | --- | --- |
| [1 看懂参考](docs/01-看懂参考.md) | 找故事，分清什么在动，量出动多远、谁先谁后 | [film/measure](film/measure) |
| [2 画图](docs/02-画图.md) | 7 张图各干什么，提示词怎么写，怎么挑 | [prompts](prompts) |
| [3 抠图、分层、补底](docs/03-抠图分层补底.md) | 拆几层，被挡住的地方怎么补，空背景从哪来 | [film/autumn](film/autumn) |
| [4 让她动起来](docs/04-让她动起来.md) | 风、头发、衣服、头、表情，怎么首尾接上 | [film/common](film/common) |
| [5 背景和飘落物](docs/05-背景和飘落物.md) | 会闪的海面，下不完的雪，翻着飞的叶子 | [film/winter](film/winter) |
| [6 冬夜的光](docs/06-冬夜的光.md) | 白天的人放进夜里，被路灯照暖的雪，慢慢亮灭的小灯 | [film/winter](film/winter) |
| [7 春天的清晨](docs/07-春天的清晨.md) | 换衣服不换人，虚焦的樱花，花瓣落在身上，打喷嚏 | [film/spring](film/spring) |
| [8 秋走进冬](docs/08-秋走进冬.md) | 不用叠化的转场：每个点都有自己的时刻表 | [film/to_winter](film/to_winter) |
| [9 化雪开花](docs/09-化雪开花.md) | 雪怎么化，花怎么开，衣服躲在花瓣底下换 | [film/to_spring](film/to_spring) |
| [10 拼接、检查、导出](docs/10-拼接检查导出.md) | 五段接成一条，三种检查，导出的参数 | [film/join.py](film/join.py) |
| [11 出错案例](docs/11-出错案例.md) | 八个最容易踩的坑，对错并排放 | [film](film) |
| [12 用自己的图做](docs/12-用自己的图做.md) | 从一张画开始，一步一步做成循环动画 | [starter](starter) |

## 这 58 秒

| 画面 | 段 | 发生什么 |
| --- | --- | --- |
| <img src="docs/img/seg-autumn.webp" width="220" alt="秋"> | **秋**<br>14 秒 | 叶子落到头上，她抬眼笑了，风又把它吹走 |
| <img src="docs/img/seg-to-winter.webp" width="220" alt="秋走进冬"> | **秋走进冬**<br>8 秒 | 大风卷走叶子，天黑下来，外套在叶子底下换掉 |
| <img src="docs/img/seg-winter.webp" width="220" alt="冬夜"> | **冬夜**<br>14 秒 | 看雪，鼻头冻红，树枝上的小灯慢慢亮灭 |
| <img src="docs/img/seg-to-spring.webp" width="220" alt="化雪开花"> | **化雪开花**<br>8 秒 | 花瓣吹进夜里，雪化，天亮，换上春装 |
| <img src="docs/img/seg-spring.webp" width="220" alt="春"> | **春**<br>14 秒 | 花瓣落在鼻尖，打了个小喷嚏，歪头笑 |

三季各自都是首尾相接的，可以单独当动态壁纸。

## 仓库里有什么

```text
starter/     小工具：切图、加动作、渲成循环视频，带一个能直接跑的示例
docs/        12 章教程和配图
film/        成片的全部代码，按段分文件夹
prompts/     7 张图的提示词全文
assets/      图层、背景、樱花、夜里的海面
final/       成片，1440 宽
```

**能直接跑的**：`starter/`，和整段冬夜。冬夜只用仓库里的素材：

```bash
python -m film.winter.prepare
```

```bash
python -m film.winter.scene 视频 冬夜.mp4
```

中间文件占 7.4 GB，在 18 核的电脑上渲 46 秒。

**拿来读的**：秋天、春天和两段转场。它们要用到原片的海面和树，仓库里没有放原片，顺序和依赖写在 [第 10 章](docs/10-拼接检查导出.md)。

`film/` 里有不少中文的变量名，比如「右发」「围巾」「风」，Python 认得，照着画面找更方便。

## 用到的工具和花费

| 用来 | 工具 |
| --- | --- |
| 写代码 | Claude Code（Opus 5.6） |
| 画图 | Nano Banana 3，跑了 15 张，约 2.7 美元 |
| 动画和合成 | Python 3.12：NumPy、OpenCV、SciPy、Numba |
| 镜头前的樱花 | Blender 5.3 |
| 放大参考片段 | Real-ESRGAN（realesr-animevideov3） |
| 压视频 | ffmpeg（x264） |

全部在 macOS 上做的，别的系统没有试过。

## 没放进仓库的

- 参考的原片，以及带有原作人物的画面。
- 角色的官方立绘，和从它做出来的头部特征图。
- 秋天生成的整图，只放了抠好的人物图层；还有给深绿外套当配色参考的那一张，是同一个人的另一套配色，也是生成的。
- 调用图片模型、放大视频用的通用脚本。
- 2880 宽的视频。58 秒的成片一个文件就超过了 GitHub 仓库 100 MB 的上限，所以和三个季节的循环一起放在 [Releases](https://github.com/tosya301/three-seasons-cinemagraph/releases) 里。

## 来源和署名

- **原作**：シロナガス 的 [循环动画](https://x.com/shironagasu_ai/status/2136234752915153053)。秋天的树、海和落叶就是原作的动画画面，只换了人物：头、头发、发饰和衣服的颜色是新的，站姿、衣服的款式、动作和里面的小故事都是照原作来的。冬夜和春天的背景是在原作的画面上改画的（`assets/spring/generated/` 里两张 base 底稿用的也是原作的背景），海面的闪光逐帧取自原作，再换成夜里和清晨的颜色。
- **这里新做的**：换过的人物，冬夜的雪、灯和动作，春天的树、花和动作，两段转场，以及全部代码。
- **方法**：做动态插画的思路最早学自作者写的 [制作文章](https://note.com/shironagasu_ai/n/n70c57294bb90) 和 [制作过程介绍](https://x.com/shironagasu_ai/status/2135899837392703693)。
- **角色**：明前奶绿，形象归其权利人所有。仓库里的人物图是用图片模型生成的同人图，不是官方立绘。
- **制作**：3322LL
