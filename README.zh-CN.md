<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/OpenSentia-dark.svg">
    <img src="docs/assets/OpenSentia.svg" width="320" alt="OpenSentia">
  </picture>
</h1>

<p align="center"><strong>在可编程的世界中研究感知。</strong></p>

<p align="center"><a href="CHANGELOG.md"><code>Alpha</code></a> <a href="docs/INSTALL.md"><code>Python 3.11+</code></a> <a href="LICENSE"><code>Apache-2.0</code></a></p>

<p align="center">
  <a href="#快速开始">快速开始</a> ·
  <a href="#python-api">Python API</a> ·
  <a href="#实验示例">实验示例</a> ·
  <a href="docs/README.md">文档</a> ·
  <a href="README.md">English</a>
</p>

## 概览

<!-- package:start -->
**OpenSentia** 是一个开源 Python 框架，用于研究 AI 智能体的具身感知与认知。你可以控制每个智能体能感知什么、信号何时到达，以及它的动作如何改变下一次观察。

[![物理场景、双目观察者和交付给外部模型的感官信号。点击放大。](docs/assets/opensentia-overview.png)](docs/assets/opensentia-overview.png)

## 快速开始

<!-- install:start -->
建议使用全新的 **64 位 CPython 3.12** 环境。快速实验与 Python 示例在 CPU 上即可运行，无需 GPU 或已训练的模型。

如果已有[核验过的预编译 wheel](docs/CANDIDATE.md)，在文件所在目录运行对应平台的命令，无需安装 Rust。

Windows x64

```powershell
python -m pip install --only-binary=:all: ./opensentia-0.0.1a0-cp311-abi3-win_amd64.whl
```

Linux x86_64（glibc 2.28+）

```bash
python -m pip install --only-binary=:all: ./opensentia-0.0.1a0-cp311-abi3-manylinux_2_28_x86_64.whl
```

**从源码安装**时，准备好 [Rust、Cargo 和平台链接器](docs/INSTALL.md) 后，在仓库根目录执行 `python -m pip install .`。

<!-- install:end -->
### 相同的画面，不同的未来

运动历史不同，双眼拍到的画面能完全相同吗？在两次实验中，小球在 200 毫秒时经过同一位置，运动方向相反。请使用新的输出目录。

```bash
opensentia demo same-now --out crossing
```

```text
Verified stereo pair   crossing
past     tick     0   changed bytes   left_eye 5813, right_eye 5815
now      tick  9600   changed bytes   left_eye 0, right_eye 0
future   tick 19200   changed bytes   left_eye 5813, right_eye 5815
```

在 **200 毫秒**（第 9,600 刻）曝光的画面中，左右眼各自逐字节相同。0 和 400 毫秒时，两眼均有差异。运行 `opensentia verify crossing` 可从录制中独立复算。这样就核实了输入条件。模型是否利用了过去的信息，还需要另做实验。

## Python API

**OpenSentia 模拟世界、身体和感官。智能由你来实现。**

给双目观察者装上能左右转动的头部。下面的控制器只读取经过 5 毫秒延迟后送达的最新左眼画面，转头跟踪移动的红球。

<!-- run: +4.5 px -->
```python
import numpy as np
from opensentia import Joint, Observer, Scene, World

world = World(gravity=(0, 0, 0), floor_z_m=None)
world.add_sphere(
    "ball", position=(0.15, 1, 1.1), velocity_m_s=(0.1, 0, 0), color="#ef4530"
)
eyes = Observer.stereo(resolution=(160, 120), joint=Joint.rotation(("yaw",)), delay="5ms")

with Scene(world, eyes, render="flat3d").run(device="cpu") as env:
    port = env.port()
    for _ in range(30):
        env.advance(frames=1)
        left = port.read()["rgb"].latest().eye("left_eye")
        _, x = np.nonzero(left[..., 0] > 200)
        if x.size:
            offset = x.mean() + 0.5 - left.shape[1] / 2
            port.act(head={"yaw": -0.04 * offset})
            print(f"{offset:+.1f} px")
```

经过 30 帧，球心相对画面中心的水平偏移从 `+16.3 px` 降至 `+4.5 px`。你可以用[自己的模型](docs/MODELS.md)替换颜色阈值和转向规则。

## 核心能力

| 能力 | 你可以控制什么 |
| --- | --- |
| [物理世界](docs/ENVIRONMENT.md) | 放置物体、载入网格，指定质量、摩擦和碰撞几何。 |
| [虚拟观察者](docs/OBSERVERS.md) | 独立控制头部与眼睛，选择单目、双目或复眼视觉。 |
| [多模态感知](docs/OBSERVERS.md) | 组合视觉、听觉、触觉、惯性信号和关节反馈。 |
| [感官时序](docs/REFERENCE.md) | 为各通道设置曝光窗口、采样频率和交付延迟。 |
| [录制与恢复](docs/OBSERVATION.md) | 回放实际交付的样本，或从同一仿真状态分叉，尝试不同动作。 |
| [GPU 执行](docs/GPU.md) | 在设备上渲染和处理信号，在支持的硬件上并行运行多个世界。 |
| [感知插件](docs/PLUGINS.md) | 自定义感官的采样方式、信号变换和编码。 |
| [模型接入](docs/MODELS.md) | 读取 NumPy 数组，或通过 DLPack 共享设备缓冲区。 |

## 实验复现

- **智能体收到了什么？** 感官端口只交付已获授权且已经到达的信号。宿主可以独立检查世界状态。
- **什么条件发生了变化？** 从运行中的仿真分叉，保留感官历史和在途样本，只改变一个动作。
- **别人如何核验？** 保存 `.osr` 录制，核验完整性，并对照曝光、到达和应用读取的时刻。

<!-- package:end -->
## 实验示例

- [遮挡与换位](examples/bench.py) · 侧向移动能让两只眼睛都看到被遮挡的物体吗？
- [主动视觉](examples/active_vision.py) · 保持头部静止，只转动眼睛，画面会怎样变化？
- [多模态接触](examples/contact.py) · 积木桥落地时，触觉、声音和下一帧图像哪个先到？需要 `physics` 附加依赖。

## 给 AI 编程助手

编程助手可以通过结构化输出检查场景定义、生成配方并验证录制。在新的工作目录中运行以下命令。

```bash
opensentia schema scene --json
opensentia init flight --json
opensentia validate flight.yaml --device cpu --json
opensentia run flight.yaml --device cpu --duration 100ms --out experiment --json
opensentia verify experiment --json
```

预检、错误处理和安全重试见[操作指南](src/opensentia/AGENT.md)。

## 文档

[首次实验](docs/TUTORIALS.md) · [Python 参考](docs/API.md) · [命令行](docs/CLI.md) · [场景配方](docs/CONFIG.md) · [平台实测范围](docs/PLATFORMS.md)

## 参与贡献

欢迎提交能复现问题的小场景、缺陷报告和代码。请阅读[贡献指南](CONTRIBUTING.md)、[科研纠错流程](GOVERNANCE.md)和[安全报告政策](SECURITY.md)。

## 科研引用

如果在研究中使用了 OpenSentia，请按 [CITATION.cff](CITATION.cff) 引用 **Mingyu Huang, OpenSentia**，并记录实际使用的构建版本。

## 许可证

[Apache-2.0](LICENSE)。OpenSentia 品牌和 Logo 由 Foreloop Lab 所有和管理。Logo 图稿不在许可证授权范围内。详见[授权范围和第三方声明](docs/PROJECT.md)。
