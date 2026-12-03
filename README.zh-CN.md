# SHiFT-PCB

[English](README.md) | **简体中文**

从一张 640 × 640 的 PCB 图像中分割六类微小缺陷。准备好下方环境后，在仓库根目录执行

```bash
python demo.py
```

默认一次检查三张真实 DeepPCB 图像。我们从开发集挑选了六类缺陷同板出现、细长短路、正常走线三个例子。模型只加载一次，每张图独立推理。完成后打开 **`outputs/run-001/overview.png`** 查看三张结果。再次运行会生成新的编号目录。

| 默认样例 | 内容 | 冻结模型的参考报警数 |
| --- | --- | ---: |
| `00041176_test.jpg` | 同一张板上有六类缺陷，8 个实例均与复核掩膜匹配 | 8 |
| `00041165_test.jpg` | 7 个缺陷实例，含一处预测紧框宽 82 像素的细长短路 | 7 |
| `00041001_temp.jpg` | 独立送检的正常板 | 0 |

每张图的子目录包含带类别和分数的 `overlay.png`、逐实例二值 PNG 掩膜 `masks/` 和记录类别、分数、边界框、面积及入选窗的 `prediction.json`。框使用原图坐标 `[left, top, right, bottom)`，窗编号从 0 开始。正常样例的实例列表为空。

## 安装与首次运行

实测环境为 Linux、RTX 3090、Python 3.13.11、PyTorch 2.11.0（CUDA 12.8）和 Transformers 4.57.3。三个样例的筛窗结果、15 个报警实例的类别、分数、边界框和逐像素掩膜均与冻结记录一致。新环境需要支持原生 BF16 的 NVIDIA CUDA GPU。[PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/#v2110)

```bash
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python demo.py
```

从 GitHub 克隆仓库后，脚本首次运行会从该仓库的 `weights-v1` Release 获取 `shift-pcb-seed43.zip`，逐文件校验 SHA-256 并缓存到 `weights/`。使用 GitHub 的 Download ZIP 时，把同名权重包放在 `demo.py` 旁边即可。三张示例从 DeepPCB 官方固定版本下载并校验，缓存在 `examples/cache/`。两项缓存齐备后可以离线运行。[DeepPCB 样例来源及研究用途说明](https://github.com/tangsanli5201/DeepPCB/tree/08e98c4db5922613fb97176eb3d6497d48260cb1)

## 使用自己的图片

```bash
python demo.py --input board.jpg
python demo.py --input my_boards/ --output results/
```

支持原生 640 × 640 的 JPEG 和 PNG。类别依次为开路、短路、鼠咬、毛刺、多余铜、针孔。默认使用冻结种子 43，实例报警阈值为 `0.7558036312097456`。已有解压权重时可用 `--weights path/to/weights` 指定目录。

视觉编码器取自 Qwen3-VL-4B-Instruct。正负文本原型由 CLIP 编码并固化在分割头权重中。[模型来源与许可](third_party/NOTICE.md)
