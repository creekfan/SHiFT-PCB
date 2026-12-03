# SHiFT-PCB

**English** | [简体中文](README.zh-CN.md)

SHiFT-PCB segments six types of tiny defects in a single 640 × 640 printed circuit board (PCB) image. Once the dependencies are installed, run the demo from the repository root.

```bash
python demo.py
```

The demo loads the model once and inspects three images independently. These examples were selected from the DeepPCB development set. Open `outputs/run-001/overview.png` to see all three results side by side. Each subsequent run creates a new numbered directory.

| Sample | What to look for | Reference detections |
| --- | --- | ---: |
| `00041176_test.jpg` | All six defect classes on one board. All eight detections match reviewed instance masks. | 8 |
| `00041165_test.jpg` | Seven defects, including a thin short circuit whose predicted bounding box is 82 pixels wide. | 7 |
| `00041001_temp.jpg` | A defect-free board inspected on its own. | 0 |

Each image has its own output directory. `overlay.png` shows the detections with class labels and scores. `masks/` contains one binary PNG per detected instance. `prediction.json` records each instance's class, score, bounding box and area in pixels, along with the selected windows for the image. Box coordinates are in the original image, with the right and bottom edges excluded. Window indices start at zero. The normal example produces an empty instance list.

## Installation and first run

Use an NVIDIA CUDA GPU with native BF16 support. The demo was verified on Linux with an RTX 3090, Python 3.13.11, PyTorch 2.11.0 (CUDA 12.8) and Transformers 4.57.3. On that setup, the selected windows for all three images and the classes, scores, boxes and mask pixels for all 15 detections matched the archived predictions exactly. [PyTorch installation guide](https://pytorch.org/get-started/previous-versions/#v2110)

```bash
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python demo.py
```

In a GitHub clone, the first run downloads `shift-pcb-seed43.zip`, verifies each weight and configuration file against its SHA-256 digest, and caches the files in `weights/`. If you used GitHub's **Download ZIP**, download the weight archive separately and place it next to `demo.py`. [Download the weights](https://github.com/creekfan/SHiFT-PCB/releases/tag/weights-v1)

The demo also downloads the three sample images from a pinned DeepPCB revision, verifies their checksums, and caches them in `examples/cache/`. Once both caches are populated, the demo runs offline. [DeepPCB sample source and research-use terms](https://github.com/tangsanli5201/DeepPCB/tree/08e98c4db5922613fb97176eb3d6497d48260cb1)

## Run on your own images

```bash
python demo.py --input board.jpg
python demo.py --input my_boards/ --output results/
```

Supply JPEG or PNG images at their native 640 × 640 resolution. The six classes, in model order, are open circuit, short circuit, mousebite, spur, spurious copper and pin-hole. The demo uses the frozen seed-43 checkpoint and an instance alarm threshold of `0.7558036312097456`. To use an existing directory of unpacked weights, pass `--weights path/to/weights`.

The visual encoder comes from Qwen3-VL-4B-Instruct. The segmentation heads store the positive and negative prompt embeddings produced by the CLIP text encoder. [Model sources and licenses](third_party/NOTICE.md)
