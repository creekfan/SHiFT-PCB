"""Run SHiFT-PCB on three sample boards or on your own 640 x 640 images."""
import argparse
import json
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
COLORS = ("#D43D45", "#267DC6", "#CE7900", "#7954C9", "#008B6A", "#C62D75")
SUFFIXES = {".jpg", ".jpeg", ".png"}


def input_paths(paths):
    if not paths:
        from examples.sample_inputs import sample_paths
        return sample_paths()
    images = []
    for path in paths:
        if path.is_dir():
            images.extend(sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES))
        elif path.is_file() and path.suffix.lower() in SUFFIXES:
            images.append(path)
        else:
            raise ValueError(f"Expected a JPEG, PNG or image directory: {path}")
    if not images:
        raise ValueError("The input directory contains no JPEG or PNG files.")
    return images


def label_position(box, width, height, occupied, size):
    x, y, right, bottom = box
    candidates = [(x, y - height), (x, bottom + 1), (right + 1, y), (x - width, y)]
    options = []
    for left, top in candidates:
        left = max(0, min(left, size[0] - width))
        top = max(0, min(top, size[1] - height))
        label = (left, top, left + width, top + height)
        overlap = sum(max(0, min(label[2], b[2]) - max(left, b[0])) *
                      max(0, min(label[3], b[3]) - max(top, b[1])) for b in occupied)
        options.append((overlap, label))
    return min(options, key=lambda pair: pair[0])[1]


def save_prediction(image, image_path, detections, windows, model, folder):
    folder.mkdir()
    (folder / "masks").mkdir()
    overlay = image.convert("RGB")
    records = []
    for number, detection in enumerate(detections, 1):
        label = int(detection["label"])
        mask = Image.fromarray(detection["mask"].detach().cpu().numpy())
        bitmap = mask.convert("L")
        filename = f"masks/{number:02d}-{model.names[label - 1]}.png"
        bitmap.save(folder / filename)
        color = COLORS[label - 1]
        overlay.paste(color, (0, 0, *image.size), bitmap.point(lambda value: round(value * 0.75)))
        records.append({
            "class_id": label, "class": model.names[label - 1], "score": float(detection["score"]),
            "bbox_xyxy": [int(v) for v in detection["box"]], "area_px": bitmap.histogram()[255],
            "mask": filename,
        })

    draw = ImageDraw.Draw(overlay)
    font = ImageFont.load_default(size=16)
    occupied = [r["bbox_xyxy"] for r in records]
    for record in records:
        color = COLORS[record["class_id"] - 1]
        x, y, right, bottom = record["bbox_xyxy"]
        draw.rectangle((x, y, right - 1, bottom - 1), outline=color, width=2)
        label = f"{record['class']} {record['score']:.3f}"
        label_box = label_position(
            record["bbox_xyxy"], int(draw.textlength(label, font=font)) + 12, 23, occupied, overlay.size
        )
        left, top = label_box[:2]
        draw.rectangle(label_box, fill="#182938")
        draw.rectangle((left, top, left + 3, label_box[3]), fill=color)
        draw.text((left + 7, top + 3), label, fill="white", font=font)
        occupied.append(label_box)
    overlay.save(folder / "overlay.png")
    report = {
        "image": image_path.name, "size_wh": list(image.size), "selected_windows": [int(w) for w in windows],
        "alarm_threshold": model.alarm, "instances": records,
    }
    (folder / "prediction.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return overlay


def save_overview(results, path):
    columns = min(3, len(results))
    width, header, pad = 432, 64, 12
    rows = (len(results) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * (width + pad) + pad, rows * (width + header + pad) + pad), "#EFF3F6")
    draw = ImageDraw.Draw(sheet)
    for i, (name, n, overlay) in enumerate(results):
        left = pad + (i % columns) * (width + pad)
        top = pad + (i // columns) * (width + header + pad)
        draw.rectangle((left, top, left + width - 1, top + header), fill="white")
        draw.text((left + 10, top + 6), name, fill="#172C3C", font=ImageFont.load_default(size=22))
        summary = "No alarms" if n == 0 else f"{n} defect instance{'s' if n != 1 else ''}"
        draw.text((left + 10, top + 34), summary, fill="#3E596B", font=ImageFont.load_default(size=17))
        sheet.paste(overlay.resize((width, width), Image.Resampling.LANCZOS), (left, top + header))
    sheet.save(path)


def run(args):
    import cv2
    import torch
    from inference.detector import Detector
    from release_assets import get_weights

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("SHiFT-PCB requires a CUDA-enabled PyTorch installation and a GPU with native bfloat16 support.")
    images = input_paths(args.input)
    for path in images:
        with Image.open(path) as board:
            if board.size != (640, 640):
                raise ValueError(f"{path.name}: expected a native 640 x 640 image, got {board.size}.")
    torch.set_num_threads(2)
    cv2.setNumThreads(0)
    model = Detector(get_weights(args.weights))
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".demo-", dir=args.output) as temporary:
        work = Path(temporary) / "results"
        work.mkdir()
        previews = []
        page = 1
        for index, path in enumerate(images, 1):
            with Image.open(path) as image:
                alarms, windows = model.predict(image)
                folder = work / f"{index:02d}-{path.stem}"
                overlay = save_prediction(image, path, alarms, windows, model, folder)
            previews.append((path.name, len(alarms), overlay))
            print(f"[{index}/{len(images)}] {path.name}: {len(alarms)} alarms, {len(windows)}/9 windows", flush=True)
            if len(previews) == 12 or index == len(images):
                name = "overview.png" if page == 1 else f"overview-{page:02d}.png"
                save_overview(previews, work / name)
                previews.clear()
                page += 1
        for index in count(1):
            dest = args.output / f"run-{index:03d}"
            if not dest.exists():
                try:
                    work.rename(dest)
                except OSError:
                    if not dest.exists():
                        raise
                    continue
                break
    print(f"Results: {(dest / 'overview.png').resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", help="JPEG/PNG files or folders (default: three DeepPCB tiles)")
    parser.add_argument("--weights", type=Path, help="Directory of unpacked frozen weights")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs", help="Parent directory for new result folders")
    try:
        run(parser.parse_args())
    except (OSError, ValueError, RuntimeError, BadZipFile, KeyError) as error:
        raise SystemExit(f"Demo failed: {error}") from None
