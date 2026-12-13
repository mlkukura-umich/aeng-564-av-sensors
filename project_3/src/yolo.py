"""YOLO camera detector. Subcommands:

  detect     write KITTI-format detections (confidence 0, top 300 boxes per frame) for a list of frames
  verify     regenerate 20 evaluation frames with the fine-tuned weights and compare them with the stored detections
  finetune   fine-tune YOLO26n on KITTI (Mac, MPS) and score it on the 1,000 evaluation frames

`detect` only needs ultralytics, so it also runs on a rented GPU machine."""
import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KITTI_NAMES = ["Car", "Pedestrian", "Cyclist"]
LINE = "%s -1 -1 -10 %.4f %.4f %.4f %.4f -1 -1 -1 -1000 -1000 -1000 -10 %.4f\n"


def predict(model, image, device=None):
    """Detections of one image, best first, as (class, [x1, y1, x2, y2], score), and ultralytics' timing in ms."""
    r = model(str(image), conf=0.0, max_det=300, device=device, verbose=False)[0]
    dets = [(KITTI_NAMES[int(b.cls.item())], b.xyxy[0].tolist(), float(b.conf.item())) for b in r.boxes]
    return sorted(dets, key=lambda d: -d[2]), r.speed


def write_detections(path, dets):
    Path(path).write_text("".join(LINE % (name, *box, score) for name, box, score in dets))


def detect(args):
    from ultralytics import YOLO
    model = YOLO(args.weights)
    ids = [l.strip() for l in open(args.ids) if l.strip()]
    device = int(args.device) if args.device and args.device.isdigit() else args.device
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    speeds, total_ms = [], []
    for k, f in enumerate(ids):
        t0 = time.perf_counter()
        dets, speed = predict(model, Path(args.images) / f"{f}.png", device)
        total_ms.append((time.perf_counter() - t0) * 1000)
        speeds.append(speed)
        write_detections(out / f"{f}.txt", dets)
        if k % 100 == 0:
            print(k, "/", len(ids), flush=True)
    if args.timing:
        import torch
        import ultralytics
        warmup = 10

        def mean(values):
            return sum(values[warmup:]) / len(values[warmup:])
        res = {key + "_ms_mean": mean([s[key] for s in speeds]) for key in ("inference", "preprocess", "postprocess")}
        res["model_ms_mean"] = res["inference_ms_mean"] + res["preprocess_ms_mean"] + res["postprocess_ms_mean"]
        res.update(end_to_end_ms_mean=mean(total_ms), frames=len(ids), warmup_excluded=warmup, batch=1, weights=args.weights, device=str(device),
                   gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, ultralytics=ultralytics.__version__, torch=torch.__version__)
        (out.parent / f"{out.name}_timing.json").write_text(json.dumps(res, indent=2))
        print(json.dumps(res))


def verify():
    import torch
    from torchvision.ops import box_iou
    from ultralytics import YOLO
    model = YOLO(str(ROOT / "results/yolo_finetune/yolo26n/weights/last.pt"))
    ids = [l.strip() for l in open(ROOT / "data/eval1000_frame_ids.txt") if l.strip()][::50][:20]
    from common import EVAL, fetch_from_zip
    fetch_from_zip("data_object_image_2.zip", [(f"training/image_2/{i}.png", EVAL / "image_2" / f"{i}.png") for i in ids])
    for f in ids:
        dets, _ = predict(model, ROOT / "data/eval1000/image_2" / f"{f}.png", "cpu")
        stored = [l.split() for l in (ROOT / "results/eval1000/yolo_finetuned/yolo26n_last" / f"{f}.txt").read_text().splitlines()]
        # pair each stored detection (score >= 0.3) with the unused new detection of the same class that overlaps it most (IoU >= 0.95)
        new = [d for d in dets if d[2] >= 0.3]
        old = [(r[0], [float(x) for x in r[4:8]], float(r[-1])) for r in stored if float(r[-1]) >= 0.3]
        iou = box_iou(torch.tensor([o[1] for o in old], dtype=torch.float64).reshape(-1, 4), torch.tensor([n[1] for n in new], dtype=torch.float64).reshape(-1, 4))
        used, box, score = set(), 0.0, 0.0
        for i, o in enumerate(old):
            best, j = max(((float(iou[i, j]), j) for j, n in enumerate(new) if j not in used and n[0] == o[0]), default=(0.0, -1))
            if best >= 0.95:
                used.add(j)
                box = max(box, max(abs(a - b) for a, b in zip(o[1], new[j][1])))
                score = max(score, abs(o[2] - new[j][2]))
        print(f, len(dets), "max box diff %.5f px, max score diff %.5f, mismatches %d" % (box, score, len(old) + len(new) - 2 * len(used)))


def finetune():
    """Fine-tunes YOLO26n on the first 1,500 frames of KITTI's train list, with 150 other frames (outside the evaluation set) to watch training,
    then scores last.pt and best.pt on the 1,000 evaluation frames."""
    import os
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import numpy as np
    from PIL import Image
    from ultralytics import YOLO
    from common import EVAL, EVAL_IDS_FILE, evaluate_subset, fetch_from_zip, kitti_split, load_eval_ground_truth, read_list

    data = ROOT / "data" / "yolo_kitti"
    res_dir = ROOT / "results" / "yolo_finetune"
    eval_out = ROOT / "results" / "eval1000" / "yolo_finetuned"
    eval_ids = read_list(EVAL_IDS_FILE)

    # 1. data: 1,500 training frames and 150 monitoring frames, labels converted to YOLO format
    train_ids = sorted(kitti_split("train.txt")[:1500])
    pool = sorted(set(kitti_split("val.txt")) - set(eval_ids))
    monitor_ids = sorted(np.random.default_rng(0).choice(pool, 150, replace=False).tolist())
    assert not set(train_ids) & set(eval_ids), "train and evaluation frames overlap"
    for split, ids in (("train", train_ids), ("val", monitor_ids)):
        fetch_from_zip("data_object_image_2.zip", [(f"training/image_2/{i}.png", data / "images" / split / f"{i}.png") for i in ids])
        fetch_from_zip("data_object_label_2.zip", [(f"training/label_2/{i}.txt", data / "raw" / split / f"{i}.txt") for i in ids])
        (data / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i in ids:
            w, h = Image.open(data / "images" / split / f"{i}.png").size
            lines = []
            for l in (data / "raw" / split / f"{i}.txt").read_text().splitlines():
                p = l.split()
                if not p or p[0] not in KITTI_NAMES:
                    continue
                x1, x2 = np.clip([float(p[4]), float(p[6])], 0.0, w)
                y1, y2 = np.clip([float(p[5]), float(p[7])], 0.0, h)
                if x2 - x1 >= 1 and y2 - y1 >= 1:
                    lines.append(f"{KITTI_NAMES.index(p[0])} {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}")
            (data / "labels" / split / f"{i}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    (data / "kitti3.yaml").write_text(f"path: {data}\ntrain: images/train\nval: images/val\nnames:\n  0: Car\n  1: Pedestrian\n  2: Cyclist\n")

    # 2. training
    t0 = time.time()
    YOLO("yolo26n.pt").train(data=str(data / "kitti3.yaml"), epochs=50, imgsz=640, batch=16, seed=0, device="mps", workers=4,
                             project=str(res_dir), name="yolo26n", exist_ok=True, plots=False, verbose=False)
    summary = {"settings": {"imgsz": 640, "epochs": 50, "device": "mps", "batch": 16, "seed": 0}, "train_seconds": round(time.time() - t0)}

    # 3. detections and AP on the 1,000 evaluation frames, from the last and the best epoch
    fetch_from_zip("data_object_image_2.zip", [(f"training/image_2/{i}.png", EVAL / "image_2" / f"{i}.png") for i in eval_ids])
    gt = load_eval_ground_truth(eval_ids)
    for which in ("last", "best"):
        model = YOLO(str(res_dir / "yolo26n" / "weights" / f"{which}.pt"))
        out = eval_out / f"yolo26n_{which}"
        out.mkdir(parents=True, exist_ok=True)
        preds = {}
        for f in eval_ids:
            dets, _ = predict(model, EVAL / "image_2" / f"{f}.png", "cpu")
            write_detections(out / f"{f}.txt", dets)
            preds[f] = [{"class": n, "bbox": b, "score": s} for n, b, s in dets]
        m = evaluate_subset(preds, gt, classes=KITTI_NAMES)
        summary[which] = {"AP_moderate": {c: round(m[c]["ap_moderate"], 3) for c in KITTI_NAMES}, "mAP": round(m["overall"]["mAP"], 3)}
        print(which, summary[which], flush=True)
    (eval_out / "summary.json").write_text(json.dumps({"runs": {"yolo26n": summary}}, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("detect", help="write KITTI-format detections")
    d.add_argument("--weights", required=True)
    d.add_argument("--images", required=True, help="folder of <id>.png")
    d.add_argument("--ids", required=True, help="text file of frame ids")
    d.add_argument("--out", required=True)
    d.add_argument("--device", help="cpu, or a GPU index such as 0")
    d.add_argument("--timing", action="store_true", help="write <out>_timing.json (batch 1, first 10 frames excluded)")
    sub.add_parser("verify", help="compare 20 regenerated frames with the stored detections")
    sub.add_parser("finetune", help="fine-tune and score (hours)")
    a = ap.parse_args()
    if a.cmd == "detect":
        detect(a)
    elif a.cmd == "verify":
        verify()
    else:
        finetune()


if __name__ == "__main__":
    main()
