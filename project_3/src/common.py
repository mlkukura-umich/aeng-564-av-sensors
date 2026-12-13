"""Paths, file readers, and the KITTI 2D-box average precision (moderate difficulty, 40-point) shared by the scripts."""
import glob
import math
import pickle
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import box_iou

from third_party.pcdet_vendored import eval_class, get_label_anno, get_mAP_R40

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
EVAL = DATA / "eval1000"
RESULTS = ROOT / "results"
E = RESULTS / "eval1000"
F = RESULTS / "eval1000_ftyolo"
EVAL_IDS_FILE = DATA / "eval1000_frame_ids.txt"
KITTI_S3 = "https://s3.eu-central-1.amazonaws.com/avg-kitti"
SPLITS_URL = "https://raw.githubusercontent.com/traveller59/second.pytorch/master/second/data/ImageSets/"

CLASSES = ["Car", "Pedestrian", "Cyclist"]
SHORT = {"Car": "car", "Pedestrian": "ped", "Cyclist": "cyc"}
THR = {"Car": 0.7, "Pedestrian": 0.5, "Cyclist": 0.5}  # minimum IoU for a match
MODERATE = 1


def read_list(path):
    return [line.strip() for line in open(path) if line.strip()]


def eval_ids():
    return read_list(EVAL_IDS_FILE)


def kitti_split(name):
    """Frame IDs of one of KITTI's standard split lists (train.txt or val.txt)."""
    text = urllib.request.urlopen(SPLITS_URL + name).read().decode()
    return [line.strip() for line in text.splitlines() if line.strip()]


def iou(a, b):
    """IoU of two (x1, y1, x2, y2) boxes."""
    return float(box_iou(torch.tensor([a], dtype=torch.float64), torch.tensor([b], dtype=torch.float64))[0, 0])


def read_kitti_detections(path):
    """Detections of a KITTI-format file as {class, bbox, score}, plus dist when the file has a 3D location."""
    detections = []
    for line in Path(path).read_text().strip().splitlines():
        fields = line.split()
        det = {"class": fields[0], "bbox": tuple(float(x) for x in fields[4:8]), "score": float(fields[15])}
        if float(fields[13]) > -999:
            det["dist"] = math.hypot(float(fields[11]), float(fields[13]))
        detections.append(det)
    return detections


def load_txt(directory, ids):
    """{frame: detections of the three classes} from a folder of <id>.txt detection files."""
    return {f: [d for d in read_kitti_detections(Path(directory) / f"{f}.txt") if d["class"] in CLASSES] for f in ids}


def result_pkl(base, short, tag):
    """Path of the CLOCs result pickle <base>/<short>/<tag>/res/step_*/result.pkl, or None."""
    hits = glob.glob(str(Path(base) / short / tag / "res" / "step_*" / "result.pkl"))
    return hits[0] if hits else None


def pkl_detections(path, cls):
    """{frame: detections of class cls} from one CLOCs result pickle."""
    out = {}
    for frame in pickle.load(open(path, "rb")):
        if len(frame["image_idx"]) == 0:
            continue
        out["%06d" % int(frame["image_idx"][0])] = [
            {"class": str(n), "bbox": [float(v) for v in b], "score": float(s), "dist": math.hypot(float(loc[0]), float(loc[2]))}
            for n, b, s, loc in zip(frame["name"], frame["bbox"], frame["score"], frame["location"]) if str(n) == cls]
    return out


def load_pkls(base, tag, ids):
    """{frame: detections} of all three classes, from the per-class result pickles of one trial."""
    out = {f: [] for f in ids}
    for cls in CLASSES:
        for f, dets in pkl_detections(result_pkl(base, SHORT[cls], tag), cls).items():
            if f in out:
                out[f] += dets
    return out


def load_eval_ground_truth(frame_ids, label_dir=EVAL / "label_2"):
    """All KITTI labels (neighbour classes and DontCare included, so the evaluator ignores them instead of counting false positives)."""
    out = {}
    for fid in frame_ids:
        anno = get_label_anno(Path(label_dir) / f"{fid}.txt")
        out[fid] = []
        for i in range(len(anno["name"])):
            out[fid].append({"class": str(anno["name"][i]), "bbox": tuple(float(x) for x in anno["bbox"][i]),
                             "truncated": float(anno["truncated"][i]), "occluded": float(anno["occluded"][i]),
                             "dist": math.hypot(float(anno["location"][i][0]), float(anno["location"][i][2]))})
    return out


def fetch_from_zip(zip_name, members, threads=8):
    """Downloads members, a list of (path inside the KITTI zip, destination Path), by partial zip reads; skips files already present."""
    from remotezip import RemoteZip
    todo = [(m, Path(d)) for m, d in members if not Path(d).exists() or Path(d).stat().st_size == 0]

    def download(chunk):
        with RemoteZip(f"{KITTI_S3}/{zip_name}") as z:
            for member, dest in chunk:
                dest.parent.mkdir(parents=True, exist_ok=True)
                part = dest.with_name(dest.name + ".part")
                part.write_bytes(z.read(member))
                part.replace(dest)
        return len(chunk)

    chunks = [todo[i::threads] for i in range(min(threads, len(todo)))]
    with ThreadPoolExecutor(threads) as pool:
        return sum(pool.map(download, chunks))


def to_kitti_anno(detections, is_label):
    """Arrays in the layout the OpenPCDet evaluator reads."""
    n = len(detections)
    anno = {"name": np.array([d["class"] for d in detections]) if n else np.array([], dtype="<U16"),
            "bbox": np.array([d["bbox"] for d in detections], dtype=np.float64) if n else np.zeros((0, 4)),
            "alpha": np.zeros(n)}
    if is_label:
        anno["truncated"] = np.array([d.get("truncated", 0.0) for d in detections], dtype=np.float64)
        anno["occluded"] = np.array([d.get("occluded", 0.0) for d in detections], dtype=np.float64)
    else:
        anno["score"] = np.array([d["score"] for d in detections], dtype=np.float64)
    return anno


def evaluate_subset(predictions_by_frame, ground_truth_by_frame, classes=None):
    """Per-class moderate R40 AP ('ap_moderate', 'num_gt') plus 'overall' ('mAP' = mean over classes, 'num_gt').
    Both arguments are {frame_id: [{'class', 'bbox', 'score' (detections), 'truncated'/'occluded' (labels)}]}."""
    if classes is None:
        classes = sorted({d["class"] for dets in ground_truth_by_frame.values() for d in dets})
    frame_ids = sorted(set(predictions_by_frame) & set(ground_truth_by_frame))
    dt_annos = [to_kitti_anno(predictions_by_frame[f], is_label=False) for f in frame_ids]
    gt_annos = [to_kitti_anno(ground_truth_by_frame[f], is_label=True) for f in frame_ids]

    results = {}
    for cls in classes:
        num_gt = int(sum((g["name"] == cls).sum() for g in gt_annos))
        if num_gt == 0 or cls not in CLASSES:
            results[cls] = {"ap_moderate": float("nan"), "num_gt": num_gt}
            continue
        min_overlaps = np.full((1, 1, 1), THR[cls])
        ret = eval_class(gt_annos, dt_annos, [CLASSES.index(cls)], [MODERATE], metric=0, min_overlaps=min_overlaps, compute_aos=False)
        results[cls] = {"ap_moderate": float(get_mAP_R40(ret["precision"][0, 0, 0, :])) / 100.0, "num_gt": num_gt}

    class_aps = [r["ap_moderate"] for r in results.values() if not np.isnan(r["ap_moderate"])]
    results["overall"] = {"mAP": float(np.mean(class_aps)) if class_aps else float("nan"),
                          "num_gt": sum(len(dets) for dets in ground_truth_by_frame.values())}
    return results
