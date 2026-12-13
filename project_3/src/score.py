"""Builds the 1,000-frame evaluation set and scores it (moderate R40 2D AP; 3D detections are projected into the image first).

  python score.py eval-set [--check]        the 1,000 evaluation frames (seeded sample of KITTI's validation list) and their labels; --check only compares the list with the saved one
  python score.py clocs                     YOLO only, SECOND only, CLOCs clean and calibration sweep (fine-tuned YOLO26n)
  python score.py pointpainting [dir]       PointPainting in results/eval1000/<dir> (default: pointpainting)
  python score.py failure-modes             detections lost / false positives added / class changes under calibration error

Ground truth is the full KITTI label set. The calibration sweep is rotation 1 and 2 degrees, translation 0.10 and 0.20 m, with random draws 0 and 1."""
import hashlib
import json
import re
import sys

import numpy as np
import torch
from remotezip import RemoteZip
from torchvision.ops import box_iou

from common import (CLASSES, E, EVAL, EVAL_IDS_FILE, F, KITTI_S3, ROOT, SHORT, THR, eval_ids, evaluate_subset, kitti_split, load_eval_ground_truth,
                    load_pkls, load_txt, pkl_detections, read_list, result_pkl)

LEVELS = [("rot1.0", "rotation 1 deg"), ("rot2.0", "rotation 2 deg"), ("trans0.10", "translation 10 cm"), ("trans0.20", "translation 20 cm")]
N, SEED = 1000, 0


def ap_from_dets(preds_by_frame, cls):
    m = evaluate_subset({f: preds_by_frame.get(f, []) for f in ids}, gt_all, classes=[cls])
    return float(m[cls]["ap_moderate"]), int(m[cls]["num_gt"])


def yolo_aps(directory):
    """AP per class of a folder of YOLO detection files."""
    yolo = load_txt(directory, ids)
    out = {}
    for cls in CLASSES:
        ap, n = ap_from_dets({f: [d for d in dets if d["class"] == cls] for f, dets in yolo.items()}, cls)
        out[cls] = {"ap_moderate": ap, "num_gt_moderate_scored": n}
    return out


def score_trials(base, first_tags):
    """Per class: AP of the first_tags runs and of the calibration sweep (both draws and mean), plus any perturbed run identical to the clean one."""
    classes, hashes = {}, {}
    for cls in CLASSES:
        short, res = SHORT[cls], {}
        for tag in first_tags:
            p = result_pkl(base, short, tag)
            if p:
                res[tag] = ap_from_dets(pkl_detections(p, cls), cls)[0]
                hashes[(short, tag)] = hashlib.md5(open(p, "rb").read()).hexdigest()
        for lvl, _ in LEVELS:
            draws = []
            for seed in (0, 1):
                p = result_pkl(base, short, f"{lvl}_s{seed}")
                if p:
                    draws.append(ap_from_dets(pkl_detections(p, cls), cls)[0])
                    hashes[(short, f"{lvl}_s{seed}")] = hashlib.md5(open(p, "rb").read()).hexdigest()
            if draws:
                res[lvl] = {"draws": draws, "mean": float(np.mean(draws))}
        classes[cls] = res
        clean_h = hashes.get((short, "clocs_clean"))
        res["perturbed_identical_to_clean"] = [t for (s, t), h in hashes.items() if s == short and t not in first_tags and h == clean_h]
    return classes


def sweep_text(r):
    return "".join(("  " + "/".join(f"{x:.3f}" for x in r[lvl]["draws"]) + f" (m {r[lvl]['mean']:.3f})") if r.get(lvl) else "  n/a" for lvl, _ in LEVELS)


def run_clocs():
    base = F / "clocs"
    fed = ROOT / "data" / "fusion_train2" / "eval_regen"
    stored = E / "yolo_finetuned" / "yolo26n_last"
    second_trials = score_trials(E / "clocs", ("second_only",))
    second = {c: second_trials[c]["second_only"] for c in CLASSES}
    summary = {"n_frames": len(ids), "yolo": {"ftyolo_fed_to_clocs": yolo_aps(fed), "ftyolo_stored_headline": yolo_aps(stored)}, "second_only": second,
               "classes": score_trials(base, ("clocs_clean", "clocs_clean_ck9000"))}
    json.dump(summary, open(base / "summary.json", "w"), indent=2)
    print(f"{len(ids)} frames; moderate R40 2D AP. cols: YOLO(fed) YOLO(stored) SECOND-only CLOCs clean | sweep draws (mean)")
    for cls in CLASSES:
        r = summary["classes"][cls]
        print(f"{cls:<11}{summary['yolo']['ftyolo_fed_to_clocs'][cls]['ap_moderate']:7.3f}{summary['yolo']['ftyolo_stored_headline'][cls]['ap_moderate']:7.3f}"
              f"{second[cls]:7.3f}{r.get('clocs_clean', float('nan')):7.3f}" + sweep_text(r))
        if r["perturbed_identical_to_clean"]:
            print("  WARNING identical to clean:", r["perturbed_identical_to_clean"])


def run_pointpainting(name):
    base = E / name
    cl = sorted(CLASSES)
    n_obj = {c: sum(1 for f in ids for d in gt_all[f] if d["class"] == c) for c in cl}
    print("GT objects (all difficulties) in the 1,000 frames:", n_obj)

    res = {}
    for d in sorted(base.glob("*_s[0-9]")):
        if (d / "data").exists():
            kind, level, seed = re.match(r"(rot|trans)([0-9.]+)_s(\d)", d.name).groups()
            m = evaluate_subset(load_txt(d / "data", ids), gt_all, classes=cl)
            res.setdefault((kind, float(level)), {})[int(seed)] = {"mAP": m["overall"]["mAP"], **{c: m[c]["ap_moderate"] for c in cl}}
    summary = {"val_gt_counts": n_obj, "trials": {}}
    print(f"\n{'trial':<14}{'draw':<6}{'mAP':>7}{'Car':>7}{'Ped':>7}{'Cyc':>7}")
    for (kind, level), by_seed in sorted(res.items()):
        label = "clean" if (kind, level) == ("rot", 0.0) else f"{kind} {level}"
        for s, r in sorted(by_seed.items()):
            print(f"{label:<14}{s:<6}{r['mAP']:7.3f}{r['Car']:7.3f}{r['Pedestrian']:7.3f}{r['Cyclist']:7.3f}")
        if len(by_seed) > 1:
            mean = {k: float(np.mean([r[k] for r in by_seed.values()])) for k in ("mAP", *cl)}
            print(f"{label:<14}{'mean':<6}{mean['mAP']:7.3f}{mean['Car']:7.3f}{mean['Pedestrian']:7.3f}{mean['Cyclist']:7.3f}")
        else:
            mean = next(iter(by_seed.values()))
        summary["trials"][label] = {"draws": by_seed, "mean": mean}
    json.dump(summary, open(base / "summary.json", "w"), indent=2)


def is_eligible(g):
    """KITTI moderate: a scored class, box at least 25 px high, occlusion <= 1, truncation <= 0.3."""
    return g["class"] in THR and g["bbox"][3] - g["bbox"][1] >= 25 and g["occluded"] <= 1 and g["truncated"] <= 0.3


def iou_matrix(a, b):
    return box_iou(torch.tensor(a, dtype=torch.float64).reshape(-1, 4), torch.tensor(b, dtype=torch.float64).reshape(-1, 4)).numpy()


def label_found(label, dets):
    """True if a detection of the label's class overlaps it by the KITTI threshold."""
    boxes = [d["bbox"] for d in dets if d["class"] == label["class"]]
    return bool(boxes) and iou_matrix([label["bbox"]], boxes).max() >= THR[label["class"]]


def count_failures(clean, trial):
    lost = false_positives = class_changed = 0
    for f in ids:
        clean_dets = [d for d in clean[f] if d["score"] >= 0.4]
        trial_dets = [d for d in trial[f] if d["score"] >= 0.4]
        for g in gt_all[f]:
            if is_eligible(g) and label_found(g, clean_dets) and not label_found(g, trial_dets):
                lost += 1
                other = [d["bbox"] for d in trial_dets if d["class"] != g["class"] and d["class"] in THR]
                class_changed += bool(other) and iou_matrix([g["bbox"]], other).max() >= 0.5
        trial_boxes = [d["bbox"] for d in trial_dets if d["class"] in THR]
        if trial_boxes:
            gt_boxes = [g["bbox"] for g in gt_all[f]]
            near_gt = iou_matrix(trial_boxes, gt_boxes).max(1) if gt_boxes else np.zeros(len(trial_boxes))
            near_clean = iou_matrix(trial_boxes, [d["bbox"] for d in clean_dets]).max(1) if clean_dets else np.zeros(len(trial_boxes))
            false_positives += int(((near_gt < 0.3) & (near_clean < 0.3)).sum())
    return lost, false_positives, class_changed


def failure_modes():
    """Per system and trial, against the same system's clean run (detections with score >= 0.4, moderate-eligible labels):
    lost = a label the clean run found and the trial did not; false positive = a trial detection overlapping no label (IoU >= 0.3) and no
    clean detection; class changed = a lost label with a detection of another class on it (IoU >= 0.5)."""
    out = {}
    for system in ("CLOCs", "PointPainting"):
        if system == "CLOCs":
            clean = load_pkls(F / "clocs", "clocs_clean", ids)
        else:
            clean = load_txt(E / "pointpainting" / "rot0_s0" / "data", ids)
        for level in ("rot1.0", "rot2.0", "trans0.10", "trans0.20"):
            for seed in (0, 1):
                if system == "CLOCs":
                    trial = load_pkls(F / "clocs", f"{level}_s{seed}", ids)
                else:
                    trial = load_txt(E / "pointpainting" / f"{level.replace('.0', '')}_s{seed}" / "data", ids)
                lost, fp, changed = count_failures(clean, trial)
                out[f"{system} {level} s{seed}"] = {"lost": int(lost), "false_positives": int(fp), "class_changed": int(changed)}
                print(f"{system:14s} {level:10s} seed {seed}: lost {lost:4d}  false positives {fp:4d}  class changed {changed:2d}", flush=True)
    (E / "calibration_failure_modes.json").write_text(json.dumps(out, indent=1))


def eval_set(check):
    new_ids = sorted(np.random.default_rng(SEED).choice(kitti_split("val.txt"), N, replace=False).tolist())
    if check:
        print("identical to saved list:", EVAL_IDS_FILE.exists() and read_list(EVAL_IDS_FILE) == new_ids, f"({N} ids)")
        return
    EVAL_IDS_FILE.parent.mkdir(parents=True, exist_ok=True)
    EVAL_IDS_FILE.write_text("\n".join(new_ids) + "\n")
    (EVAL / "label_2").mkdir(parents=True, exist_ok=True)
    with RemoteZip(f"{KITTI_S3}/data_object_label_2.zip") as z:
        for f in new_ids:
            (EVAL / "label_2" / f"{f}.txt").write_bytes(z.read(f"training/label_2/{f}.txt"))
    print(f"wrote {EVAL_IDS_FILE} and {N} label files")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "eval-set":
        eval_set("--check" in sys.argv)
        sys.exit()
    if cmd not in ("clocs", "failure-modes", "pointpainting"):
        sys.exit(__doc__)
    ids = eval_ids()
    gt_all = load_eval_ground_truth(ids)
    if cmd == "clocs":
        run_clocs()
    elif cmd == "failure-modes":
        failure_modes()
    elif cmd == "pointpainting":
        run_pointpainting(sys.argv[2] if len(sys.argv) > 2 else "pointpainting")
