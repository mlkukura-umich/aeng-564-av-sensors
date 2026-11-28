"""Buckets every KITTI val-split ground-truth object by distance band and raw
point count, and computes per-bucket recall for each evaluation condition
(baseline, voxel-size variants, sensor noise, other detectors), to answer
idea 3's question directly: how does accuracy degrade with range and
sparsity, and how does that degradation differ across the project's other
adjustments?

Ground-truth boxes, per-object distance, and per-object raw point count all
come from `kitti_infos_val.pkl` -- OpenPCDet's own info file already caches
these (`annos['gt_boxes_lidar']`, `annos['num_points_in_gt']`) when it builds
the dataset, so this script needs neither the raw point clouds nor the
calib/label files locally, just that one small pickle plus each condition's
`result.pkl`. Ground truth is the same across every condition (it reflects
the real scene); only the perturbed/altered input and the resulting
predictions differ per condition, which is exactly the independent variable
idea 3 asks to measure against.

Usage:
    python distance_analysis.py --kitti-infos ../data/kitti_infos_val.pkl \
        --result baseline=../data/baseline_result.pkl \
        --result noisy=../data/noisy_result.pkl \
        --result voxel032=../data/voxel032_result.pkl \
        --result voxel008=../data/voxel008_result.pkl \
        --output-csv ../results/tables/distance_point_count_recall.csv \
        --output-dir ../results/figures
"""
import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from kitti_utils import iou_3d

CLASS_NAMES = ["Car", "Pedestrian", "Cyclist"]
# KITTI's own per-class 3D IoU thresholds for a "correct" match.
IOU_THRESH = {"Car": 0.7, "Pedestrian": 0.5, "Cyclist": 0.5}


def load_ground_truth(kitti_infos_path):
    """Returns a dict frame_id -> list of {class, box, distance, num_points}
    for every real (non-DontCare) object evaluated against KITTI's protocol."""
    with open(kitti_infos_path, "rb") as f:
        infos = pickle.load(f)

    gt_by_frame = {}
    for info in infos:
        frame_id = info["point_cloud"]["lidar_idx"]
        annos = info["annos"]
        num_objects = int((annos["index"] != -1).sum())

        objects = []
        for i in range(num_objects):
            name = annos["name"][i]
            if name not in CLASS_NAMES:
                continue
            box = annos["gt_boxes_lidar"][i]
            objects.append(
                {
                    "class": name,
                    "box": box,
                    "distance": float(np.hypot(box[0], box[1])),
                    "num_points": int(annos["num_points_in_gt"][i]),
                }
            )
        gt_by_frame[frame_id] = objects
    return gt_by_frame


def load_predictions(result_pkl_path):
    """Returns a dict frame_id -> list of {class, box} predictions."""
    with open(result_pkl_path, "rb") as f:
        det_annos = pickle.load(f)

    preds_by_frame = {}
    for entry in det_annos:
        preds_by_frame[entry["frame_id"]] = [
            {"class": name, "box": box}
            for name, box in zip(entry["name"], entry["boxes_lidar"])
            if name in CLASS_NAMES
        ]
    return preds_by_frame


def match_ground_truth(gt_by_frame, preds_by_frame):
    """For every GT object, finds its best-IoU same-class prediction in the
    same frame and marks it matched if that IoU clears the class's KITTI
    threshold. Simple per-GT best-match (not a full greedy/Hungarian
    assignment) -- adequate for a recall-only bucketed analysis, since our
    question is "was each real object found," not precision."""
    records = []
    for frame_id, gt_objects in gt_by_frame.items():
        preds = preds_by_frame.get(frame_id, [])
        for gt in gt_objects:
            same_class_preds = [p["box"] for p in preds if p["class"] == gt["class"]]
            best_iou = max((iou_3d(gt["box"], pred_box) for pred_box in same_class_preds), default=0.0)
            matched = best_iou >= IOU_THRESH[gt["class"]]
            records.append(
                {
                    "class": gt["class"],
                    "distance": gt["distance"],
                    "num_points": gt["num_points"],
                    "matched": matched,
                }
            )
    return pd.DataFrame.from_records(records)


def edge_labels(edges, unit):
    """`200-1e+06pts`-style labels for a normal bin, `200+pts` for the last
    (open-ended) one."""
    labels = [f"{a:g}-{b:g}{unit}" for a, b in zip(edges[:-1], edges[1:])]
    labels[-1] = f"{edges[-2]:g}+{unit}"
    return labels


def bucket(df, distance_edges, point_edges):
    distance_labels = edge_labels(distance_edges, "m")
    point_labels = edge_labels(point_edges, "pts")
    df = df.copy()
    df["distance_band"] = pd.cut(df["distance"], bins=distance_edges, labels=distance_labels, right=False)
    df["point_bin"] = pd.cut(df["num_points"], bins=point_edges, labels=point_labels, right=False)
    return df


def summarize(df, condition):
    grouped = df.groupby(["class", "distance_band", "point_bin"], observed=True)["matched"]
    summary = grouped.agg(n_gt="count", n_matched="sum").reset_index()
    summary["recall"] = summary["n_matched"] / summary["n_gt"]
    summary.insert(0, "condition", condition)
    return summary


def plot_recall_by_distance(all_summaries, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    combined = pd.concat(all_summaries, ignore_index=True)
    by_distance = combined.groupby(["condition", "class", "distance_band"], observed=True).apply(
        lambda g: g["n_matched"].sum() / g["n_gt"].sum() if g["n_gt"].sum() else np.nan
    ).reset_index(name="recall")

    for cls in CLASS_NAMES:
        cls_data = by_distance[by_distance["class"] == cls]
        if cls_data.empty:
            continue
        distance_bands = sorted(cls_data["distance_band"].unique(), key=lambda b: str(b))
        conditions = sorted(cls_data["condition"].unique())

        fig, ax = plt.subplots(figsize=(7, 4))
        width = 0.8 / max(len(conditions), 1)
        x = np.arange(len(distance_bands))
        for i, cond in enumerate(conditions):
            values = [
                cls_data[(cls_data["condition"] == cond) & (cls_data["distance_band"] == band)]["recall"].mean()
                for band in distance_bands
            ]
            ax.bar(x + i * width, values, width=width, label=cond)

        ax.set_xticks(x + width * (len(conditions) - 1) / 2)
        ax.set_xticklabels([str(b) for b in distance_bands])
        ax.set_ylabel("Recall")
        ax.set_title(f"{cls}: recall by distance band")
        ax.set_ylim(0, 1.05)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f"recall_by_distance_{cls.lower()}.png", dpi=150)
        plt.close(fig)
        print(f"Wrote {output_dir / f'recall_by_distance_{cls.lower()}.png'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kitti-infos", required=True, help="Local path to kitti_infos_val.pkl")
    parser.add_argument(
        "--result", action="append", required=True, metavar="NAME=PATH",
        help="A condition's result.pkl, as name=path. Repeatable.",
    )
    parser.add_argument(
        "--distance-edges", type=float, nargs="+", default=[0, 20, 40, 1000],
        help="Distance band edges in meters (default: 0 20 40 1000 -> 0-20m, 20-40m, >40m)",
    )
    parser.add_argument(
        "--point-edges", type=float, nargs="+", default=[0, 10, 50, 200, 1_000_000],
        help="Point-count bin edges (default: 0 10 50 200 1000000)",
    )
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-dir", help="Directory for recall-by-distance bar charts (one per class)")
    args = parser.parse_args()

    gt_by_frame = load_ground_truth(args.kitti_infos)
    total_gt = sum(len(v) for v in gt_by_frame.values())
    print(f"Loaded {len(gt_by_frame)} frames, {total_gt} ground-truth objects")

    all_summaries = []
    for spec in args.result:
        name, path = spec.split("=", 1)
        preds_by_frame = load_predictions(path)
        matched_df = match_ground_truth(gt_by_frame, preds_by_frame)
        bucketed = bucket(matched_df, args.distance_edges, args.point_edges)
        summary = summarize(bucketed, name)
        all_summaries.append(summary)
        overall_recall = matched_df["matched"].mean()
        print(f"{name}: overall recall = {overall_recall:.3f} ({len(matched_df)} GT objects)")

    full_table = pd.concat(all_summaries, ignore_index=True)
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    full_table.to_csv(output_csv, index=False)
    print(f"Wrote {output_csv} ({len(full_table)} rows)")

    if args.output_dir:
        plot_recall_by_distance(all_summaries, Path(args.output_dir))


if __name__ == "__main__":
    main()
