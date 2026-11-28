"""Renders GT (green) vs. predicted (red) 3D boxes over the raw point cloud
for selected KITTI frames, in 3D view and/or bird's-eye view, and optionally
assembles the per-frame screenshots into a demo video. CPU-only (Open3D needs
no GPU for rendering) -- intended to run locally, against a small subset of
frames exported from Drive, not inside Colab (see PLAN_lidar_detection.md for
why: Colab has no display, so true 3D rendering there needs fragile headless
workarounds that a real display avoids entirely).

Expects a local directory laid out like:
  <kitti-root>/calib/<frame_id>.txt
  <kitti-root>/velodyne/<frame_id>.bin
  <kitti-root>/label_2/<frame_id>.txt      (optional -- omit to skip GT boxes)
and a `result.pkl` as produced by one of the notebook's eval runs (the
baseline PointPillars run, a voxel-size variant, the noisy variant, or one of
the other detectors), each entry keyed by `frame_id` with a `boxes_lidar`
array already in the LiDAR frame.

Usage:
    python visualize_frames.py --kitti-root ../data/kitti_subset \
        --result-pkl ../data/baseline_result.pkl --frame-ids 000008 000025 \
        --output-dir ../results/figures/baseline --view both

    python visualize_frames.py --kitti-root ../data/kitti_subset \
        --result-pkl ../data/baseline_result.pkl --frame-ids 000008 000025 000031 \
        --output-dir ../results/figures/baseline --view 3d --video
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import open3d as o3d

from kitti_utils import BOX_EDGES, box_corners, labels_to_lidar_boxes, read_calib, read_label, read_velodyne

GT_COLOR = [0.0, 0.8, 0.0]
PRED_COLOR = [0.9, 0.1, 0.1]

# Roughly centered on a car-sized object a typical 40-60m-range KITTI frame
# puts in view; tuned for readability, not physical meaning.
VIEW_PARAMS = {
    "3d": {"front": [-0.6, -0.4, 0.6], "up": [0, 0, 1], "zoom": 0.12},
    "bev": {"front": [0, 0, 1], "up": [0, 1, 0], "zoom": 0.08},
}


def load_result_pkl(path):
    with open(path, "rb") as f:
        det_annos = pickle.load(f)
    return {entry["frame_id"]: entry for entry in det_annos}


def boxes_lineset(boxes, color):
    """Builds one Open3D LineSet holding every box's 12 edges, so a whole set
    of GT or predicted boxes can be added as a single geometry per color."""
    all_points, all_lines = [], []
    for box in boxes:
        center, size, heading = box[:3], box[3:6], box[6]
        corners = box_corners(center, size, heading)
        offset = len(all_points)
        all_points.extend(corners.tolist())
        all_lines.extend([(a + offset, b + offset) for a, b in BOX_EDGES])

    lineset = o3d.geometry.LineSet()
    if all_points:
        lineset.points = o3d.utility.Vector3dVector(np.array(all_points))
        lineset.lines = o3d.utility.Vector2iVector(np.array(all_lines))
        lineset.colors = o3d.utility.Vector3dVector(np.tile(color, (len(all_lines), 1)))
    return lineset


def render_frame(points, gt_boxes, pred_boxes, view, out_path, width=1280, height=720, zoom=None, lookat=None):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points[:, :3])
    pcd.paint_uniform_color([0.55, 0.55, 0.55])

    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False, width=width, height=height)
    vis.get_render_option().background_color = np.array([0.05, 0.05, 0.05])
    vis.get_render_option().point_size = 1.5

    vis.add_geometry(pcd)
    if len(gt_boxes):
        vis.add_geometry(boxes_lineset(gt_boxes, GT_COLOR))
    if len(pred_boxes):
        vis.add_geometry(boxes_lineset(pred_boxes, PRED_COLOR))

    ctr = vis.get_view_control()
    params = VIEW_PARAMS[view]
    ctr.set_front(params["front"])
    ctr.set_up(params["up"])
    ctr.set_lookat(lookat if lookat is not None else points[:, :3].mean(axis=0))
    ctr.set_zoom(zoom if zoom is not None else params["zoom"])

    vis.poll_events()
    vis.update_renderer()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vis.capture_screen_image(str(out_path), do_render=True)
    vis.destroy_window()


def make_video(frame_paths, out_path, fps):
    import cv2

    first = cv2.imread(str(frame_paths[0]))
    height, width = first.shape[:2]
    # avc1 (H.264) plays natively everywhere; mp4v often renders as a solid
    # green/garbled frame in QuickTime, Preview, and browsers on macOS.
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"avc1"), fps, (width, height))
    for path in frame_paths:
        writer.write(cv2.imread(str(path)))
    writer.release()
    print(f"Wrote video ({len(frame_paths)} frames @ {fps}fps) -> {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kitti-root", required=True, help="Dir with calib/, velodyne/, (optional) label_2/")
    parser.add_argument("--result-pkl", required=True, help="result.pkl from one of the notebook's eval runs")
    parser.add_argument("--frame-ids", nargs="+", required=True, help="e.g. 000008 000025 000031")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--view", choices=["3d", "bev", "both"], default="both")
    parser.add_argument("--score-thresh", type=float, default=0.3, help="Drop predictions below this score")
    parser.add_argument(
        "--zoom", type=float, default=None,
        help="Override the default per-view zoom (Open3D convention: smaller = more zoomed IN). "
             "The default (~0.08) is tuned for a single close-range object; scenes with objects "
             "spread across a wide range (e.g. 5m to 55m) need a larger value (~0.25) to avoid "
             "clipping the far ones out of frame.",
    )
    parser.add_argument(
        "--lookat", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
        help="Override the camera's look-at point (default: the point cloud's own mean, "
             "i.e. roughly centered on the ego vehicle). Useful to pan toward a cluster of "
             "objects on one side of the scene instead of zooming out to fit everything.",
    )
    parser.add_argument("--video", action="store_true", help="Also assemble the frames into an .mp4")
    parser.add_argument("--fps", type=float, default=2.0)
    args = parser.parse_args()

    kitti_root = Path(args.kitti_root)
    out_dir = Path(args.output_dir)
    results_by_frame = load_result_pkl(args.result_pkl)
    views = ["3d", "bev"] if args.view == "both" else [args.view]

    frame_paths = {view: [] for view in views}
    for frame_id in args.frame_ids:
        points = read_velodyne(kitti_root / "velodyne" / f"{frame_id}.bin")

        label_path = kitti_root / "label_2" / f"{frame_id}.txt"
        if label_path.is_file():
            calib = read_calib(kitti_root / "calib" / f"{frame_id}.txt")
            gt_boxes, _ = labels_to_lidar_boxes(read_label(label_path), calib)
        else:
            gt_boxes = np.zeros((0, 7))

        entry = results_by_frame.get(frame_id)
        if entry is None:
            print(f"warning: {frame_id} not found in {args.result_pkl} -- skipping predictions")
            pred_boxes = np.zeros((0, 7))
        else:
            pred_boxes = entry["boxes_lidar"]
            keep = entry["score"] >= args.score_thresh
            pred_boxes = pred_boxes[keep]

        print(f"{frame_id}: {len(points)} points, {len(gt_boxes)} GT boxes, {len(pred_boxes)} predictions kept")

        for view in views:
            out_path = out_dir / view / f"{frame_id}.png"
            render_frame(points, gt_boxes, pred_boxes, view, out_path, zoom=args.zoom, lookat=args.lookat)
            frame_paths[view].append(out_path)

    if args.video:
        for view in views:
            make_video(frame_paths[view], out_dir / f"{view}_demo.mp4", args.fps)


if __name__ == "__main__":
    main()
