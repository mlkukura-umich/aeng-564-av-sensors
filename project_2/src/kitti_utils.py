"""Shared, dependency-light helpers for reading raw KITTI files and converting
boxes between KITTI's camera-frame label convention and the LiDAR-frame box
convention used throughout OpenPCDet ([x, y, z, dx, dy, dz, heading], center +
full extents, heading about the z-axis). Deliberately reimplements the KITTI
calibration math in plain NumPy instead of importing `pcdet`, so this and the
scripts built on it can run locally (CPU-only Mac) without installing the full
OpenPCDet/CUDA environment.
"""
import numpy as np


def read_velodyne(path):
    return np.fromfile(str(path), dtype=np.float32).reshape(-1, 4)


def read_calib(path):
    """Parses a KITTI calib file into 4x4 homogeneous matrices.

    KITTI's convention chains a LiDAR point through two transforms to land in
    the (rectified) camera frame: X_rect = R0_rect @ Tr_velo_to_cam @ X_velo.
    """
    data = {}
    with open(path) as f:
        for line in f:
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            nums = np.array([float(x) for x in value.split()])
            if nums.size:
                data[key.strip()] = nums

    tr_velo_to_cam = np.eye(4)
    tr_velo_to_cam[:3, :4] = data["Tr_velo_to_cam"].reshape(3, 4)

    r0_rect = np.eye(4)
    r0_rect[:3, :3] = data["R0_rect"].reshape(3, 3)

    return {"Tr_velo_to_cam": tr_velo_to_cam, "R0_rect": r0_rect}


def rect_to_lidar(points_rect, calib):
    """Inverts KITTI's velo -> rect chain to bring camera-frame points back to
    the LiDAR frame: X_velo = inv(Tr_velo_to_cam) @ inv(R0_rect) @ X_rect."""
    n = points_rect.shape[0]
    points_h = np.hstack([points_rect, np.ones((n, 1))])
    c2v = np.linalg.inv(calib["Tr_velo_to_cam"])
    r0_inv = np.linalg.inv(calib["R0_rect"])
    points_velo_h = points_h @ r0_inv.T @ c2v.T
    return points_velo_h[:, :3]


def read_label(path):
    """Parses a KITTI label_2 file into a list of ground-truth objects, each
    already converted to the [x, y, z, dx, dy, dz, heading] LiDAR-frame box
    convention. Skips 'DontCare' entries, which have no real geometry."""
    objects = []
    with open(path) as f:
        for line in f:
            fields = line.split()
            if not fields or fields[0] == "DontCare":
                continue
            objects.append(
                {
                    "name": fields[0],
                    # KITTI label order is height, width, length (columns 8-10).
                    "h": float(fields[8]),
                    "w": float(fields[9]),
                    "l": float(fields[10]),
                    # Camera-frame location of the box's bottom-center (columns 11-13).
                    "loc_cam": np.array([float(fields[11]), float(fields[12]), float(fields[13])]),
                    "rotation_y": float(fields[14]),
                }
            )
    return objects


def labels_to_lidar_boxes(objects, calib):
    """Converts parsed label_2 objects to an (N, 7) array of
    [x, y, z, dx, dy, dz, heading] boxes in the LiDAR frame, plus a parallel
    list of class names -- same box convention `result.pkl`'s `boxes_lidar`
    already uses, so GT and predictions can be rendered identically."""
    if not objects:
        return np.zeros((0, 7)), []

    loc_cam = np.stack([obj["loc_cam"] for obj in objects])
    loc_lidar = rect_to_lidar(loc_cam, calib)
    # KITTI's camera-frame location is the box's bottom-center; shift up by
    # half the height to get the box center, matching OpenPCDet's own
    # boxes3d_kitti_camera_to_lidar conversion.
    heights = np.array([obj["h"] for obj in objects])
    loc_lidar[:, 2] += heights / 2

    dx = np.array([obj["l"] for obj in objects])
    dy = np.array([obj["w"] for obj in objects])
    dz = heights
    rotation_y = np.array([obj["rotation_y"] for obj in objects])
    heading = -(rotation_y + np.pi / 2)

    boxes = np.column_stack([loc_lidar, dx, dy, dz, heading])
    names = [obj["name"] for obj in objects]
    return boxes, names


def box_corners(center, size, heading):
    """Returns the 8 corners of one oriented 3D box (LiDAR-frame convention:
    dx along length/forward, dy along width/left, dz along height/up,
    heading about the z-axis)."""
    dx, dy, dz = size
    x_corners = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * dx / 2
    y_corners = np.array([1, -1, -1, 1, 1, -1, -1, 1]) * dy / 2
    z_corners = np.array([-1, -1, -1, -1, 1, 1, 1, 1]) * dz / 2
    corners = np.vstack([x_corners, y_corners, z_corners])

    c, s = np.cos(heading), np.sin(heading)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return (rotation @ corners).T + center


# The 12 edges of a box, indexing into box_corners()'s 8-corner layout
# (bottom face 0-3, top face 4-7, then the 4 verticals connecting them).
BOX_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]


def bev_corners(center_xy, dx, dy, heading):
    """Returns a box's 4 bird's-eye-view corners, counter-clockwise, for
    rotated-polygon intersection (see `polygon_clip`)."""
    local = np.array([[-dx / 2, -dy / 2], [dx / 2, -dy / 2], [dx / 2, dy / 2], [-dx / 2, dy / 2]])
    c, s = np.cos(heading), np.sin(heading)
    rotation = np.array([[c, -s], [s, c]])
    return local @ rotation.T + np.asarray(center_xy)


def polygon_area(polygon):
    """Shoelace formula. `polygon` is an (N, 2) array of ordered vertices."""
    if len(polygon) < 3:
        return 0.0
    x, y = np.asarray(polygon)[:, 0], np.asarray(polygon)[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def polygon_clip(subject, clip):
    """Sutherland-Hodgman clipping of convex polygon `subject` against convex
    polygon `clip`, both counter-clockwise, returning their intersection."""

    def inside(p, a, b):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0

    def intersect(p1, p2, a, b):
        a1 = p2[1] - p1[1]
        b1 = p1[0] - p2[0]
        c1 = a1 * p1[0] + b1 * p1[1]
        a2 = b[1] - a[1]
        b2 = a[0] - b[0]
        c2 = a2 * a[0] + b2 * a[1]
        det = a1 * b2 - a2 * b1
        if abs(det) < 1e-9:
            return p2
        return ((b2 * c1 - b1 * c2) / det, (a1 * c2 - a2 * c1) / det)

    output = list(map(tuple, subject))
    clip = list(map(tuple, clip))
    for i in range(len(clip)):
        a, b = clip[i], clip[(i + 1) % len(clip)]
        input_list, output = output, []
        if not input_list:
            break
        s = input_list[-1]
        for e in input_list:
            if inside(e, a, b):
                if not inside(s, a, b):
                    output.append(intersect(s, e, a, b))
                output.append(e)
            elif inside(s, a, b):
                output.append(intersect(s, e, a, b))
            s = e
    return output


def iou_3d(box_a, box_b):
    """3D IoU of two [x, y, z, dx, dy, dz, heading] boxes: a rotated-polygon
    intersection in the bird's-eye-view plane, extended by the overlap in
    height -- the same simplification OpenPCDet's own `rotate_iou_gpu_eval`
    CUDA kernel uses (boxes are gravity-aligned, only yaw varies)."""
    corners_a = bev_corners(box_a[:2], box_a[3], box_a[4], box_a[6])
    corners_b = bev_corners(box_b[:2], box_b[3], box_b[4], box_b[6])
    inter_area = polygon_area(polygon_clip(corners_a, corners_b))

    z_min_a, z_max_a = box_a[2] - box_a[5] / 2, box_a[2] + box_a[5] / 2
    z_min_b, z_max_b = box_b[2] - box_b[5] / 2, box_b[2] + box_b[5] / 2
    height_overlap = max(0.0, min(z_max_a, z_max_b) - max(z_min_a, z_min_b))

    inter_vol = inter_area * height_overlap
    vol_a = box_a[3] * box_a[4] * box_a[5]
    vol_b = box_b[3] * box_b[4] * box_b[5]
    union = vol_a + vol_b - inter_vol
    return inter_vol / union if union > 0 else 0.0
