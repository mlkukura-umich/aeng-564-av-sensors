# AENG 564 - AV Sensors

Projects from AENG 564 - Autonomous Vehicle Perception. Each project lives in its own
top-level folder (e.g. `project_1/`), with its own README.

`project_1/` fine-tunes a YOLO11 model to distinguish vinyl records from
books on a live camera feed.

`project_2/` runs OpenPCDet's PointPillars LiDAR detector on KITTI (in Colab), compares it with other LiDAR detectors,
and studies how its accuracy changes with pillar size, points per pillar and simulated fog, and how recall falls off with
distance and point count. Local scripts draw predicted and ground-truth 3D boxes on the point clouds.

`project_3/` fuses a camera detector and a LiDAR detector on KITTI: late fusion (CLOCs) versus early fusion
(PointPainting), compared against camera-only and LiDAR-only baselines on 1,000 evaluation frames, including how
each method reacts to camera-to-LiDAR calibration error. See `project_3/README.md`.
