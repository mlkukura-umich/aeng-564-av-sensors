#!/bin/bash
# Times the fine-tuned YOLO26n camera detector on a rented Tesla T4 (docker image pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime).
# The fine-tuning and the detections that CLOCs reads were made on a Mac (yolo.py finetune and detect), not here.
#
# Put these in /root first:
#   yolo.py, fetch_kitti.py   from src/
#   last.pt              the fine-tuned weights (results/yolo_finetune/yolo26n/weights/last.pt)
#   eval_ids.txt         data/eval1000_frame_ids.txt
set -euo pipefail
cd /root

# 1. packages, then the 1,000 evaluation images
# (this timing run only measures speed on the T4; the detections themselves were made with the version in requirements.txt)
pip install -q ultralytics==8.4.164 remotezip
mkdir -p eval1000/ImageSets && cp eval_ids.txt eval1000/ImageSets/trainval.txt
python fetch_kitti.py /root/eval1000 image_2 8

# 2. two runs, batch 1, the first 10 frames excluded as warm-up; results in out/run1_timing.json and out/run2_timing.json
for run in 1 2; do
  python yolo.py detect --weights last.pt --images eval1000/training/image_2 --ids eval_ids.txt --out out/run$run --device 0 --timing
done
