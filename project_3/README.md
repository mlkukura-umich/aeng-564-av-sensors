# Camera-LiDAR Sensor Fusion on KITTI

Early versus late camera-LiDAR fusion, and how each reacts when the camera-to-LiDAR calibration drifts. Two fusion
methods are compared with camera-only and LiDAR-only baselines on one evaluation set of 1,000 random KITTI validation frames.

| System | Role | Source |
|---|---|---|
| YOLO26n (fine-tuned on KITTI) | camera-only baseline, 2D half of late fusion | [Ultralytics](https://github.com/ultralytics/ultralytics) |
| SECOND (pretrained, one per class) | LiDAR-only baseline, 3D half of late fusion | [pangsu0613/CLOCs](https://github.com/pangsu0613/CLOCs), from [second.pytorch](https://github.com/traveller59/second.pytorch) |
| CLOCs | late fusion (fusion layers trained here, per class) | [pangsu0613/CLOCs](https://github.com/pangsu0613/CLOCs) |
| PointPainting | early fusion (segmentation painted onto LiDAR points, PointPillars trained here) | [Song-Jingyu/PointPainting](https://github.com/Song-Jingyu/PointPainting), built on [OpenPCDet](https://github.com/open-mmlab/OpenPCDet) |

Scoring is KITTI's 2D-box average precision (40 recall points, moderate difficulty). 3D detections are projected into the image first.

## Layout

All code is in `src/`. Scripts can be run from anywhere; they find the project folders themselves.

| File | Purpose |
|---|---|
| `common.py` | evaluation-set paths, KITTI label and detection readers, CLOCs result pickles, 2D IoU, KITTI partial-zip fetching, and the 2D-box average precision (R40, moderate) |
| `calibration_error_study.py` | The random calibration error (`sample_perturbation`, `apply_perturbation`), written out for reference; the evaluated shift is made by the patches, and for single-component trials (rotation only or translation only) `np.random.RandomState(seed)` draws the same one |
| `third_party/` | `pcdet_vendored.py`: the parts of OpenPCDet (Apache 2.0) used here (calibration math, box corners, label parsing, KITTI AP code); `OpenCalib_camera_intrinsic/`: the OpenCalib intrinsic calibration tool (Apache 2.0) with a small patch |
| `yolo.py` | `detect [--timing]`, `verify`, `finetune` for the fine-tuned YOLO26n camera detector |
| `pointpainting.py` | `eval-infos` and `time-pointpillars`, the PointPainting steps that run on the GPU machine |
| `fetch_kitti.py` | downloads KITTI frames from the public zips (used by all three GPU-machine scripts) |
| `score.py` | `eval-set [--check]` builds the 1,000 evaluation frames; `clocs`, `pointpainting [dir]` and `failure-modes` score the saved predictions |
| `manual_calibration.py` | runs the OpenCalib intrinsic tool on the checkerboard photos in `data/checkerboard/` and saves the camera matrix and distortion |
| `instances/` | `clocs_t4.sh`, `pointpainting_t4.sh` and `yolo_t4.sh`, one script per rented GPU machine. They install, copy in the files from `src/`, and call the upstream tools |
| `instances/*.diff` | Changes to the upstream CLOCs and PointPainting code (`clocs_second_patches.diff`, `pp_patches.diff`), including the calibration-error perturbation |
| `scoring_inputs.tgz` | the saved predictions that `score.py` reads (see Reproduce) |

Results tables and figures are not part of this repository; the code here produces the detections and scores behind them.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce

All of this runs locally and needs no GPU. The scoring commands read the saved predictions from the evaluation runs, which are packed in `src/scoring_inputs.tgz` (CLOCs result pickles, PointPainting and YOLO detection files). Unpack it once from the project folder:

```bash
tar -xzf src/scoring_inputs.tgz       # creates results/ and data/ with the saved predictions
```

Then:

```bash
python src/score.py eval-set                      # writes the 1,000-frame list (seed 0) and downloads its labels
python src/score.py eval-set --check              # confirms the list is reproduced exactly
python src/score.py clocs              # camera-only, SECOND-only, CLOCs, plus the calibration-error sweep
python src/score.py pointpainting
python src/score.py failure-modes      # lost and new detections under calibration error
```

Camera detector (local):

```bash
python src/yolo.py finetune          # fine-tune YOLO26n on 1,500 training frames (about 1.6 h on an M2)
python src/yolo.py detect --help     # writes the detections that CLOCs reads (--timing adds a per-frame speed summary)
python src/yolo.py verify            # regenerates 20 stored frames and reports the box difference
```

Own-camera calibration. Put about 20 photos of a printed 9x6-corner checkerboard (25 mm squares), taken at varied angles and distances, in `data/checkerboard/` as `checkerboard_000.png`, `checkerboard_001.png`, and so on:

```bash
python src/manual_calibration.py                # builds and runs the OpenCalib intrinsic tool, prints fx, fy, cx, cy and distortion
```

## GPU machines

SECOND, CLOCs and PointPainting need old CUDA stacks, so each ran on a rented Tesla T4 using a community Docker image.
One script per machine runs everything on it, in numbered stages that skip finished work:

| Script | Image | Stages |
|---|---|---|
| `src/instances/clocs_t4.sh` | `smallmunich/ubt1804_second:v0` | setup, fetch data, prep, train fusion layers, evaluate |
| `src/instances/pointpainting_t4.sh` | `adv010/spconv1.0_nvcr19.02_pcdet_image` | patch, fetch data, paint, train, evaluate, time |
| `src/instances/yolo_t4.sh` | `pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime` | fetch the evaluation images, time the fine-tuned YOLO (runtime comparison only) |

YOLO fine-tuning was run on a Mac rather than a rented GPU to save compute cost, and the detections that CLOCs reads were also made there (`python src/yolo.py finetune`, then `python src/yolo.py detect`), because the CLOCs image's old Python and PyTorch cannot run YOLO26. The YOLO machine is used only for timing: `yolo_t4.sh` re-runs detection on the 1,000 evaluation frames on a Tesla T4 (batch size 1) so YOLO's runtime is comparable with CLOCs and PointPainting.

The changes to the upstream CLOCs and PointPainting code (including the calibration-error perturbation) are the two patch files `src/instances/clocs_second_patches.diff` and `src/instances/pp_patches.diff`. One change affects PointPillars training: `pp_patches.diff` sets `USE_ROAD_PLANE: False` in the OpenPCDet configs (upstream has `True`), so ground-truth objects are pasted into training scenes without road-plane placement. The scripts list what must be copied onto the machine first (those patches, checkpoints, detections). The machines have been
shut down, so these scripts have not been re-run since they were merged.

## Calibration error

A small random rotation or translation is added to `Tr_velo_to_cam`. The same shift is applied where CLOCs pairs boxes and where
PointPainting paints points. The patched CLOCs and PointPainting code that does this reads the environment variables
`CLOCS_PERT_*` and `PERT_*`; the patches are `src/instances/clocs_second_patches.diff` and `src/instances/pp_patches.diff`.

## Data

The only sizeable file committed is `src/scoring_inputs.tgz` (the saved predictions; unpack it only from this repository, because the scoring commands unpickle files from it). Images, LiDAR scans and calibration files are read from KITTI's public zips by partial remote reads.
The 1,000 evaluation frames are a seeded random sample (seed 0) of KITTI's 3,769-frame validation list, used by every system and every calibration-error trial. `python src/score.py eval-set` rebuilds the list and downloads its labels, and `--check` confirms the list is reproduced exactly (the sample depends on the pinned numpy version in `requirements.txt`).
Training frames never overlap the evaluation frames: the first 1,500 frames of KITTI's training list (YOLO, PointPainting) and
frames 1,501 to 3,000 (CLOCs fusion layers).

## Credits

- [KITTI](https://www.cvlibs.net/datasets/kitti/) (Geiger, Lenz, Urtasun). The 3,712 / 3,769 train / validation lists come from [second.pytorch](https://github.com/traveller59/second.pytorch).
- [OpenPCDet](https://github.com/open-mmlab/OpenPCDet) (Apache 2.0): `src/third_party/pcdet_vendored.py` keeps only the parts used here (calibration, box corners, label parsing, 2D AP).
- [CLOCs](https://github.com/pangsu0613/CLOCs) ([Pang et al.](https://arxiv.org/abs/2009.00784)) and its pretrained SECOND checkpoints; [second.pytorch](https://github.com/traveller59/second.pytorch) and [spconv](https://github.com/traveller59/spconv) (traveller59); SECOND (Yan et al.).
- [OpenCalib](https://github.com/PJLab-ADG/SensorsCalibration) (PJLab, Apache 2.0): `src/third_party/OpenCalib_camera_intrinsic/` is its camera intrinsic tool with a small patch (`local_changes.diff`).
- PointPainting ([Vora et al.](https://arxiv.org/abs/1911.10150)) through the [Song-Jingyu fork](https://github.com/Song-Jingyu/PointPainting); DeepLabV3+ ([Chen et al.](https://arxiv.org/abs/1802.02611)) weights from [MMSegmentation](https://github.com/open-mmlab/mmsegmentation).
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) and the [COCO dataset](https://cocodataset.org) (starting weights).
- Docker images by community authors: [`smallmunich/ubt1804_second:v0`](https://hub.docker.com/r/smallmunich/ubt1804_second) and [`adv010/spconv1.0_nvcr19.02_pcdet_image`](https://hub.docker.com/r/adv010/spconv1.0_nvcr19.02_pcdet_image).
