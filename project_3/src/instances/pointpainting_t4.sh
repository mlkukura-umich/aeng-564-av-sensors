#!/bin/bash
# PointPainting on a rented Tesla T4 (docker image adv010/spconv1.0_nvcr19.02_pcdet_image).
# Paints LiDAR with both cameras' segmentation, trains PointPillars for 40 epochs, then evaluates on the 1,000 evaluation frames
# (clean plus the calibration sweep) and times the model.
#
# Put these on the instance first:
#   /root/PointPainting      the Song-Jingyu/PointPainting fork, with its `painting` conda env (python 3.7, torch 1.8, mmcv-full 1.3.9)
#                            and the DeepLabV3+ weights downloaded
#   /root/pp_patches.diff    src/instances/pp_patches.diff
#   /root/PointPainting/detector/data/kitti/ImageSets/{train,val,trainval}.txt   train = the first 1,500 KITTI training frames; val/trainval add 104 earlier
#                            validation frames (1,604 in all), painted too but not used for training
#   /root/eval1000_ids.txt   the 1,000 evaluation frame ids
#   /root/fetch_kitti.py, /root/pointpainting.py   from src/
# Safe to re-run: finished stages and trials are skipped.
set -euo pipefail

D=/root/PointPainting/detector
DK=$D/data/kitti
E=/root/eval1000                  # evaluation frames
K=$E/training
IDS=/root/eval1000_ids.txt
SC=/root/eval1000_score_cache     # cached segmentation scores
OUT=/root/eval1000_sweep
LOG=/root/logs
EXTRA=painted
CK=$D/output/kitti_models/pointpillar_painted/$EXTRA/ckpt/checkpoint_epoch_40.pth
FR=$D/output/kitti_models/pointpillar_painted/$EXTRA/eval/epoch_40/val/default/final_result
export PYTHONPATH=$D
mkdir -p $LOG $OUT $SC /root/marks

die() { echo "$*" >&2; exit 1; }
once() { if [ ! -f /root/marks/$1 ]; then echo "== $1"; "${@:2}"; touch /root/marks/$1; fi; }
inenv() ( set +u; source activate painting; set -u; "$@" )   # run in the segmentation conda env
paint() { (cd /root/PointPainting/painting && inenv env "$@" python3 painting.py); }

# ---- 1. apply changes to the fork (both-camera painting, score cache, timing, calibration perturbation, fixes for old libraries)
patch_fork() { git -C /root/PointPainting apply --check -R /root/pp_patches.diff 2>/dev/null || git -C /root/PointPainting apply /root/pp_patches.diff; }

# ---- 2. KITTI frames (all five files per frame, both cameras), fetched from the public zips with partial reads
check() {  # root, expected frame count
  for m in image_2 image_3 velodyne calib label_2; do
    [ "$(ls $1/training/$m | wc -l)" -ge $2 ] || die "fetch incomplete: $1 $m"
    [ $m = label_2 ] || [ -z "$(find $1/training/$m -type f -size 0 | head -1)" ] || die "empty files: $1 $m"
  done
}
fetch() {
  cd /root
  inenv pip install -q remotezip
  [ -z "$(comm -12 <(sort $DK/ImageSets/train.txt) <(sort $IDS))" ] || die "training frames overlap the evaluation frames"
  mkdir -p $E/ImageSets; cp $IDS $E/ImageSets/trainval.txt; cp $IDS $E/ImageSets/val.txt
  [ -e $D/data/kitti_eval1000 ] || ln -s $E $D/data/kitti_eval1000
  for R in $DK $E; do for m in image_2 image_3 velodyne calib label_2; do inenv python -u /root/fetch_kitti.py $R $m 8 > $LOG/fetch_$(basename $R)_$m.log 2>&1 & done; done
  wait
  check $DK $(wc -l < $DK/ImageSets/trainval.txt); check $E 1000
}

# ---- 3. paint the training/validation frames with both cameras
paint_train() {
  rm -rf $DK/training/painted_lidar
  paint > $LOG/paint_train.log 2>&1 || true
  [ "$(ls $DK/training/painted_lidar | wc -l)" = "$(wc -l < $DK/ImageSets/trainval.txt)" ] || die "painting the training frames failed"
}

# ---- 4. info files and the painted ground-truth database
infos() {
  cd $D
  python -m pcdet.datasets.kitti.kitti_dataset create_kitti_infos tools/cfgs/dataset_configs/kitti_dataset.yaml > $LOG/infos_kitti.log 2>&1
  python -m pcdet.datasets.kitti.painted_kitti_dataset create_kitti_infos tools/cfgs/dataset_configs/painted_kitti_dataset.yaml > $LOG/infos_painted.log 2>&1
}

# ---- 5. train PointPillars on the painted points (the run can crash after saving its last checkpoint, so only the checkpoint is checked)
train() {
  cd $D/tools
  python train.py --cfg_file cfgs/kitti_models/pointpillar_painted.yaml --batch_size 4 --workers 8 --epochs 40 --extra_tag $EXTRA > $LOG/train.log 2>&1 || true
  [ -f $CK ] || die "training failed"
}

# ---- 6. info file for the evaluation frames
eval_infos() {
  cd $D
  python /root/pointpainting.py eval-infos > $LOG/infos_eval1000.log 2>&1
}

# ---- 7. evaluation: paint the 1,000 frames with a perturbed calibration, run the detector, keep its predictions
# args: run name, rotation (deg), translation (m), seed, write the score cache (0/1; only the first, clean run does)
run_trial() {
  local n=$1 W=
  [ -f $OUT/$n/DONE ] && return 0
  [ "$5" = 1 ] && W=SCORE_CACHE_WRITE=1
  rm -rf $K/painted_lidar_$n; mkdir -p $K/painted_lidar_$n
  paint KITTI_TRAINING_PATH=$K/ SCORE_CACHE_DIR=$SC $W PAINT_LIST=$IDS PERT_ROT_DEG=$2 PERT_TRANS_M=$3 PERT_SEED=$4 \
    SAVE_DIR=$K/painted_lidar_$n/ TIMING_JSON=$OUT/$n.timing.json > $OUT/$n.paint.log 2>&1 || true
  [ "$(ls $K/painted_lidar_$n | wc -l)" = 1000 ] || die "$n: painting did not produce 1000 files"
  rm -rf $K/painted_lidar; mv $K/painted_lidar_$n $K/painted_lidar; rm -rf $FR
  # the detector's built-in scoring step can crash after the predictions are saved
  (cd $D/tools && python test.py --cfg_file cfgs/kitti_models/pointpillar_painted.yaml --batch_size 4 --workers 4 \
     --extra_tag $EXTRA --ckpt $CK --save_to_file --set DATA_CONFIG.DATA_PATH ../data/kitti_eval1000 > $OUT/$n.test.log 2>&1) || true
  rm -rf $K/painted_lidar
  [ "$(ls $FR/data 2>/dev/null | wc -l)" = 1000 ] || die "$n: no fresh 1000 predictions"
  mkdir -p $OUT/$n; rm -rf $OUT/$n/data; cp -r $FR/data $OUT/$n/data; touch $OUT/$n/DONE
}
sweep() {
  run_trial rot0_s0 0 0 0 1
  for SEED in 0 1; do
    for R in 1 2; do run_trial rot${R}_s$SEED $R 0 $SEED 0; done
    for T in 0.10 0.20; do run_trial trans${T}_s$SEED 0 $T $SEED 0; done
  done
}

# ---- 8. runtimes: PointPillars alone (batch size 1, on the clean cached painted set), then real segmentation + painting on the first 105 frames
time_pointpillars() {
  cd $D/tools
  python /root/pointpainting.py time-pointpillars $CK $OUT/pointpillars_timing.json 300
}
timing() {
  # the PointPillars timing reads painted points, so paint the clean set (from the cache) first
  rm -rf $K/painted_lidar_timing_clean; mkdir -p $K/painted_lidar_timing_clean
  paint KITTI_TRAINING_PATH=$K/ SCORE_CACHE_DIR=$SC PAINT_LIST=$IDS PERT_ROT_DEG=0 PERT_TRANS_M=0 PERT_SEED=0 \
    SAVE_DIR=$K/painted_lidar_timing_clean/ TIMING_JSON=$OUT/clean_cached.timing.json > $OUT/timing_clean.paint.log 2>&1 || true
  rm -rf $K/painted_lidar; mv $K/painted_lidar_timing_clean $K/painted_lidar
  (time_pointpillars) > $OUT/pointpillars_timing.log 2>&1
  rm -rf $K/painted_lidar
  head -105 $IDS > /root/eval1000_ids105.txt
  rm -rf $K/painted_lidar_timing_uncached; mkdir -p $K/painted_lidar_timing_uncached
  paint KITTI_TRAINING_PATH=$K/ PAINT_LIST=/root/eval1000_ids105.txt PERT_ROT_DEG=0 PERT_TRANS_M=0 PERT_SEED=0 \
    SAVE_DIR=$K/painted_lidar_timing_uncached/ TIMING_JSON=$OUT/uncached.timing.json > $OUT/timing_uncached.paint.log 2>&1
  rm -rf $K/painted_lidar_timing_uncached
}

once 1_patch patch_fork
once 2_fetch fetch
once 3_paint_train paint_train
once 4_infos infos
once 5_train train
once 6_eval_infos eval_infos
once 7_sweep sweep
once 8_timing timing
echo ALL_DONE
