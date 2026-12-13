#!/bin/bash
# CLOCs on a rented Tesla T4 (docker image smallmunich/ubt1804_second:v0).
# Fetches KITTI frames, trains the Pedestrian, Cyclist and Car fusion layers, and evaluates each class on the 1,000 evaluation frames.
#
# Put these on the instance first:
#   /root/CLOCs                  the CLOCs repository with the patches applied: copy clocs_second_patches.diff (from src/instances/) to /root and run
#                                `cd /root && patch -p0 -l < clocs_second_patches.diff` (-l because some upstream files have CRLF line endings)
#   /root/authors_second/{ped,cyc}   the CLOCs authors' pretrained SECOND checkpoints (Pedestrian, Cyclist)
#   /root/CLOCs/model_dir        the CLOCs authors' pretrained SECOND checkpoint (Car)
#   /root/lists/{T2,M,eval}.txt  frame lists: fusion training, monitoring, evaluation
#   /root/fetch_kitti.py         from src/
# After stage 1, copy the YOLO detections into /root/fusion2/d2_detection_data and /root/eval1000/d2_detection_data.
# They were made on a Mac with `python src/yolo.py detect --weights last.pt --images <dir> --ids <list> --out <dir> --device cpu`.
# Safe to re-run: finished stages and runs are skipped. Do not run anything else on the GPU meanwhile.
set -euo pipefail

PY=/root/anaconda3/bin/python3
F=/root/fusion2        # training frames (T2) + monitoring frames (M)
E=/root/eval1000       # evaluation frames
FT=/root/ft            # outputs
LOG=/root/logs
export PYTHONPATH=/root/CLOCs
mkdir -p $FT $LOG $FT/marks

declare -A SECCFG=([ped]=./configs/clocs_ped.config [cyc]=./configs/clocs_cyc.config [car]=./configs/car.fhd.config)
declare -A SECDIR=([ped]=/root/authors_second/ped [cyc]=/root/authors_second/cyc [car]=../model_dir)
declare -A CLS=([ped]=Pedestrian [cyc]=Cyclist [car]=Car)
declare -A BASE=([ped]=fuse_ped.config [cyc]=fuse_cyc.config [car]=car1500.config)
declare -A STEPS=([ped]=9000 [cyc]=9000 [car]=37120)
declare -A POS=([ped]=0.5 [cyc]=0.5 [car]=0.7)
declare -A NEG=([ped]=0.4 [cyc]=0.4 [car]=0.5)

die() { echo "$*" >&2; exit 1; }
once() { if [ ! -f $FT/marks/$1 ]; then echo "== $1"; "${@:2}"; touch $FT/marks/$1; fi; }

# ---- 1. packages and ImageSets
setup() {
  /root/anaconda3/bin/pip install -q "shapely<2" fire pybind11 tensorboardX protobuf scikit-image pillow remotezip 2>&1 | tail -2
  # this image's spconv needs full_mean off (otherwise SECOND does not reproduce its published results)
  sed -i 's/full_mean=True):/full_mean=False):/' "$($PY -c 'import spconv.utils as u; print(u.__file__)')"
  for R in $F $E; do mkdir -p $R/ImageSets $R/d2_detection_data; : > $R/ImageSets/test.txt; done
  cd /root/lists
  [ -z "$(comm -12 <(sort T2.txt M.txt) <(sort eval.txt))" ] || die "training or monitoring frames overlap the evaluation frames"
  cp T2.txt $F/ImageSets/train.txt; cp M.txt $F/ImageSets/val.txt; cat T2.txt M.txt > $F/ImageSets/trainval.txt
  for n in train val trainval; do cp eval.txt $E/ImageSets/$n.txt; done
}

# ---- 2. KITTI frames, fetched from the public zips with partial reads (the four files per frame that CLOCs needs)
fetch() {
  cd /root
  for R in $F $E; do for m in image_2 velodyne calib label_2; do $PY -u /root/fetch_kitti.py $R $m 8 > $LOG/fetch_$(basename $R)_$m.log 2>&1 & done; done
  wait
  check $F 1600; check $E 1000
}
check() {  # root, expected frame count
  for m in image_2 velodyne calib label_2; do
    [ "$(ls $1/training/$m | wc -l)" -ge $2 ] || die "fetch incomplete: $1 $m"
    [ $m = label_2 ] || [ -z "$(find $1/training/$m -type f -size 0 | head -1)" ] || die "empty files: $1 $m"
  done
}

# ---- 3. SECOND info files and reduced point clouds for both roots, plus the ground-truth database for training
prep() {
  for R in $F $E; do
    W=/root/cwd_$(basename $R); mkdir -p $W/data $R/training/velodyne_reduced; ln -sfn $R/ImageSets $W/data/ImageSets; cd $W
    $PY /root/CLOCs/second/create_data.py create_kitti_info_file --data_path=$R > $LOG/prep_$(basename $R)_infos.log 2>&1
    $PY /root/CLOCs/second/create_data.py create_reduced_point_cloud --data_path=$R > $LOG/prep_$(basename $R)_reduced.log 2>&1
  done
  cd /root/cwd_fusion2
  $PY /root/CLOCs/second/create_data.py create_groundtruth_database --data_path=$F > $LOG/prep_gtdb.log 2>&1
}

# ---- 4. training and evaluation configs: the shipped fusion configs pointed at each data root
configs() {
  cd /root/CLOCs/second
  for c in ped cyc car; do
    sed -e "s#/root/clocs_big#$F#g" configs/${BASE[$c]} > configs/ft_train_$c.config
    sed -e "s#/root/clocs_big#$E#g" configs/${BASE[$c]} > configs/ft_eval_$c.config
  done
}

envc() { export CLOCS_CLASS=${CLS[$1]} SECOND_CFG=${SECCFG[$1]} SECOND_DIR=${SECDIR[$1]} CLOCS_POS_IOU=${POS[$1]} CLOCS_NEG_IOU=${NEG[$1]}; }

# ---- 5. fusion layer training (training never exits by itself: stop it a few minutes after the last checkpoint)
train_class() {
  c=$1; O=$FT/fuse_$c; K=${STEPS[$c]}
  if [ -f $O/model/fusion_layer-$K.tckpt ] && [ -f $O/TRAIN_DONE ]; then return 0; fi
  [ -n "$(ls $F/d2_detection_data | head -1)" ] || die "copy the YOLO detections into $F/d2_detection_data and $E/d2_detection_data, then re-run"
  rm -rf $O; mkdir -p $O; envc $c; cd /root/CLOCs/second
  $PY -u pytorch/train.py train --config_path=./configs/ft_train_$c.config --model_dir=$O/model > $O/train.log 2>&1 &
  TP=$!
  until [ -f $O/model/fusion_layer-$K.tckpt ]; do sleep 30; kill -0 $TP 2>/dev/null || break; done
  sleep 240; kill $TP 2>/dev/null || true; sleep 5; kill -9 $TP 2>/dev/null || true
  [ -f $O/model/fusion_layer-$K.tckpt ] || die "fusion training failed: $c"
  touch $O/TRAIN_DONE; sleep 10
}

# ---- 6. evaluation on the 1,000 frames: args are class, run name, rotation (deg), translation (m), seed, checkpoint step, SECOND-only (0/1)
run_one() {
  local c=$1 TAG=$2 O=$FT/eval/$1/$2 RES T0 T1
  [ -f $O/DONE ] && return 0
  rm -rf $O; mkdir -p $O; envc $c; cd /root/CLOCs/second; T0=$(date +%s)
  CLOCS_PERT_ROT_DEG=$3 CLOCS_PERT_TRANS_M=$4 CLOCS_PERT_SEED=$5 CLOCS_NO_FUSION=${7:-0} \
    $PY -u pytorch/train.py evaluate --config_path=./configs/ft_eval_$c.config --model_dir=$FT/model_eval_$c --ckpt_path=$FT/fuse_$c/model/fusion_layer-$6.tckpt \
    --result_path=$O/res > $O/run.log 2>&1 || true   # the built-in scoring step can crash after the results are saved
  T1=$(date +%s); RES=$(ls $O/res/step_*/result.pkl 2>/dev/null | head -1 || true)
  [ -n "$RES" ] || die "evaluation failed: $c $TAG"
  touch $O/DONE; echo -e "$c\t$TAG\t$((T1-T0))" >> $FT/times.tsv; echo -e "$c\t$TAG\t$(md5sum $RES | cut -d' ' -f1)" >> $FT/hashes.tsv
}
eval_class() {
  c=$1; K=${STEPS[$c]}
  run_one $c second_only 0 0 0 $K 1
  run_one $c clocs_clean 0 0 0 $K
  for SD in 0 1; do
    for R in 1.0 2.0; do run_one $c rot${R}_s$SD $R 0 $SD $K; done
    for T in 0.10 0.20; do run_one $c trans${T}_s$SD 0 $T $SD $K; done
  done
}

once 1_setup setup
once 2_fetch fetch
once 3_prep prep
once 4_configs configs
for c in ped cyc car; do train_class $c; done
for c in ped cyc car; do eval_class $c; done
run_one car clocs_clean_ck9000 0 0 0 9000
echo ALL_DONE
