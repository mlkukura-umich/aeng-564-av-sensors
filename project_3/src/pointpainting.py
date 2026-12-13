"""PointPainting helpers that run inside the GPU machine's environment, from the fork's detector folder (it needs the `pcdet` package). Subcommands:

  eval-infos                              info file for the 1,000 evaluation frames in data/kitti_eval1000
  time-pointpillars <ckpt> <out.json> N   time PointPillars alone on the first N frames (batch size 1)"""
import json
import sys
import time
from pathlib import Path


def eval_infos():
    import pickle
    import yaml
    from easydict import EasyDict
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    cfg = EasyDict(yaml.load(open("tools/cfgs/dataset_configs/kitti_dataset.yaml"), Loader=yaml.FullLoader))
    root = Path("/root/PointPainting/detector/data/kitti_eval1000")
    ds = KittiDataset(dataset_cfg=cfg, class_names=["Car", "Pedestrian", "Cyclist"], training=False, root_path=root)
    infos = ds.get_infos(num_workers=4, has_label=True, count_inside_pts=True)
    pickle.dump(infos, open(root / "kitti_infos_val.pkl", "wb"))
    print("infos:", len(infos))


def time_pointpillars(ckpt, out, n):
    import numpy as np
    import torch
    from pcdet.config import cfg, cfg_from_yaml_file, cfg_from_list
    from pcdet.datasets import build_dataloader
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils import common_utils
    cfg_from_yaml_file("cfgs/kitti_models/pointpillar_painted.yaml", cfg)
    cfg_from_list(["DATA_CONFIG.DATA_PATH", "../data/kitti_eval1000"], cfg)
    logger = common_utils.create_logger()
    ds, loader, _ = build_dataloader(dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=2, logger=logger, training=False)
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=ds)
    model.load_params_from_file(filename=ckpt, logger=logger, to_cpu=False)
    model.cuda().eval()
    ms = []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            load_data_to_gpu(batch)
            torch.cuda.synchronize()
            t = time.perf_counter()
            model(batch)
            torch.cuda.synchronize()
            ms.append((time.perf_counter() - t) * 1000)
            if i + 1 >= n:
                break
    a = np.array(ms[20:])
    json.dump({"gpu": torch.cuda.get_device_name(0), "batch_size": 1, "frames_timed": int(len(a)), "pointpillars_ms_mean": float(a.mean()),
               "pointpillars_ms_median": float(np.median(a)), "pointpillars_ms_p95": float(np.percentile(a, 95)),
               "note": "model forward incl. voxelization, pillar encoding, backbone, head and post-processing/NMS; excludes disk loading and host-to-GPU copy; first 20 frames dropped as warm-up"},
              open(out, "w"), indent=1)
    print(open(out).read())


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "eval-infos":
        eval_infos()
    elif len(sys.argv) == 5 and sys.argv[1] == "time-pointpillars":
        time_pointpillars(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        sys.exit(__doc__)
