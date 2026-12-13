"""Downloads KITTI frames from the public zips by reading only the needed files: python fetch_kitti.py <root> <image_2|image_3|velodyne|calib|label_2> <threads>
The frame ids come from <root>/ImageSets/trainval.txt and the files go to <root>/training/<modality>/. Only needs `remotezip`, so it also runs on the GPU machines."""
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from remotezip import RemoteZip

ZIPS = {"image_2": ("data_object_image_2.zip", "png"), "image_3": ("data_object_image_3.zip", "png"), "velodyne": ("data_object_velodyne.zip", "bin"),
        "calib": ("data_object_calib.zip", "txt"), "label_2": ("data_object_label_2.zip", "txt")}


def main(root, modality, threads):
    zip_name, ext = ZIPS[modality]
    url = "https://s3.eu-central-1.amazonaws.com/avg-kitti/" + zip_name
    dest = root / "training" / modality
    dest.mkdir(parents=True, exist_ok=True)
    ids = [l.strip() for l in open(root / "ImageSets" / "trainval.txt") if l.strip()]
    # empty label files are legitimate (no objects); any other empty file is a broken download
    todo = [i for i in ids if not (dest / f"{i}.{ext}").exists() or ((dest / f"{i}.{ext}").stat().st_size == 0 and modality != "label_2")]
    print(modality, "to fetch:", len(todo), flush=True)
    local = threading.local()

    def work(fid):
        if not hasattr(local, "z"):
            local.z = RemoteZip(url)
        data = local.z.read(f"training/{modality}/{fid}.{ext}")
        tmp = dest / f".{fid}.tmp"
        tmp.write_bytes(data)
        os.replace(tmp, dest / f"{fid}.{ext}")

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(work, todo))
    print("FETCH_DONE", modality, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
