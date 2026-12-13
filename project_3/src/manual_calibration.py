"""Own-camera intrinsic calibration with the OpenCalib intrinsic tool: python manual_calibration.py

Reads data/checkerboard/checkerboard_*.png (photos of a printed 9x6-corner board with 25 mm squares) and writes
results/opencalib_intrinsic/run.log and intrinsics.json."""
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = ROOT / "data" / "checkerboard"
OUT_DIR = ROOT / "results" / "opencalib_intrinsic"
TOOL = Path(__file__).resolve().parent / "third_party" / "OpenCalib_camera_intrinsic"
BOARD = (9, 6)
SQUARE_MM = 25


def build_tool():
    """Builds the OpenCalib tool with CMake (needs OpenCV, for example `brew install opencv cmake`)."""
    build = TOOL / "build"
    shutil.rmtree(build, ignore_errors=True)
    opencv = subprocess.check_output(["brew", "--prefix", "opencv"], text=True).strip()
    subprocess.run(["cmake", "-S", str(TOOL), "-B", str(build), f"-DOpenCV_DIR={opencv}/lib/cmake/opencv5"], check=True)
    subprocess.run(["make", "-C", str(build)], check=True)


def calibrate():
    exe = TOOL / "bin" / "run_intrinsic_calibration"
    if not exe.exists():
        build_tool()
    images = sorted(IMAGE_DIR.glob("checkerboard_*.png"))
    with tempfile.TemporaryDirectory() as tmp:        # the tool writes its own output folders next to the images
        for p in images:
            shutil.copy(p, tmp)
        log = subprocess.run([str(exe), tmp + "/", str(SQUARE_MM), str(BOARD[0]), str(BOARD[1])], check=True, capture_output=True, text=True).stdout
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "run.log").write_text(log)
    matrix, rest = log.split("camera intrinsic:")[1].split("dist:")
    k = [float(x) for x in re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", matrix)]
    dist = [float(x) for x in re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", rest.split("Create dir")[0])]
    result = {"fx": k[0], "fy": k[4], "cx": k[2], "cy": k[5], "dist_k1_k2_p1_p2_k3": dist,
              "images_provided": len(images), "images_selected": log.count("Select image")}
    (OUT_DIR / "intrinsics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    calibrate()
