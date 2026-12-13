# OpenCalib camera intrinsic calibration (vendored copy)

Source: OpenCalib / SensorsCalibration, `camera_intrinsic/intrinsic_calib`
(https://github.com/PJLab-ADG/SensorsCalibration), commit `7fe8d46caac040cbcd89cc65e79e5519df01bcd4` (2024-06-17), Apache License 2.0 (`LICENSE`).
Only that folder is kept (sources, headers, CMakeLists); the upstream README is `UPSTREAM_README.md`.

Local changes (`local_changes.diff`, three small edits):
- `CMakeLists.txt`: C++17 (OpenCV 5 headers need it) and drop the unused `libjsoncpp.a` / Boost link entries.
- `src/run_intrinsic_calibration.cpp`: optional arguments `grid_mm corner_width corner_height` (upstream hard-codes 50 mm squares and 15 x 17 internal corners,
  the board of its 900 x 1000 mm target). Nothing in the calibration code was changed; it calls `cv::calibrateCamera` on the corners it selects.

Build and run (macOS, Homebrew `opencv` 5.0.0 and `cmake`; upstream asks for OpenCV 2.4, which is not needed with these changes):

    cd src/third_party/OpenCalib_camera_intrinsic
    mkdir build && cd build && cmake .. -DOpenCV_DIR=$(brew --prefix opencv)/lib/cmake/opencv5 && make
    ../bin/run_intrinsic_calibration <image_dir>/ 25 9 6      # directory of images (trailing slash), square size in mm, internal corners across and down

The tool picks images itself (board large enough, not too inclined, different from those already chosen), prints the camera matrix and distortion
coefficients (k1, k2, p1, p2, k3), and writes `selected/` and `undistorted/` folders inside the image directory (so run it on a copy).
`python src/manual_calibration.py` builds and runs the tool on your photos and writes `results/opencalib_intrinsic/`.
