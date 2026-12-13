/*
 * Copyright (C) 2020 by SenseTime Group Limited. All rights reserved.
 * Liu Zhuochun <liuzhuochun@sensetime.com>
 */

#include <iostream>
#include <dirent.h>

#include "IntrinsicCalibration.hpp"
#include <opencv2/opencv.hpp>

const char usage[] = 
    "\t./bin/run_intrinsic_calibration <calibration_image_dir> \n"
    "example:\n\t"
    "./bin/run_intrinsic_calibration ./data/\n";

int main(int argc, char** argv){
    if (argc < 2){
        std::cout << argv[0] << usage;
        return 1;
    }
    
    std::string input_image_path = argv[1];
    // local change: board geometry as optional arguments (upstream hard-codes 50 mm squares and 15 x 17 internal corners)
    int grid_size_mm = argc > 2 ? std::atoi(argv[2]) : 50;
    int corner_width = argc > 3 ? std::atoi(argv[3]) : 15;
    int corner_height = argc > 4 ? std::atoi(argv[4]) : 17;

    IntrinsicCalibration calibrator;
    calibrator.Calibrate(input_image_path, grid_size_mm, corner_width, corner_height);
    return 0;
}