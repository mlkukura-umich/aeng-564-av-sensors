"""The random calibration error used in the sweep: a random rotation and translation of the LiDAR-to-camera extrinsic.

This mirrors what the instance patches do (they do not import it). For a trial that changes only the rotation or only the
translation, np.random.RandomState(seed) draws the same direction as the patches for that seed (the patches re-seed
for each component, so a trial changing both would differ)."""
import cv2
import numpy as np

from third_party.pcdet_vendored import Calibration


def random_unit_vector(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def sample_perturbation(rotation_deg, translation_m, rng):
    """One random rotation (3x3) and translation (3,) of the given sizes, to apply to every frame of a trial."""
    delta_r = np.eye(3)
    if rotation_deg:
        delta_r = cv2.Rodrigues(random_unit_vector(rng) * np.deg2rad(rotation_deg))[0]
    delta_t = np.zeros(3)
    if translation_m:
        delta_t = random_unit_vector(rng) * translation_m
    return delta_r, delta_t


def apply_perturbation(calib, delta_r, delta_t):
    """A new Calibration whose LiDAR-to-camera extrinsic is shifted by the given rotation and translation."""
    v2c = calib.V2C.copy()
    v2c[:3, :3] = (delta_r @ v2c[:3, :3]).astype(np.float32)
    v2c[:3, 3] += delta_t.astype(np.float32)
    return Calibration({"P2": calib.P2, "R0": calib.R0, "Tr_velo2cam": v2c})
