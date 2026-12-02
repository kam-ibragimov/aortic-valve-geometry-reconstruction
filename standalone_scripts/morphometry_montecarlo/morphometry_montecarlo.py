"""
Monte Carlo morphometry subproject: three ways to take the 6 landmarks from the nnU-Net probability maps
and the error of 7 morphometric parameters against the reference (manual markup).

Methods:
- MonteCarlo: 10 candidates per landmark: the centre of mass of the map (probability 50%) and the 9 voxels
  with the highest probability (the remaining 50% split equally). 1000 random draws of all 6 landmarks,
  each parameter is averaged over the draws. Error = mean - reference.
- MassCenter: centre of mass of the probability map (no threshold). Error = value - reference.
- Peak: the voxel with the highest probability. Error = value - reference.

Input (results of the main pipeline, python main.py):
  - nnUNet_folder/nnUNet_test/Dataset<number_6_landmarks>_<name_6_landmarks>/*.npz and *.nii.gz
  - dict_all_case.json: reference R...LNC and predictions R_pred...LNC_pred (to check the centre of mass)
Output: result/Monte_Carlo_<date>/MonteCarlo.csv, MassCenter.csv, Peak.csv
  (rows: parameters, columns: cases, signed error).

Run: python standalone_scripts/morphometry_montecarlo/morphometry_montecarlo.py [path to data]
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.ndimage import center_of_mass

REPO_ROOT = Path(__file__).resolve().parents[2]
# repository root: to import the project packages when the script is run directly
sys.path.insert(0, str(REPO_ROOT))

from configurator.local_paths import get_data_path
from configurator.logging_setup import setup_loggers
from data_preprocessing.text_worker import add_info_logging, yaml_reader
from morphometry.landmark_morphometry import landmarking_computeMeasurements_simplified

# landmark labels in the probability map (dataset.json Dataset422): R=1 ... LNC=6
LANDMARKS = ["R", "L", "N", "RLC", "RNC", "LNC"]

# name in the paper -> key in landmarking_computeMeasurements_simplified
METRICS = {
    "mICD": "IC_distance",
    "RLh": "RL_comm_height",
    "RNh": "RN_comm_height",
    "LNh": "LN_comm_height",
    "RICa": "R_flat_angle",
    "LICa": "L_flat_angle",
    "NICa": "N_flat_angle",
}

N_CANDIDATES = 10        # candidates per landmark: centre of mass + 9 highest voxels
COM_PERCENT = 50         # probability of picking the centre of mass, %
NUM_SIMULATIONS = 1000   # number of Monte Carlo draws
PRED_TOLERANCE_MM = 0.05  # tolerance of the centre-of-mass check against *_pred of the pipeline


def voxel_to_world(voxel_xyz, spacing, origin, direction):
    return np.dot(direction, voxel_xyz * spacing) + origin


def candidate_points(prob_map, spacing, origin, direction):
    """Monte Carlo candidates of one landmark: the centre of mass first, then the voxels with the highest probability.
    prob_map in axis order (z, y, x). Returns (N x 3 coordinates in mm, selection probabilities)."""
    com_voxel = np.array(center_of_mass(prob_map)).astype(float)

    prob_flat = prob_map.ravel()
    top_indices = np.argpartition(prob_flat, -N_CANDIDATES)[-N_CANDIDATES:]
    top_indices = top_indices[np.argsort(prob_flat[top_indices])][::-1]  # by decreasing probability
    top_voxels = np.array(np.unravel_index(top_indices, prob_map.shape)).T

    # centre of mass first; N_CANDIDATES points in total (centre of mass + N-1 highest voxels)
    candidate_voxels = np.vstack([com_voxel, top_voxels.astype(float)])[:N_CANDIDATES]
    candidate_voxels = candidate_voxels[:, [2, 1, 0]]  # (z, y, x) -> (x, y, z)
    points = np.array([voxel_to_world(v, spacing, origin, direction) for v in candidate_voxels])

    p_com = COM_PERCENT / 100
    p_others = (100 - COM_PERCENT) / (N_CANDIDATES - 1) / 100
    probabilities = [p_com] + [p_others] * (N_CANDIDATES - 1)
    return points, probabilities


def peak_point(prob_map, spacing, origin, direction):
    """The voxel with the highest probability, coordinates in mm."""
    peak_voxel = np.array(np.unravel_index(np.argmax(prob_map), prob_map.shape), dtype=float)[::-1]
    return voxel_to_world(peak_voxel, spacing, origin, direction)


def compute_metrics(landmarks):
    """landmarks: {"R": xyz, …, "LNC": xyz} -> {"mICD": …, …, "NICa": …}"""
    measurer = landmarking_computeMeasurements_simplified(landmarks)
    return {name: measurer.compute_individual_metric(key) for name, key in METRICS.items()}


def monte_carlo_metrics(candidates):
    """candidates: {landmark: (coordinates, probabilities)}. Mean of each parameter over NUM_SIMULATIONS draws."""
    values = {name: [] for name in METRICS}
    for _ in range(NUM_SIMULATIONS):
        landmarks = {}
        for lm in LANDMARKS:
            points, probabilities = candidates[lm]
            landmarks[lm] = points[np.random.choice(len(points), p=probabilities)]
        for name, value in compute_metrics(landmarks).items():
            values[name].append(value)
    return {name: np.mean(v) for name, v in values.items()}


def process_case(case, nii_path, npz_path, case_info):
    """Parameter errors (value - reference) of the three methods for one case."""
    image = sitk.ReadImage(str(nii_path))
    spacing = np.array(image.GetSpacing())
    origin = np.array(image.GetOrigin())
    direction = np.array(image.GetDirection()).reshape(3, 3)
    probabilities = np.load(npz_path)["probabilities"]

    candidates = {}
    peaks = {}
    for label, lm in enumerate(LANDMARKS, start=1):
        candidates[lm] = candidate_points(probabilities[label], spacing, origin, direction)
        peaks[lm] = peak_point(probabilities[label], spacing, origin, direction)
    mass_centers = {lm: candidates[lm][0][0] for lm in LANDMARKS}

    # check: the centre of mass must match the pipeline prediction *_pred
    for lm in LANDMARKS:
        pred = case_info.get(f"{lm}_pred")
        if pred is None:
            add_info_logging(f"{case}: no {lm}_pred in dict_all_case, centre-of-mass check skipped")
            continue
        diff = np.linalg.norm(mass_centers[lm] - np.asarray(pred, dtype=float).reshape(-1))
        if diff > PRED_TOLERANCE_MM:
            add_info_logging(f"{case}: centre of mass {lm} differs from {lm}_pred by {diff:.3f} mm")

    reference = compute_metrics({lm: np.asarray(case_info[lm], dtype=float).reshape(-1) for lm in LANDMARKS})
    results = {
        "MonteCarlo": monte_carlo_metrics(candidates),
        "MassCenter": compute_metrics(mass_centers),
        "Peak": compute_metrics(peaks),
    }
    return {method: {name: values[name] - reference[name] for name in METRICS}
            for method, values in results.items()}


def run(data_path):
    data_path = Path(data_path)
    result_folder = data_path / "result"
    setup_loggers(result_folder / "log", prefix="montecarlo")

    controller_dump = yaml_reader(REPO_ROOT / "controller.yaml")
    ds_folder = f"Dataset{controller_dump['number_6_landmarks']}_{controller_dump['name_6_landmarks']}"
    predictions_folder = data_path / "nnUNet_folder" / "nnUNet_test" / ds_folder
    with open(data_path / "dict_all_case.json", "r") as f:
        dict_all_case = json.load(f)

    output_folder = result_folder / f"Monte_Carlo_{datetime.now().strftime('%d_%m_%y')}"
    output_folder.mkdir(parents=True, exist_ok=True)
    add_info_logging(f"Monte Carlo: {ds_folder}, {NUM_SIMULATIONS} draws, {N_CANDIDATES} candidates, "
                     f"centre of mass {COM_PERCENT}%")

    errors = {"MonteCarlo": {}, "MassCenter": {}, "Peak": {}}
    npz_files = sorted(predictions_folder.glob("*.npz"))
    for i, npz_path in enumerate(npz_files, start=1):
        case = npz_path.stem
        if case not in dict_all_case:
            add_info_logging(f"{case}: not in dict_all_case.json, skipped")
            continue
        print(f"[{i}/{len(npz_files)}] {case}")
        case_errors = process_case(case, predictions_folder / f"{case}.nii.gz", npz_path, dict_all_case[case])
        for method, values in case_errors.items():
            errors[method][case] = values

    for method, by_case in errors.items():
        df = pd.DataFrame(by_case)          # rows: parameters, columns: cases
        df = df.loc[list(METRICS)]
        df.index.name = "name"
        df.to_csv(output_folder / f"{method}.csv")
    add_info_logging(f"Monte Carlo: {len(errors['MonteCarlo'])} cases, results in {output_folder}")
    print(f"Done: {output_folder}")


if __name__ == "__main__":
    run(get_data_path(sys.argv[1] if len(sys.argv) > 1 else None))
