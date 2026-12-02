import json
import os
from pathlib import Path

import numpy as np

from configurator.file_utils import clear_folder
from data_preprocessing.slicer_txt_parser import get_case_number, parse_slicer_txt
from data_preprocessing.text_worker import add_info_logging
from morphometry.landmark_morphometry import landmarking_computeMeasurements_simplified
from morpho_gcn import MorphoGCN_Trainer, nnUnet_CandidatePointGenerator, CandidateRobustness
from plots import create_box_plot, plot_robustness_noise

# ---------------------------------------------------------------------------
# Project-specific configuration
# ---------------------------------------------------------------------------

_LANDMARK_NAMES = ["R", "L", "N", "RLC", "RNC", "LNC"]

_COHORT_COLORS = {
    "German (g…)": "#1f77b4",
    "Slovenian norm (n…)": "#ff7f0e",
    "Slovenian pathology (p…)": "#2ca02c",
    "Other": "#7f7f7f",
}

_LENGTH_MEASUREMENTS = [
    'BR_perimeter', 'BR_max', 'BR_min', 'BR_diameter',
    'IC_R', 'IC_L', 'IC_N', 'IC_distance',
    'RL_comm_height', 'RN_comm_height', 'LN_comm_height', 'mean_comm_height',
    'ST_perimeter', 'ST_max', 'ST_min', 'ST_diameter',
    'commissural_diameter', 'centroid_valve_height',
]

_ANGLE_MEASUREMENTS = [
    'RL_angle', 'RN_angle', 'LN_angle',
    'R_flat_angle', 'L_flat_angle', 'N_flat_angle',
    'R_vertical_angle', 'L_vertical_angle', 'N_vertical_angle',
    'mean_vertical_angle', 'BR_C_plane_angle',
]

_MEASUREMENT_GROUPS = {
    "length_mm": _LENGTH_MEASUREMENTS,
    "angle_deg": _ANGLE_MEASUREMENTS,
}


def _measurement_fn(landmarks):
    return landmarking_computeMeasurements_simplified(landmarks).get_all_metrics()


def _cohort_fn(case):
    if case.startswith("g"):
        return "German (g…)"
    if case.startswith("n"):
        return "Slovenian norm (n…)"
    if case.startswith("p"):
        return "Slovenian pathology (p…)"
    return "Other"


class _AorticMorphoGCN_Trainer(MorphoGCN_Trainer):
    """Project adapter: adds create_box_plot calls after core comparison methods."""

    def _save_comparison_results(self, df, result_folder):
        super()._save_comparison_results(df, result_folder)
        create_box_plot(result_folder, "gnn_vs_center_comparison.csv")

    def run_ablation_from_csv(self, gnn_results_csv, ablation_candidates_json_file, ablation_result_folder):
        super().run_ablation_from_csv(gnn_results_csv, ablation_candidates_json_file, ablation_result_folder)
        create_box_plot(ablation_result_folder, "gnn_vs_center_comparison.csv",
                       method3_col="abs_err_ablation", method3_label="nnUNet avg")

    def compare_interobserver(self, testing_folder, candidates_1set_json, candidates_2set_json, result_folder):
        super().compare_interobserver(testing_folder, candidates_1set_json, candidates_2set_json, result_folder)
        create_box_plot(result_folder, "interobserver_comparison.csv",
                       method1_col="abs_err_inter", method2_col="abs_err_intra",
                       method1_label="Inter-observer", method2_label="Intra-observer")



def _write_reference_jsons(dict_all_case, case_names, output_folder):
    """Project data -> morpho-gcn input. morpho-gcn reads a folder with one <case>.json per case
    holding the reference landmarks by name; it knows nothing about this project. Here the 6
    reference landmarks (_LANDMARK_NAMES, [x, y, z]) are taken from dict_all_case.json, where
    GT is stored as [[x, y, z]]."""
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    for case_name in case_names:
        case = dict_all_case.get(case_name)
        if case is None or any(key not in case for key in _LANDMARK_NAMES):
            add_info_logging(f"dict_all_case: no reference landmarks for {case_name}, skipping.",
                             "work_logger")
            continue
        landmarks = {key: np.ravel(case[key]).astype(float).tolist() for key in _LANDMARK_NAMES}
        with open(output_folder / f"{case_name}.json", "w") as f:
            json.dump(landmarks, f, indent=4)


def _make_trainer():
    return _AorticMorphoGCN_Trainer(
        feature_names=landmarking_computeMeasurements_simplified.get_measurement_names(),
        measurement_fn=_measurement_fn,
        landmark_names=_LANDMARK_NAMES,
        cohort_fn=_cohort_fn,
        cohort_colors=_COHORT_COLORS,
        measurement_groups=_MEASUREMENT_GROUPS,
    )


# ---------------------------------------------------------------------------
# Project classes
# ---------------------------------------------------------------------------

class GNNProject:

    MIN_DIST_GNN = 1.0
    MIN_DIST_SIMPLE = 1.0

    def __init__(self, result_6_nnunet_folder, gnn_folder, train_test_lists):
        self.result_6_nnunet_folder = result_6_nnunet_folder
        self.gnn_folder = gnn_folder
        self.train_test_lists = train_test_lists

    def landmark_nnUnet_generateCandidates(self, min_dist=None, output_filename='landmark_candidates.json',
                                           include_com=True):
        if min_dist is None:
            min_dist = self.MIN_DIST_GNN
        output_path = os.path.join(self.gnn_folder, output_filename)
        if not os.path.isfile(output_path):
            extractor = nnUnet_CandidatePointGenerator(
                json_path=self.result_6_nnunet_folder + '/dataset.json',
                n_candidates=5,
                min_dist=min_dist,
                threshold=0.15,
                include_com=include_com
            )
            results = extractor.extract_candidate_points(self.result_6_nnunet_folder)
            extractor.save_results(results, output_path)

    def landmark_GNN_train(self):
        trainer = _make_trainer()
        trainer.train_morpho_gcn2(self.gnn_folder, self.gnn_folder + '/data/training')

    def landmark_GNN_test(self, mae_primary_threshold=None, max_retries=5):
        trainer = _make_trainer()
        trainer.compare_gnn_vs_center(self.gnn_folder, self.gnn_folder + '/data/testing',
                                      self.gnn_folder + '/landmark_candidates.json',
                                      self.gnn_folder + '/results/',
                                      mae_primary_threshold=mae_primary_threshold,
                                      max_retries=max_retries)

    def configure_folder(self, dict_all_case):
        df = self.train_test_lists
        for series_type, subfolder in (("train", "training"), ("test", "testing")):
            output_folder = Path(self.gnn_folder) / "data" / subfolder
            clear_folder(output_folder)
            case_names = df.loc[df["type_series"] == series_type, "used_case_name"].dropna()
            _write_reference_jsons(dict_all_case, case_names, output_folder)


def process_gnn(result_6_nnunet_folder, gnn_folder, train_test_lists, dict_all_case, create_ds=False,
                training_mod=False, testing_mod=False,
                mae_primary_threshold=None, max_retries=5, include_com=True):

    gnn_worker = GNNProject(result_6_nnunet_folder=result_6_nnunet_folder,
                            gnn_folder=gnn_folder,
                            train_test_lists=train_test_lists)
    if create_ds:
        gnn_worker.configure_folder(dict_all_case=dict_all_case)
        gnn_worker.landmark_nnUnet_generateCandidates(include_com=include_com)
    if training_mod:
        gnn_worker.landmark_GNN_train()
    if testing_mod:
        gnn_worker.landmark_GNN_test(mae_primary_threshold=mae_primary_threshold, max_retries=max_retries)


def process_gnn_robustness(gnn_folder, result_folder,
                           sigma_grid=None, p_grid=None, n_seeds=None):
    sweep_csv = os.path.join(result_folder, "robustness_noise_sweep.csv")

    if not os.path.exists(sweep_csv):
        candidates_json = os.path.join(gnn_folder, "landmark_candidates.json")
        testing_folder = os.path.join(gnn_folder, "data", "testing")

        robustness = CandidateRobustness(units="mm")
        robustness.run_sweep(
            trainer=_make_trainer(),
            model_folder=gnn_folder,
            reference_landmark_folders=testing_folder,
            candidates_json_path=candidates_json,
            result_folder=result_folder,
            landmark_keys=_LANDMARK_NAMES,
            sigma_grid=sigma_grid,
            p_grid=p_grid,
            n_seeds=n_seeds,
        )

    plot_robustness_noise(robustness_folder=result_folder)


def process_gnn_post_analysis(gnn_folder, gnn_interobserver_folder, dict_all_case,
                               interobserver_txt_folder,
                               result_6_nnunet_folder=None, train_test_lists=None, include_com=True,
                               ablation_mod=True, interobserver_mod=True, robustness_mod=True):
    if result_6_nnunet_folder is not None and train_test_lists is not None:
        gnn_worker = GNNProject(result_6_nnunet_folder=result_6_nnunet_folder,
                                gnn_folder=gnn_folder, train_test_lists=train_test_lists)
        gnn_worker.landmark_nnUnet_generateCandidates(
            min_dist=GNNProject.MIN_DIST_SIMPLE,
            output_filename='landmark_candidates_simple.json',
            include_com=include_com
        )

    if ablation_mod:
        candidates_simple = os.path.join(gnn_folder, "landmark_candidates_simple.json")
        gnn_results_csv = os.path.join(gnn_folder, "results", "gnn_vs_center_comparison.csv")
        missing = [p for p in [candidates_simple, gnn_results_csv] if not os.path.isfile(p)]
        if missing:
            add_info_logging(f"[post_analysis:ablation] Skipping — missing files: {missing}")
        else:
            trainer = _make_trainer()
            trainer.run_ablation_from_csv(
                gnn_results_csv=gnn_results_csv,
                ablation_candidates_json_file=candidates_simple,
                ablation_result_folder=os.path.join(gnn_folder, "results_ablation") + "/"
            )

    if interobserver_mod:
        set1 = os.path.join(interobserver_txt_folder, "1 set")
        set2 = os.path.join(interobserver_txt_folder, "2 set")
        has_set1 = os.path.isdir(set1) and any(Path(set1).glob("*.txt"))
        has_set2 = os.path.isdir(set2) and any(Path(set2).glob("*.txt"))
        if not (has_set1 and has_set2):
            add_info_logging(f"[post_analysis:interobserver] Skipping — txt files not found at {interobserver_txt_folder}")
        else:
            process_gnn_interobserver(gnn_folder=gnn_interobserver_folder,
                                       dict_all_case=dict_all_case,
                                       interobserver_txt_folder=interobserver_txt_folder,
                                       create_ds=True, testing_mod=True)

    if robustness_mod:
        candidates_json = os.path.join(gnn_folder, "landmark_candidates.json")
        if not os.path.isfile(candidates_json):
            add_info_logging(f"[post_analysis:robustness] Skipping — landmark_candidates.json not found at {gnn_folder}")
        else:
            process_gnn_robustness(gnn_folder=gnn_folder,
                                   result_folder=os.path.join(gnn_folder, "robustness_noise"))


class GNNInterobserverProject:

    LANDMARK_KEYS = {'R', 'L', 'N', 'RLC', 'RNC', 'LNC'}

    def __init__(self, gnn_folder):
        self.gnn_folder = gnn_folder

    def configure_folder(self, dict_all_case, interobserver_txt_folder):
        testing_folder = Path(self.gnn_folder) / "data" / "testing"

        def _case_numbers(set_folder):
            return {get_case_number(f.name) for f in set_folder.iterdir()
                    if f.suffix == '.txt' and get_case_number(f.name)}

        case_numbers = (_case_numbers(Path(interobserver_txt_folder) / "1 set")
                        & _case_numbers(Path(interobserver_txt_folder) / "2 set"))
        _write_reference_jsons(dict_all_case, sorted(f"n{num}" for num in case_numbers), testing_folder)

    def generate_interobserver_candidates(self, interobserver_txt_folder):
        set1_folder = Path(interobserver_txt_folder) / "1 set"
        set2_folder = Path(interobserver_txt_folder) / "2 set"

        for set_folder, out_name in [(set1_folder, "landmark_candidates_1set.json"),
                                     (set2_folder, "landmark_candidates_2set.json")]:
            candidates = {}
            for txt_file in sorted(set_folder.iterdir()):
                if txt_file.suffix != '.txt':
                    continue
                num = get_case_number(txt_file.name)
                if num is None:
                    continue
                case_name = f"n{num}"
                points = parse_slicer_txt(txt_file)

                if not points:
                    add_info_logging(f"{txt_file.name}: no landmark points parsed.", "work_logger")
                    continue

                case_entry = {}
                for lm in self.LANDMARK_KEYS:
                    if lm not in points:
                        add_info_logging(f"{txt_file.name}: missing landmark {lm}.", "work_logger")
                        continue
                    case_entry[lm] = {
                        "candidate_points": [points[lm]],
                        "candidate_weights": [1.0]
                    }
                candidates[case_name] = case_entry

            out_path = Path(self.gnn_folder) / out_name
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, 'w') as f:
                json.dump(candidates, f, indent=2)

    def run_interobserver_test(self):
        trainer = _make_trainer()
        testing_folder = self.gnn_folder + '/data/testing'
        candidates_1set = self.gnn_folder + '/landmark_candidates_1set.json'
        candidates_2set = self.gnn_folder + '/landmark_candidates_2set.json'
        result_folder = self.gnn_folder + '/results/'
        trainer.compare_interobserver(testing_folder, candidates_1set, candidates_2set, result_folder)


def process_gnn_interobserver(gnn_folder, dict_all_case, interobserver_txt_folder,
                               create_ds=False, testing_mod=False):

    worker = GNNInterobserverProject(gnn_folder=gnn_folder)
    if create_ds:
        worker.configure_folder(dict_all_case=dict_all_case,
                                interobserver_txt_folder=interobserver_txt_folder)
        worker.generate_interobserver_candidates(interobserver_txt_folder=interobserver_txt_folder)
    if testing_mod:
        worker.run_interobserver_test()