"""
GNN refinement of the 6 landmarks and morphometry (a separate study, library morpho-gcn).

Needs results of the main pipeline (python main.py):
  - probability maps of the 6-landmark network: nnUNet_folder/nnUNet_test/Dataset<number_6_landmarks>_<name_6_landmarks>/*.npz
  - result/train_test_lists.csv (train/test split)
  - dict_all_case.json (reference 6 landmarks; the morpho-gcn input json files are built from it)
  - interobserver_txt_points/ (doctors' markup, 1 set and 2 set)
Results are written to gnn_folder/ and gnn_interobserver_study/.

Run: python standalone_scripts/gnn_morphometry/run_gnn.py [path to data]
Stages are switched on by the flags below.
"""
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# repository root: to import the project packages when the script is run directly
sys.path.insert(0, str(REPO_ROOT))

from configurator.local_paths import get_data_path
from configurator.logging_setup import setup_loggers
from data_preprocessing.csv_worker import read_csv
from data_preprocessing.text_worker import json_reader, yaml_reader
from controller_GNN import process_gnn, process_gnn_post_analysis

# --- Stages ---
TRAIN_TEST = True       # candidates from the probability maps, GNN training and test
POST_ANALYSIS = True    # ablation, interobserver, robustness

def run(data_path):
    result_folder = os.path.join(data_path, "result")
    setup_loggers(os.path.join(result_folder, "log"), prefix="gnn")

    # number and name of the 6-landmark dataset: from controller.yaml of the main pipeline
    controller_dump = yaml_reader(os.path.join(REPO_ROOT, "controller.yaml"))
    num = controller_dump["number_6_landmarks"]
    name = controller_dump["name_6_landmarks"]

    result_6_nnunet_folder = os.path.join(data_path, "nnUNet_folder", "nnUNet_test", f"Dataset{num}_{name}")
    gnn_folder = os.path.join(data_path, "gnn_folder")
    gnn_interobserver_folder = os.path.join(data_path, "gnn_interobserver_study")
    dict_all_case = json_reader(os.path.join(data_path, "dict_all_case.json"))
    interobserver_txt_points_folder = os.path.join(data_path, "interobserver_txt_points")
    train_test_lists = read_csv(result_folder, "train_test_lists.csv")

    if TRAIN_TEST:
        process_gnn(result_6_nnunet_folder=result_6_nnunet_folder, gnn_folder=gnn_folder,
                    train_test_lists=train_test_lists, dict_all_case=dict_all_case,
                    create_ds=True, training_mod=True, testing_mod=True,
                    max_retries=1, include_com=True)

    if POST_ANALYSIS:
        process_gnn_post_analysis(
            gnn_folder=gnn_folder,
            gnn_interobserver_folder=gnn_interobserver_folder,
            dict_all_case=dict_all_case,
            interobserver_txt_folder=interobserver_txt_points_folder,
            result_6_nnunet_folder=result_6_nnunet_folder,
            train_test_lists=train_test_lists,
            include_com=True,
            ablation_mod=True,
            interobserver_mod=True,
            robustness_mod=True,
        )


if __name__ == "__main__":
    run(get_data_path(sys.argv[1] if len(sys.argv) > 1 else None))
