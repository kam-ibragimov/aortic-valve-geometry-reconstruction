import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# repository root: for the project packages (data_postprocessing); standalone_scripts/: for
# imports like slicer_project_generator.scripts... when the script is run directly
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "standalone_scripts"))

from configurator.local_paths import get_data_path
from slicer_project_generator.scripts.gui import CaseSelector
from slicer_project_generator.scripts.generator import ProjectGenerator
from data_preprocessing.text_worker import json_reader

# True: GH/CI pred curves with ends pulled to the landmarks (as in dict_all_case after main.py).
# False: raw network curves (centre line of the predicted mask, no anchoring); the project folder
# gets the suffix _raw (cases_visualization/<case>_raw) so the anchored project of the case is kept.
ANCHOR_CURVES = True

def main(data_path):
    dict_all_case_path = os.path.join(data_path, "dict_all_case.json")
    output_folder = os.path.join(data_path, "result", "cases_visualization")
    original_img_folder = os.path.join(data_path, "image_nii")
    original_aorta_mask_folder = os.path.join(data_path, "mask_aorta_segment")
    pred_aorta_mask_folder = os.path.join(data_path,  "nnUNet_folder", "nnUNet_test", "Dataset421_AortaSegment_consolidated")
    gh_lines_pred_mask_folder = os.path.join(data_path, "nnUNet_folder", "nnUNet_test", "Dataset424_GhLines")
    ci_lines_pred_mask_folder = os.path.join(data_path, "nnUNet_folder", "nnUNet_test", "Dataset425_CiLines")
    dict_all_case = json_reader(dict_all_case_path)
    # get a list of cases
    cases = list(dict_all_case.keys())

    # show the selection window
    selector = CaseSelector(cases, gh_lines_pred_mask_folder)
    selected_case, gh_lines_pred_mask_file = selector.run()

    if not selected_case:
        print("Case not selected, exit...")
        return

    def _pred_file(folder):
        path = os.path.join(folder, selected_case + ".nii.gz")
        return path if os.path.exists(path) else None

    # generate the project
    generator = ProjectGenerator(case_name=selected_case,
                                 output_folder=output_folder,
                                 original_img_folder=original_img_folder,
                                 original_aorta_mask_folder=original_aorta_mask_folder,
                                 case_data=dict_all_case[selected_case],
                                 gh_lines_pred_mask_file=gh_lines_pred_mask_file,
                                 ci_lines_pred_mask_file=_pred_file(ci_lines_pred_mask_folder),
                                 pred_aorta_mask_file=_pred_file(pred_aorta_mask_folder),
                                 anchor_curves=ANCHOR_CURVES)
    project_file = generator.generate()

    print(f"Project created: {project_file}")

if __name__ == "__main__":
    main(get_data_path(sys.argv[1] if len(sys.argv) > 1 else None))