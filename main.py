import os
from pathlib import Path
import json
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from configurator.equipment_analysis import get_free_cpus
from configurator.local_paths import get_data_path
from configurator.file_utils import clear_folder
from configurator.logging_setup import setup_loggers
from data_preprocessing.dcm_nii_converter import convert_dcm_to_nii, check_dcm_info
from data_preprocessing.stl_nii_converter import convert_and_cut_stl
from data_preprocessing.text_worker import (json_reader, yaml_reader, yaml_save, json_save,
                                            add_info_logging, parse_txt_file)
from data_preprocessing.csv_worker import write_csv, read_csv
from data_preprocessing.crop_nii import cropped_image, find_global_size
from data_postprocessing.controller_analysis import (landmarks_analysis, mask_analysis, curve_lines_analysis,
                                                     basal_ring_analysis)
from data_postprocessing.mask_consolidation import consolidate_aorta_masks
from data_visualization.markers import process_markers, process_mask_curve_lines
from models.controller_nnUnet import process_nnunet
from data_preprocessing.oblique_slice_extractor import process_br_plane_corrections
from interobserver_study.controller_interobserver import process_interobserver_comparison
from interobserver_study.controller_morphometry import process_interobserver_morphometry


def _find_series_folders(root_folder, types_file, parent=False):
    if isinstance(types_file, str):
        types_file = [types_file]
    series_folders = set()
    for ext in types_file:
        for file_path in Path(root_folder).rglob(f"*.{ext}"):
            if parent:
                series_folders.add(file_path.parent)
            else:
                series_folders.add(file_path)
    return list(series_folders)



def controller(data_path, cpus):
    result_folder = os.path.join(data_path, "result")
    dicom_folder = os.path.join(data_path, "dicom")
    image_folder = os.path.join(data_path, "image_nii")
    image_crop_folder = os.path.join(data_path, "image_nii_crop")
    txt_points_folder = os.path.join(data_path, "txt_points")
    stl_aorta_segment_folder = os.path.join(data_path, "stl_aorta_segment")
    nnUNet_folder = os.path.join(data_path, "nnUNet_folder")
    interobserver_txt_points_folder = os.path.join(data_path, "interobserver_txt_points")
    mask_aorta_segment_folder = os.path.join(data_path, "mask_aorta_segment")
    mask_6_landmarks_folder = os.path.join(data_path, "mask_6_landmarks")
    mask_gh_lines_folder = os.path.join(data_path, "mask_gh_lines")
    mask_ci_lines_folder = os.path.join(data_path, "mask_ci_lines")


    controller_path = os.path.join(Path(__file__).resolve().parent, "controller.yaml")
    dict_all_case_path = os.path.join(data_path, "dict_all_case.json")

    dict_all_case = {}
    if os.path.isfile(controller_path):
        controller_dump = yaml_reader(controller_path)
    else:
        controller_dump = {}
    # Device for nnU-Net training and prediction: cuda, cpu or mps
    nnunet_device = controller_dump.get("nnunet_device", "cuda")

    # ================================================================================================
    # 1. DATA: DICOM metadata, train/test split, conversion, manual markup
    # Result: image_nii/, result/train_test_lists.csv, dict_all_case.json (GT landmarks and curves).
    # ================================================================================================
    # Summary of DICOM headers of all cases -> result/dicom_metadata_info.csv (+ .xlsx, _summary.json)
    if not controller_dump.get("check_metadata_dicom"):
        dicom_folders = _find_series_folders(dicom_folder, "dcm", parent=True)

        # Cases are independent: headers are read in parallel, the row order is kept
        with ProcessPoolExecutor(max_workers=cpus) as executor:
            summary_info = list(executor.map(check_dcm_info, sorted(dicom_folders)))
        df = pd.DataFrame(summary_info)
        write_csv(df, result_folder, "dicom_metadata_info.csv")
        # Excel copy for viewing (openpyxl does not write tuples, so they are converted to strings)
        df.map(lambda x: str(x) if isinstance(x, (tuple, list)) else x).to_excel(
            os.path.join(result_folder, "dicom_metadata_info.xlsx"), index=False)

        # Save a JSON with the unique values of each column (except case_name)
        unique_info = {
            col: sorted([str(x) for x in df[col].dropna().unique().tolist()])
            for col in df.columns if col != "case_name"
        }

        # Convert to serializable types
        def convert(o):
            if isinstance(o, (tuple, list)):
                return list(o)
            return str(o)

        json_path = os.path.join(result_folder, "dicom_metadata_info_summary.json")
        with open(json_path, "w") as f:
            json.dump(unique_info, f, indent=4, default=convert)

        controller_dump["check_metadata_dicom"] = True
        yaml_save(controller_dump, controller_path)

    if not controller_dump.get("create_train_test_lists"):
        # Random 80/20 (train/test) split, separately in each group: g (Homburg), n (normal), p (pathology).
        # The seed is not fixed: a new run gives its own split.
        df = read_csv(result_folder, "dicom_metadata_info.csv")

        # Homburg cases (H...) are renamed to g1..gN, the others keep their names
        h_mask = df['case_name'].str.startswith('H')
        df['used_case_name'] = df['case_name']
        df.loc[h_mask, 'used_case_name'] = [f'g{i}' for i in range(1, h_mask.sum() + 1)]

        df['type_series'] = 'train'
        for letter in ['g', 'n', 'p']:
            group = df[df['used_case_name'].str.startswith(letter)]
            test_idx = group.sample(n=round(len(group) * 0.2)).index
            df.loc[test_idx, 'type_series'] = 'test'

        df = df[['case_name', 'used_case_name', 'type_series']]
        write_csv(df, result_folder, "train_test_lists.csv")

        controller_dump["create_train_test_lists"] = True
        yaml_save(controller_dump, controller_path)

    # The split is read on every run: all steps below use it
    train_test_lists = read_csv(result_folder, "train_test_lists.csv")

    # DICOM -> nii.gz resampled to 0.4 mm; files are named by used_case_name (H... -> g1..gN)
    if not controller_dump.get("convert_resample_dicom"):
        clear_folder(image_folder)
        dicom_folders = _find_series_folders(dicom_folder, "dcm", parent=True)

        for folder_path in dicom_folders:
            org_folder_name = folder_path.name
            try:
                new_file_name = train_test_lists.loc[
                    train_test_lists['case_name'] == org_folder_name, 'used_case_name'
                ].values[0]
            except IndexError:
                add_info_logging(f"'{org_folder_name}' not found in CSV.")
                continue

            img_convert_path = os.path.join(image_folder, new_file_name)
            convert_dcm_to_nii(str(folder_path), img_convert_path, zip=True)

        controller_dump["convert_resample_dicom"] = True
        yaml_save(controller_dump, controller_path)

    # Dict of all cases: loaded from disk; if missing, it is rebuilt by step create_dict_all_case
    if not dict_all_case:
        if os.path.isfile(dict_all_case_path):
            dict_all_case = json_reader(dict_all_case_path)
        else:
            controller_dump["create_dict_all_case"] = False
            yaml_save(controller_dump, controller_path)
            add_info_logging("There is no data dictionary for all cases. The dictionary will be regenerated.")

    # Manual markup from txt (Slicer) -> dict_all_case.json
    if not controller_dump.get("create_dict_all_case"):
        txt_files = _find_series_folders(txt_points_folder, "txt")
        dict_all_case = {}

        for txt_path in txt_files:
            case_base_name = txt_path.stem[2:]  # drop the first 2 characters

            if case_base_name[0] == "H":
                case_base_name = case_base_name + "_MJ"
            # Find in the dataframe
            match = train_test_lists[train_test_lists["case_name"] == case_base_name]
            if match.empty:
                add_info_logging(f" Not found: {case_base_name} in dict cases")
                continue

            used_case_name = match.iloc[0]["used_case_name"]
            # train/test is not stored here: the only source of the split is train_test_lists.csv
            parsed_data = parse_txt_file(txt_path)

            dict_all_case[used_case_name] = parsed_data

        json_save(dict_all_case, dict_all_case_path)
        controller_dump["create_dict_all_case"] = True
        yaml_save(controller_dump, controller_path)

    # GT basal ring: the "BR - closed" points are projected onto the GT R/L/N plane, the original -> "BR_org - closed".

    # A repeated run is safe: the offset is computed from "BR_org - closed", the original is not overwritten
    if not controller_dump.get("br_plane_offset"):
        dict_all_case = process_br_plane_corrections(dict_all_case, result_folder)
        json_save(dict_all_case, dict_all_case_path)
        controller_dump["br_plane_offset"] = True
        yaml_save(controller_dump, controller_path)


    # ================================================================================================
    # 2. AORTIC ROOT: GT mask and the segmentation network (Dataset421)
    # The network is trained on full images; its predictions are needed for the mask analysis and the BR section (section 5).
    # ================================================================================================
    # GT root mask from STL, cut by the nadirs and commissures
    if not controller_dump.get("mask_aorta_segment"):
        stl_files = _find_series_folders(stl_aorta_segment_folder, "stl")
        clear_folder(mask_aorta_segment_folder)
        for stl_path in stl_files:
            case_base_name = stl_path.stem

            if case_base_name[0] == "H":
                case_base_name = case_base_name + "_MJ"
            match = train_test_lists[train_test_lists["case_name"] == case_base_name]
            if match.empty:
                add_info_logging(f" Not found: {case_base_name} in dict cases")
                continue

            used_case_name = match.iloc[0]["used_case_name"]

            mask_aorta_segment_path = os.path.join(mask_aorta_segment_folder, f"{used_case_name}.nii.gz")
            image_path = os.path.join(image_folder, f"{used_case_name}.nii.gz")
            nadir_points = [dict_all_case[used_case_name]['R'][0],
                            dict_all_case[used_case_name]['L'][0],
                            dict_all_case[used_case_name]['N'][0]]
            commissural_points = [dict_all_case[used_case_name]['RLC'][0],
                                  dict_all_case[used_case_name]['RNC'][0],
                                  dict_all_case[used_case_name]['LNC'][0]]
            convert_and_cut_stl(stl_path, image_path, mask_aorta_segment_path,
                                nadir_points, commissural_points)
        controller_dump["mask_aorta_segment"] = True
        yaml_save(controller_dump, controller_path)

    if not controller_dump.get("nnUNet_aorta_segment_train"):
        labels = {'background': 0, 'aortic_valve': 1}
        num = controller_dump["number_aorta_segment"]
        name = controller_dump["name_aorta_segment"]
        process_nnunet(folder=nnUNet_folder, ds_folder_name=f"Dataset{num}_{name}", id_case=num,
                       folder_image_path=image_folder, folder_mask_path=mask_aorta_segment_folder,
                       labels=labels, train_test_lists=train_test_lists,
                       create_ds=True, training_mod=True, predicting_mod=True,
                       keep_largest_component=True, device=nnunet_device)
        controller_dump["nnUNet_aorta_segment_train"] = True
        yaml_save(controller_dump, controller_path)


    # ================================================================================================
    # 3. CROP: common size from the GT root masks and cropping of the images
    # The networks of section 4 are trained on the cropped images (image_nii_crop/).
    # ================================================================================================

    if not controller_dump.get("crop_img_size"):
        all_image_paths = [
            os.path.join(mask_aorta_segment_folder, f)
            for f in os.listdir(mask_aorta_segment_folder)
            if os.path.isfile(os.path.join(mask_aorta_segment_folder, f))
        ]

        padding = 10
        # Common bounding box of all images
        global_size = find_global_size(all_image_paths, padding)
        controller_dump["crop_img_size"] = [round(x) for x in global_size]
        yaml_save(controller_dump, controller_path)
    else:
        global_size = controller_dump["crop_img_size"]

    if not controller_dump.get("crop_images"):
        clear_folder(os.path.join(image_crop_folder))

        for case in os.listdir(os.path.join(image_folder)):
            cropped_image(mask_image_path=str(os.path.join(mask_aorta_segment_folder, case)),
                          input_image_path=str(os.path.join(image_folder, case)),
                          output_image_path=str(os.path.join(image_crop_folder, case)),
                          size=global_size)
        controller_dump["crop_images"] = True
        yaml_save(controller_dump, controller_path)


    # ================================================================================================
    # 4. STRUCTURE NETWORKS: GT masks and nnU-Net training on the cropped images
    # 6 landmarks (Dataset422), GH lines (Dataset424), CI lines (Dataset425).
    # ================================================================================================
    # 6 landmarks: nadirs R, L, N and commissures RLC, RNC, LNC, spheres of radius 9 voxels (3.6 mm at 0.4 mm)
    if not controller_dump.get("mask_6_landmarks"):
        clear_folder(os.path.join(mask_6_landmarks_folder))
        for case_name, points_dict in dict_all_case.items():
            process_markers(image_path=os.path.join(image_crop_folder, f"{case_name}.nii.gz"),
                            dict_case=points_dict,
                            output_path=os.path.join(mask_6_landmarks_folder, f"{case_name}.nii.gz"),
                            radius=9, keys_to_need={'R': 1, 'L': 2, 'N': 3, 'RLC': 4, 'RNC': 5, 'LNC': 6})
        controller_dump["mask_6_landmarks"] = True
        yaml_save(controller_dump, controller_path)

    if not controller_dump.get("nnUNet_6_landmarks_train"):
        labels = {"background": 0, "R": 1, "L": 2, "N": 3, "RLC": 4, "RNC": 5, "LNC": 6}
        num = controller_dump["number_6_landmarks"]
        name = controller_dump["name_6_landmarks"]
        process_nnunet(folder=nnUNet_folder, ds_folder_name=f"Dataset{num}_{name}", id_case=num,
                       folder_image_path=image_crop_folder, folder_mask_path=mask_6_landmarks_folder,
                       labels=labels, train_test_lists=train_test_lists,
                       create_ds=True, training_mod=True, predicting_mod=True, device=nnunet_device)
        controller_dump["nnUNet_6_landmarks_train"] = True
        yaml_save(controller_dump, controller_path)

    # Geometric height (GH) lines: tubes of radius 2 voxels (0.8 mm at 0.4 mm)
    if not controller_dump.get("mask_gh_lines"):
        clear_folder(os.path.join(mask_gh_lines_folder))
        for case_name, points_dict in dict_all_case.items():
            process_mask_curve_lines(image_path=os.path.join(image_crop_folder, f"{case_name}.nii.gz"),
                                  dict_case=points_dict,
                                  output_path=os.path.join(mask_gh_lines_folder, f"{case_name}.nii.gz"),
                                  radius=2, keys_to_need={'RGH': 1, 'LGH': 2, 'NGH': 3})
        controller_dump["mask_gh_lines"] = True
        yaml_save(controller_dump, controller_path)

    if not controller_dump.get("nnUNet_gh_lines_train"):
        labels = {'background': 0, 'RGH': 1, 'LGH': 2, 'NGH': 3}
        num = controller_dump["number_gh_lines"]
        name = controller_dump["name_gh_lines"]
        process_nnunet(folder=nnUNet_folder, ds_folder_name=f"Dataset{num}_{name}", id_case=num,
                       folder_image_path=image_crop_folder, folder_mask_path=mask_gh_lines_folder,
                       labels=labels, train_test_lists=train_test_lists,
                       create_ds=True, training_mod=True, predicting_mod=True, device=nnunet_device)
        controller_dump["nnUNet_gh_lines_train"] = True
        yaml_save(controller_dump, controller_path)

    # Cusp insertion (CI) lines: tubes of radius 2 voxels (0.8 mm at 0.4 mm)
    if not controller_dump.get("mask_ci_lines"):
        clear_folder(os.path.join(mask_ci_lines_folder))
        for case_name, points_dict in dict_all_case.items():
            process_mask_curve_lines(image_path=os.path.join(image_crop_folder, f"{case_name}.nii.gz"),
                                  dict_case=points_dict,
                                  output_path=os.path.join(mask_ci_lines_folder, f"{case_name}.nii.gz"),
                                  radius=2, keys_to_need={'RCI': 1, 'LCI': 2, 'NCI': 3})
        controller_dump["mask_ci_lines"] = True
        yaml_save(controller_dump, controller_path)

    if not controller_dump.get("nnUNet_ci_lines_train"):
        labels = {'background': 0, 'RCI': 1, 'LCI': 2, 'NCI': 3}
        num = controller_dump["number_ci_lines"]
        name = controller_dump["name_ci_lines"]
        process_nnunet(folder=nnUNet_folder, ds_folder_name=f"Dataset{num}_{name}", id_case=num,
                       folder_image_path=image_crop_folder, folder_mask_path=mask_ci_lines_folder,
                       labels=labels, train_test_lists=train_test_lists,
                       create_ds=True, training_mod=True, predicting_mod=True, device=nnunet_device)
        controller_dump["nnUNet_ci_lines_train"] = True
        yaml_save(controller_dump, controller_path)


    # ================================================================================================
    # 5. PREDICTION ANALYSIS: metrics against GT, the *_pred predictions are written to dict_all_case
    # The order matters: analysis_result_6_landmarks gives R/L/N_pred, RLC/RNC/LNC_pred, which are needed by
    # the BR section, the consolidation of the root mask and the anchors of the GH/CI curves.
    # ================================================================================================
    # Root mask metrics (network Dataset421 against GT)
    if not controller_dump.get("analysis_result_aorta_segment"):
        num = controller_dump["number_aorta_segment"]
        name = controller_dump["name_aorta_segment"]
        mask_analysis(data_path, result_folder, type_mask="aortic_valve", folder_name=f"Dataset{num}_{name}")
        controller_dump["analysis_result_aorta_segment"] = True
        yaml_save(controller_dump, controller_path)

    # 6-landmark metrics; centre of mass of the probabilities -> R_pred ... LNC_pred
    if not controller_dump.get("analysis_result_6_landmarks"):
        num = controller_dump["number_6_landmarks"]
        name = controller_dump["name_6_landmarks"]
        predictions = landmarks_analysis(Path(data_path), dict_all_case, ds_folder_name=f"Dataset{num}_{name}",
                                         probabilities_map=True)
        if predictions:
            for case_name, pred_coords in predictions.items():
                if case_name in dict_all_case:
                    dict_all_case[case_name].update(pred_coords)
            json_save(dict_all_case, dict_all_case_path)
        controller_dump["analysis_result_6_landmarks"] = True
        yaml_save(controller_dump, controller_path)

    if not controller_dump.get("analysis_result_br"):
        # Basal ring: section of the predicted 3D root mask (Dataset421) by the R/L/N_pred plane,
        # compared with GT "BR - closed" (projected onto the plane by step br_plane_offset),
        # 20 BR_pred points are written to dict_all_case. Needs R/L/N_pred from analysis_result_6_landmarks.
        num = controller_dump["number_aorta_segment"]
        name = controller_dump["name_aorta_segment"]
        br_result_name = f"Dataset{controller_dump['number_br_2d']}_{controller_dump['name_br_2d']}"
        predictions = basal_ring_analysis(data_path, result_folder, folder_name=f"Dataset{num}_{name}",
                                          result_name=br_result_name,
                                          dict_cases=dict_all_case,
                                          n_curve_points=20, use_cache=False)
        if predictions:
            for case_name, pred_coords in predictions.items():
                if case_name in dict_all_case:
                    dict_all_case[case_name].update(pred_coords)
            json_save(dict_all_case, dict_all_case_path)
        controller_dump["analysis_result_br"] = True
        yaml_save(controller_dump, controller_path)

    if not controller_dump.get("consolidate_aorta_mask"):
        # Aorta masks cut by planes through the predicted landmarks (*_pred in dict_all_case)
        # and the same analysis as for the raw network masks. The raw masks are not changed.
        num = controller_dump["number_aorta_segment"]
        name = controller_dump["name_aorta_segment"]
        ds_folder_name = f"Dataset{num}_{name}"
        consolidated_name = f"{ds_folder_name}_consolidated"
        consolidated_folder = os.path.join(nnUNet_folder, "nnUNet_test", consolidated_name)
        clear_folder(consolidated_folder)
        report = consolidate_aorta_masks(
            source_folder=os.path.join(nnUNet_folder, "nnUNet_test", ds_folder_name),
            output_folder=consolidated_folder,
            dict_all_case=dict_all_case)
        analysis_folder = mask_analysis(data_path, result_folder, type_mask="aortic_valve",
                                        folder_name=ds_folder_name,
                                        pred_folder_name=consolidated_name, use_cache=False)
        write_csv(pd.DataFrame(report), analysis_folder, f"{consolidated_name}_report.csv")
        controller_dump["consolidate_aorta_mask"] = True
        yaml_save(controller_dump, controller_path)

    # GH curves: centre line of the tube + spline, ends anchored to the nadirs R/L/N_pred -> RGH_pred ...
    if not controller_dump.get("analysis_result_gh_lines"):
        num = controller_dump["number_gh_lines"]
        name = controller_dump["name_gh_lines"]
        predictions = curve_lines_analysis(data_path, result_folder, folder_name=f"Dataset{num}_{name}",
                                           dict_cases=dict_all_case, keys_to_need={1: 'RGH', 2: 'LGH', 3: 'NGH'},
                                           name_result_folder="geometric_height_comparison",
                                           spline_smoothing=0.5,
                                           probabilities_map=False, curve2points=True,
                                           n_curve_points=20,
                                           anchor_keys={'RGH': ['R_pred'], 'LGH': ['L_pred'], 'NGH': ['N_pred']},
                                           blend_fraction=0.08)
        if predictions:
            for case_name, pred_coords in predictions.items():
                if case_name in dict_all_case:
                    dict_all_case[case_name].update(pred_coords)
            json_save(dict_all_case, dict_all_case_path)
        controller_dump["analysis_result_gh_lines"] = True
        yaml_save(controller_dump, controller_path)

    # CI curves: ends anchored to the commissures -> RCI_pred ...
    if not controller_dump.get("analysis_result_ci_lines"):
        num = controller_dump["number_ci_lines"]
        name = controller_dump["name_ci_lines"]
        predictions = curve_lines_analysis(data_path, result_folder, folder_name=f"Dataset{num}_{name}",
                                           dict_cases=dict_all_case, keys_to_need={1: 'RCI', 2: 'LCI', 3: 'NCI'},
                                           name_result_folder="cusp_insertion_comparison",
                                           spline_smoothing=0.1,
                                           probabilities_map=False, curve2points=True,
                                           n_curve_points=20,
                                           anchor_keys={'RCI': ['RLC_pred', 'RNC_pred'],
                                                        'LCI': ['RLC_pred', 'LNC_pred'],
                                                        'NCI': ['RNC_pred', 'LNC_pred']},
                                           blend_fraction=0.12)
        if predictions:
            for case_name, pred_coords in predictions.items():
                if case_name in dict_all_case:
                    dict_all_case[case_name].update(pred_coords)
            json_save(dict_all_case, dict_all_case_path)
        controller_dump["analysis_result_ci_lines"] = True
        yaml_save(controller_dump, controller_path)


    # ================================================================================================
    # 6. INTEROBSERVER: comparison of the network with two sets of expert markup
    # Reads *_pred and GT from dict_all_case and interobserver_txt_points/.
    # ================================================================================================
    # Curves (GH, CI, BR) and DSC of the root mask
    if not controller_dump.get("interobserver_curve_comparison"):
        num = controller_dump["number_aorta_segment"]
        name = controller_dump["name_aorta_segment"]
        process_interobserver_comparison(result_folder, dict_all_case, interobserver_txt_points_folder,
                                         aorta_segment_ds_name=f"Dataset{num}_{name}_consolidated",
                                         include_overlap_columns=False,
                                         include_median_column=True)
        controller_dump["interobserver_curve_comparison"] = True
        yaml_save(controller_dump, controller_path)

    # Morphometry from landmarks and curves
    if not controller_dump.get("interobserver_morphometry"):
        process_interobserver_morphometry(result_folder, dict_all_case, interobserver_txt_points_folder,
                                          include_overlap_columns=True)
        controller_dump["interobserver_morphometry"] = True
        yaml_save(controller_dump, controller_path)


if __name__ == "__main__":
    # Path to data/ for the current OS: from local_paths.yaml (see README, "Local paths")
    data_path = get_data_path()

    # Logs go to result/log/ (the folder, and with it result/, is created before the first step)
    setup_loggers(os.path.join(data_path, "result", "log"))
    free_cpus = get_free_cpus()

    controller(data_path, cpus=free_cpus)

