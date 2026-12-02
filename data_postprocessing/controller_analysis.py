import os
import json

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import SimpleITK as sitk
from data_postprocessing.mask_analysis import (mask_comparison, LandmarkCentersCalculator,
                                               extract_boundary_curve_world)
from data_postprocessing.plotting_graphs import plot_group_comparison, plot_table
from data_postprocessing.curve_utils import (resample_curve, sample_closed_curve_uniform,
                                             mean_point_to_curve_distance, point_to_curve_distances,
                                             load_labels_mask_sitk, vtk_to_numpy, apply_bezier_anchor)
from data_preprocessing.text_worker import add_info_logging
from data_preprocessing.oblique_slice_extractor import extract_3d_mask_section
from data_postprocessing.vtk_analysis import CenterlineExtractor


def load_mask(file_path, probabilities_map=True):
    if probabilities_map:
        mask_array = np.load(file_path)
        labels = len(mask_array["probabilities"])
        return mask_array, labels
    else:
        mask_img = sitk.ReadImage(file_path)
        mask_array = sitk.GetArrayFromImage(mask_img)
        labels = int(np.unique(mask_array).max()) + 1
        return mask_array, labels


def curve_lines_analysis(data_path,
                         result_path,
                         folder_name,
                         dict_cases,
                         keys_to_need,
                         name_result_folder,
                         spline_smoothing=1.0,
                         probabilities_map=True,
                         curve2points=False,
                         n_curve_points=None,
                         anchor_keys=None,
                         blend_fraction=0.15):

    date_str = datetime.now().strftime("%d_%m_%y")
    result_folder_path = os.path.join(result_path, f"{folder_name}_{date_str}")
    os.makedirs(result_folder_path, exist_ok=True)
    predictions = {}
    nnUNet_folder = os.path.join(data_path, "nnUNet_folder")
    result_mask_folder = os.path.join(nnUNet_folder, "nnUNet_test", folder_name)

    group_label_map = {
        "all": "All",
        "g": "Ger. path.",
        "p": "Slo. path.",
        "n": "Slo. norm."
    }

    if curve2points:
        per_case_c2p_csv = os.path.join(str(result_folder_path), "per_case_c2p_metrics.csv")
        not_found_csv = os.path.join(str(result_folder_path), "not_found_curves.csv")
        predictions_json_path = os.path.join(str(result_folder_path), "curve_predictions.json") if n_curve_points else None
        metrics_name_2 = ["MPCD"]

        use_cache = os.path.exists(per_case_c2p_csv) and (
            n_curve_points is None or (predictions_json_path and os.path.exists(predictions_json_path))
        )

        if use_cache:
            add_info_logging("Using cached metrics from CSV files", "work_logger")
            df_2 = pd.read_csv(per_case_c2p_csv)
            df_nf = pd.read_csv(not_found_csv) if os.path.exists(not_found_csv) else pd.DataFrame()
            if predictions_json_path and os.path.exists(predictions_json_path):
                with open(predictions_json_path) as f:
                    predictions = json.load(f)
        else:
            per_case_c2p_data = []
            not_found_data = []

            ext = "*.npz" if probabilities_map else "*.nii.gz"
            files = list(Path(result_mask_folder).glob(ext))
            vtk_curve_extractor = CenterlineExtractor(spline_smoothing=spline_smoothing)

            for file_path in files:
                asd_metric = []
                metrics_2 = {}
                case_name = file_path.name[:-4] if probabilities_map else file_path.name[:-7]
                first_char = case_name[0]
                masks_pred, levels_pred = load_mask(file_path, probabilities_map)
                for label in range(1, levels_pred):
                    if probabilities_map:
                        mask_pred = masks_pred["probabilities"][label]
                    else:
                        mask_pred = (masks_pred == label).astype(np.uint8)
                    mask_sitk = load_labels_mask_sitk(file_path, label)
                    vtk_curve_pred = vtk_curve_extractor.run(mask_pred, mask_sitk)
                    if vtk_curve_pred.GetNumberOfPoints() == 0:
                        add_info_logging(
                            f"Curve not found: case={case_name}, label={keys_to_need[label]}",
                            "work_logger"
                        )
                        not_found_data.append({
                            "case": case_name,
                            "group": first_char,
                            "label": keys_to_need[label]
                        })
                        asd_metric.append(np.nan)
                        continue
                    pts = vtk_to_numpy(vtk_curve_pred)
                    if len(pts) < 2:
                        asd_metric.append(np.nan)
                        continue
                    if anchor_keys:
                        label_name = keys_to_need[label]
                        for anchor_key in anchor_keys.get(label_name, []):
                            anchor_pt = dict_cases[case_name].get(anchor_key)
                            if anchor_pt is not None:
                                pts = apply_bezier_anchor(pts, anchor_pt, blend_fraction)
                    coord_org = dict_cases[case_name][keys_to_need[label]]
                    asd_metric.append(mean_point_to_curve_distance(coord_org, pts))
                    if n_curve_points:
                        sampled = resample_curve(pts, n_curve_points)
                        if case_name not in predictions:
                            predictions[case_name] = {}
                        predictions[case_name][keys_to_need[label] + "_pred"] = sampled
                metrics_2["case"] = case_name
                metrics_2["group"] = first_char
                asd_arr = np.array(asd_metric, dtype=float)
                metrics_2["MPCD"] = float(np.nanmean(asd_arr)) if not np.all(np.isnan(asd_arr)) else np.nan
                per_case_c2p_data.append(metrics_2)

            df_2 = pd.DataFrame(per_case_c2p_data)
            df_2.to_csv(per_case_c2p_csv, index=False)

            df_nf = pd.DataFrame(not_found_data)
            if not df_nf.empty:
                df_nf.to_csv(not_found_csv, index=False)

            if predictions_json_path:
                with open(predictions_json_path, "w") as f:
                    json.dump(predictions, f, indent=2)

        for metric_name in metrics_name_2:
            data_for_plot = df_2[['group', metric_name]].dropna(how='any')
            plot_group_comparison('group', metric_name, group_label_map, data_for_plot,
                                  os.path.join(str(result_folder_path), name_result_folder, "_2"))
        data_table_2 = [
            ["All",
             round(df_2["MPCD"].mean(numeric_only=True), 2),
             int(len(df_2["group"]))],
            ["German\npathology",
             round(df_2[df_2['group'] == "g"]["MPCD"].mean(numeric_only=True), 2),
             int(len(df_2[df_2['group'] == "g"]))],
            ["Slovenian\npathology",
             round(df_2[df_2['group'] == "p"]["MPCD"].mean(numeric_only=True), 2),
             int(len(df_2[df_2['group'] == "p"]))],
            ["Slovenian\nnormal",
             round(df_2[df_2['group'] == "n"]["MPCD"].mean(numeric_only=True), 2),
             int(len(df_2[df_2['group'] == "n"]))],
        ]
        columns_2 = ["Type", "Mean Point-to-Curve\nDistance, mm", "Number of\nimages"]
        results_table_c2p_path = os.path.join(result_folder_path, f"landmark_errors_c2p_{folder_name}.png")
        plot_table(data_table_2, columns_2, results_table_c2p_path)

        if not df_nf.empty:
            label_names = list(keys_to_need.values())
            groups = ["g", "p", "n"]
            group_display = {"g": "German\npathology", "p": "Slovenian\npathology", "n": "Slovenian\nnormal"}
            total_cases = len(df_2)
            nf_table = [["All"] + [int((df_nf["label"] == lbl).sum()) for lbl in label_names] + [total_cases]]
            for grp in groups:
                grp_total = int((df_2["group"] == grp).sum())
                nf_table.append(
                    [group_display[grp]] +
                    [int(((df_nf["label"] == lbl) & (df_nf["group"] == grp)).sum()) for lbl in label_names] +
                    [grp_total]
                )
            nf_columns = ["Type"] + [f"Not found\n{lbl}" for lbl in label_names] + ["Total\nimages"]
            nf_table_path = os.path.join(result_folder_path, f"not_found_curves_{folder_name}.png")
            plot_table(nf_table, nf_columns, nf_table_path)
            add_info_logging(f"Not found curves total: {len(df_nf)}", "work_logger")

    if curve2points:
        add_info_logging("Analysis completed", "work_logger")

    return predictions


def _br_section_masks(mask_folder, dict_cases):
    """(case_name, 2D section) for each case of mask_folder: the 3D aortic root mask is cut
    by the R/L/N_pred plane, the contour of the section is the basal ring."""
    for file_path in sorted(Path(mask_folder).glob("*.nii.gz")):
        case_name = file_path.name[:-7]
        points = dict_cases.get(case_name, {})
        if not all(k in points for k in ("R_pred", "L_pred", "N_pred")):
            add_info_logging(f"BR from 3D mask section: no R/L/N_pred for case {case_name} "
                             f"(run analysis_result_6_landmarks first).", "work_logger")
            continue
        yield case_name, extract_3d_mask_section(file_path, points["R_pred"], points["L_pred"],
                                                 points["N_pred"])


def basal_ring_analysis(data_path, result_path, folder_name, result_name, dict_cases,
                        n_curve_points=None, use_cache=True):
    # Network quality on BR: GT "BR - closed" is already projected onto the R/L/N plane by step br_plane_offset
    # (process_br_plane_corrections), so all cases are evaluated without exceptions. Whether the markup is
    # offset and by how much: see that step (result/br_plane_offset.csv).
    # folder_name: folder of the 3D aortic root masks in nnUNet_test; BR is taken as their section
    # by the R/L/N_pred plane.
    # result_name: name of the result folder in result_path (the date is appended).
    # use_cache=False: recompute even if the CSV and br_predictions.json of today already exist
    # (otherwise, after a change of method or code on the same day, old BR_pred points would be reused).
    date_str = datetime.now().strftime("%d_%m_%y")
    result_folder_path = os.path.join(result_path, f"{result_name}_{date_str}")
    os.makedirs(result_folder_path, exist_ok=True)

    nnUNet_folder = os.path.join(data_path, "nnUNet_folder")
    result_mask_folder = os.path.join(nnUNet_folder, "nnUNet_test", folder_name)

    per_case_csv = os.path.join(str(result_folder_path), "per_case_metrics_br.csv")
    predictions_json_path = os.path.join(str(result_folder_path), "br_predictions.json") if n_curve_points else None
    predictions = {}

    group_label_map = {
        "all": "All",
        "g": "Ger. path.",
        "p": "Slo. path.",
        "n": "Slo. norm."
    }

    needs_recompute = not use_cache or not os.path.exists(per_case_csv)
    if not needs_recompute:
        df = pd.read_csv(per_case_csv)
    if not needs_recompute and predictions_json_path and not os.path.exists(predictions_json_path):
        needs_recompute = True

    if needs_recompute:
        per_case_data = []
        for case_name, mask_sitk in _br_section_masks(result_mask_folder, dict_cases):
            first_char = case_name[0]

            if case_name not in dict_cases or "BR - closed" not in dict_cases[case_name]:
                add_info_logging(f"Missing BR - closed for case: {case_name}", "work_logger")
                continue

            mask_array = sitk.GetArrayFromImage(mask_sitk)

            # The section of the 3D mask is a fractional image after linear interpolation: its contour is taken
            # without binarization (see extract_3d_mask_section)
            pred_boundary = extract_boundary_curve_world(mask_array, mask_sitk, binarize=False)
            if len(pred_boundary) < 2:
                add_info_logging(f"Empty predicted boundary for case: {case_name}", "work_logger")
                continue

            gt_points = np.array(dict_cases[case_name]["BR - closed"])

            distances = point_to_curve_distances(gt_points, pred_boundary)
            mpcd = float(np.mean(distances))

            per_case_data.append({
                "case": case_name,
                "group": first_char,
                "MPCD": round(mpcd, 3)
            })

            if n_curve_points:
                sampled = sample_closed_curve_uniform(pred_boundary, n_curve_points)
                if sampled is not None:
                    predictions[case_name] = {"BR_pred": sampled}

        df = pd.DataFrame(per_case_data)
        df.to_csv(per_case_csv, index=False)
        if predictions_json_path:
            with open(predictions_json_path, "w") as f:
                json.dump(predictions, f, indent=2)
    else:
        add_info_logging("Using cached metrics from CSV files", "work_logger")
        if predictions_json_path and os.path.exists(predictions_json_path):
            with open(predictions_json_path) as f:
                predictions = json.load(f)

    data_for_plot = df[['group', 'MPCD']].dropna(how='any')
    plot_group_comparison('group', 'MPCD', group_label_map, data_for_plot,
                          os.path.join(str(result_folder_path), "basal_ring_comparison"))

    def _group_stats(group_key):
        sub = df if group_key is None else df[df['group'] == group_key]
        total = len(sub)
        asd_mean = round(float(sub["MPCD"].mean()), 2) if total > 0 else float('nan')
        return asd_mean, total

    groups = [
        ("All", None),
        ("German\npathology", "g"),
        ("Slovenian\npathology", "p"),
        ("Slovenian\nnormal", "n"),
    ]

    data_table = []
    for label, group_key in groups:
        asd_mean, total = _group_stats(group_key)
        data_table.append([label, asd_mean, total])

    columns = ["Type", "Mean Point-to-Curve\nDistance, mm", "Number of\nimages"]
    plot_table(data_table, columns, os.path.join(result_folder_path, f"br_errors_{result_name}.png"))
    add_info_logging("Basal ring analysis completed", "work_logger")
    return predictions


def mask_analysis(data_path, result_path, type_mask, folder_name, pred_folder_name=None, use_cache=True):
    """pred_folder_name: prediction folder in nnUNet_test if it differs from folder_name (GT
    is always taken from original_mask/folder_name); results are written to a folder with its name.
    use_cache=False: recompute the metrics even if the CSV of today already exists.
    Returns the path of the results folder."""
    pred_folder_name = pred_folder_name or folder_name
    date_str = datetime.now().strftime("%d_%m_%y")
    result_folder_path = os.path.join(result_path, f"{pred_folder_name}_{date_str}")
    os.makedirs(result_folder_path, exist_ok=True)
    per_case_csv = os.path.join(str(result_folder_path), "per_case_metrics.csv")

    group_label_map = {
        "all": "All",
        "g": "Ger. path.",
        "p": "Slo. path.",
        "n": "Slo. norm."
    }
    metrics = ["Dice", "IoU", "HD", "ASSD"]

    if use_cache and os.path.exists(per_case_csv):
        # Load data from files
        add_info_logging("Using cached metrics from CSV files", "work_logger")
        df = pd.read_csv(per_case_csv)
    else:
        # Recompute metrics
        per_case_data = mask_comparison(data_path, type_mask=type_mask, folder_name=folder_name,
                                        pred_folder_name=pred_folder_name)

        # Save per-case metrics
        df = pd.DataFrame(per_case_data)
        df.to_csv(per_case_csv, index=False)

    for metric_name in metrics:
        data_for_plot = df[['group', metric_name]].dropna(how='any')
        plot_group_comparison('group', metric_name, group_label_map, data_for_plot,
                              os.path.join(str(result_folder_path), "aorta_root_comparison"))

    group_rows = [
        ("All", None),
        ("German\npathology", "g"),
        ("Slovenian\npathology", "p"),
        ("Slovenian\nnormal", "n"),
    ]
    data_table = []
    for row_label, group_id in group_rows:
        sub_df = df if group_id is None else df[df["group"] == group_id]
        row = [row_label]
        for metric_name in metrics:
            mean_val = sub_df[metric_name].mean(numeric_only=True)
            std_val = sub_df[metric_name].std(numeric_only=True)
            row.append(f"{mean_val:.3f} ± {std_val:.3f}")
        row.append(int(len(sub_df)))
        data_table.append(row)
    # HD is computed by medpy without voxelspacing, so it is in voxels, not mm
    units = {"HD": ", voxels"}
    columns = (["Type"] + [f"{metric_name}{units.get(metric_name, '')}\nmean ± std" for metric_name in metrics]
               + ["Number of\nimages"])
    results_table_path = os.path.join(result_folder_path, f"aorta_segment_metrics_{pred_folder_name}.png")
    plot_table(data_table, columns, results_table_path)

    add_info_logging("Analysis completed", "work_logger")
    return result_folder_path


def landmarks_analysis(data_path, dict_all_case, ds_folder_name, probabilities_map=False):
    """Predictions of the 6 landmarks (centre of mass of the network probability maps) and their error against GT.
    Writes to result/<ds_folder_name>_<date>/ a CSV of errors, a JSON of predictions, a table and plots by group;
    returns {case_name: {"R_pred": [x, y, z], ...}} to be written to dict_all_case."""

    def process_file(file, original_mask_folder, probabilities_map):
        res_test = LandmarkCentersCalculator()
        file_name = file.name[:-4] + ".nii.gz"
        if probabilities_map:
            pred = res_test.extract_landmarks_com_npz(original_mask_folder / file_name, file)
        else:
            pred = res_test.extract_landmarks_com_nii(file)
        return pred

    def _compute_errors(true, pred, results, file_name, threshold=3.6):
        for number_key, name_key in point_name.items():
            dist = None
            if number_key == 'all':
                continue
            if number_key in pred:
                dist = np.linalg.norm(np.array(true[name_key.upper()][0]) - pred[number_key])  # Euclidean distance
                if dist > threshold:
                    dist = None

            results.append({
                "filename": file_name,
                "group": file_name[0],
                "point_id": name_key,
                "error": dist
            })
        return results

    data_path = Path(data_path)
    result_landmarks_folder = data_path / "nnUNet_folder" / "nnUNet_test" / ds_folder_name
    original_mask_folder = data_path / "nnUNet_folder" / "original_mask" / ds_folder_name
    date_str = datetime.now().strftime("%d_%m_%y")
    result_folder_path = data_path / "result" / f"{ds_folder_name}_{date_str}"
    result_folder_path.mkdir(parents=True, exist_ok=True)
    results_csv_path = result_folder_path / f"landmark_errors_{ds_folder_name}.csv"

    point_name = {"all": "All", 1: "r", 2: "l", 3: "n", 4: "rlc", 5: "rnc", 6: "lnc"}
    num_points = sum(1 for k in point_name if k != "all")
    type_label = {
        "all": "All",
        "g": "Ger. path.",
        "p": "Slo. path.",
        "n": "Slo. norm."
    }

    results = []  # list of dicts
    predictions = {}  # {case_name: {"R_pred": [x,y,z], ...}}

    predictions_json_path = result_folder_path / f"landmark_predictions_{ds_folder_name}.json"

    if os.path.exists(results_csv_path) and os.path.exists(predictions_json_path):
        # Load data from files
        add_info_logging("Using cached metrics from CSV files", "work_logger")
        results_df = pd.read_csv(results_csv_path)
        with open(predictions_json_path, "r") as f:
            predictions = json.load(f)
    else:
        ext = "*.npz" if probabilities_map else "*.nii.gz"
        files = list(result_landmarks_folder.glob(ext))

        for file in files:
            if file.name.endswith(".npz"):
                file_name = file.name[:-4]
            elif file.name.endswith(".nii.gz"):
                file_name = file.name[:-7]
            else:
                continue

            landmarks_pred = process_file(file, original_mask_folder, probabilities_map)
            if len(landmarks_pred.keys()) < num_points:
                add_info_logging(f"img: {file.name}, not found landmark: {num_points - len(landmarks_pred.keys())}",
                                 "result_logger")

            results = _compute_errors(dict_all_case[file_name], landmarks_pred, results, file_name)

            predictions[file_name] = {
                point_name[num_key].upper() + "_pred": landmarks_pred[num_key].tolist()
                for num_key in point_name
                if num_key != "all" and num_key in landmarks_pred
            }

        if not results:
            return predictions
        # Save the detailed CSV
        results_df = pd.DataFrame(results)
        results_df.to_csv(results_csv_path, index=False)
        with open(predictions_json_path, "w") as f:
            json.dump(predictions, f, indent=2)

    mean_error = results_df["error"].mean(numeric_only=True)
    std_error = results_df["error"].std(numeric_only=True)
    mean_error_ger_pat = results_df[results_df['group'] == "g"]["error"].mean(numeric_only=True)
    std_error_ger_pat = results_df[results_df['group'] == "g"]["error"].std(numeric_only=True)
    mean_error_slo_pat = results_df[results_df['group'] == "p"]["error"].mean(numeric_only=True)
    std_error_slo_pat = results_df[results_df['group'] == "p"]["error"].std(numeric_only=True)
    mean_error_slo_norm = results_df[results_df['group'] == "n"]["error"].mean(numeric_only=True)
    std_error_slo_norm = results_df[results_df['group'] == "n"]["error"].std(numeric_only=True)

    num_img = int(len(results_df["error"]) / num_points)
    not_found = (results_df["error"].isna().sum() / (num_img * num_points)) * 100
    num_img_ger_pat = int(len(results_df[results_df['group'] == "g"]["error"]) / num_points)
    not_found_ger_pat = (results_df[results_df['group'] == "g"]["error"].isna().sum() / (
            num_img_ger_pat * num_points)) * 100
    num_img_slo_pat = int(len(results_df[results_df['group'] == "p"]["error"]) / num_points)
    not_found_slo_pat = (results_df[results_df['group'] == "p"]["error"].isna().sum() / (
            num_img_slo_pat * num_points)) * 100
    num_img_slo_norm = int(len(results_df[results_df['group'] == "n"]["error"]) / num_points)
    not_found_slo_norm = (results_df[results_df['group'] == "n"]["error"].isna().sum() / (
            num_img_slo_norm * num_points)) * 100

    data_table = [
        ["All", round(mean_error, 2), round(std_error, 2), round(not_found, 2), num_img],
        ["German\npathology", round(mean_error_ger_pat, 2), round(std_error_ger_pat, 2),
         round(not_found_ger_pat, 2), num_img_ger_pat],
        ["Slovenian\npathology", round(mean_error_slo_pat, 2), round(std_error_slo_pat, 2),
         round(not_found_slo_pat, 2), num_img_slo_pat],
        ["Slovenian\nnormal", round(mean_error_slo_norm, 2), round(std_error_slo_norm, 2),
         round(not_found_slo_norm, 2), num_img_slo_norm],
    ]
    columns = ["Type", "Mean Euclidean\nDistance, mm", "Standard\nDeviation, mm",
               "Not found, %", "Number of\nimages"]

    results_table_path = result_folder_path / f"landmark_errors_{ds_folder_name}.png"
    plot_table(data_table, columns, results_table_path)

    point_name_dict = {"all": "All", "r": "R", "l": "L", "n": "N", "rlc": "RLC", "rnc": "RNC", "lnc": "LNC"}
    graph_folder = result_folder_path / "six_landmarks_comparison"
    graph_folder.mkdir(parents=True, exist_ok=True)

    for key, type_name in type_label.items():
        if key == "all":
            data_for_plot = results_df[["point_id", "error"]].dropna(how='any')
        else:
            data_for_plot = results_df[results_df['group'] == key][["point_id", "error"]].dropna(how='any')
        plot_group_comparison("point_id", "error", point_name_dict, data_for_plot,
                              str(graph_folder), type_name)

    return predictions
