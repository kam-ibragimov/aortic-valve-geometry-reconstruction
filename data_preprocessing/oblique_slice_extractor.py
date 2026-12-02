import os

import numpy as np
import SimpleITK as sitk

from data_preprocessing.text_worker import add_info_logging


def get_oblique_plane_params(r, l, n):
    """
    Computes oblique plane parameters from 3 nadir points R, L, N.

    x_axis = direction L→R (normalized)
    normal = cross(L-R, N-R), normalized, forced to positive Z component
    y_axis = cross(normal, x_axis)

    Returns:
        centroid : np.ndarray, center of R/L/N in world coords (mm)
        x_axis   : np.ndarray, unit vector (in-plane, along L-R)
        y_axis   : np.ndarray, unit vector (in-plane, perpendicular)
        normal   : np.ndarray, unit normal to the plane
    """
    r = np.array(r, dtype=float)
    l = np.array(l, dtype=float)
    n = np.array(n, dtype=float)

    centroid = (r + l + n) / 3.0

    x_axis = l - r
    x_axis = x_axis / np.linalg.norm(x_axis)

    normal = np.cross(l - r, n - r)
    normal = normal / np.linalg.norm(normal)

    # Consistent direction: force positive Z component
    if normal[2] < 0:
        normal = -normal

    y_axis = np.cross(normal, x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis)

    return centroid, x_axis, y_axis, normal


def _build_resampler(centroid, x_axis, y_axis, normal, spacing, size_hw, fill_value, interpolator):
    """
    Creates a configured SimpleITK ResampleImageFilter for an oblique plane.

    The output image has size [W, H, 1], centered at centroid.
    Direction matrix columns: [x_axis | y_axis | normal].
    """
    H, W = size_hw

    # Origin = world coord of voxel [0, 0, 0]
    origin = (np.array(centroid)
              - (W / 2.0) * spacing * x_axis
              - (H / 2.0) * spacing * y_axis)

    # Direction stored row-major: each row is one world axis (X, Y, Z)
    # Columns represent image axes i, j, k → x_axis, y_axis, normal
    direction = [x_axis[0], y_axis[0], normal[0],
                 x_axis[1], y_axis[1], normal[1],
                 x_axis[2], y_axis[2], normal[2]]

    resampler = sitk.ResampleImageFilter()
    resampler.SetSize([W, H, 1])
    resampler.SetOutputSpacing([float(spacing), float(spacing), float(spacing)])
    resampler.SetOutputOrigin(origin.tolist())
    resampler.SetOutputDirection(direction)
    resampler.SetDefaultPixelValue(float(fill_value))
    resampler.SetInterpolator(interpolator)

    return resampler


def _section_canvas_size(mask, centroid, padding=10):
    """
    Size [H, W] in pixels of a square canvas that is guaranteed to hold the section of the mask
    by any plane through centroid: twice the distance from centroid to the farthest corner
    of the bounding box of nonzero voxels, plus padding on each side.
    """
    array = sitk.GetArrayFromImage(mask)  # (z, y, x)
    nonzero_z = np.flatnonzero(array.any(axis=(1, 2)))
    nonzero_y = np.flatnonzero(array.any(axis=(0, 2)))
    nonzero_x = np.flatnonzero(array.any(axis=(0, 1)))
    if len(nonzero_z) == 0:
        return [2 * padding, 2 * padding]

    max_dist = 0.0
    for x in (nonzero_x[0], nonzero_x[-1]):
        for y in (nonzero_y[0], nonzero_y[-1]):
            for z in (nonzero_z[0], nonzero_z[-1]):
                corner = np.array(mask.TransformIndexToPhysicalPoint((int(x), int(y), int(z))))
                max_dist = max(max_dist, float(np.linalg.norm(corner - centroid)))

    half = int(np.ceil(max_dist / mask.GetSpacing()[0])) + padding
    return [2 * half, 2 * half]


def extract_3d_mask_section(mask_3d_path, r, l, n):
    """
    Section of the 3D aortic root mask by the plane of the nadirs R/L/N; this is how the basal ring
    is found: the contour of the section is the ring. The canvas size is computed from the mask itself
    (_section_canvas_size) so that the whole section fits; it does not affect the result.

    The mask is interpolated linearly, not by nearest neighbour: the plane is oblique to the voxel grid,
    and nearest neighbour would give an irregular "staircase" at the boundary. Pixels near the boundary
    get fractional values 0..1, and the 0.5 iso-line follows the mask boundary with sub-pixel accuracy.
    So the result must not be binarized before the contour is extracted (extract_boundary_curve_world,
    binarize=False).
    Returns a float image [W, H, 1] as sitk.Image with the geometry of the plane.
    """
    mask = sitk.ReadImage(str(mask_3d_path))
    centroid, x_axis, y_axis, normal = get_oblique_plane_params(r, l, n)
    size_hw = _section_canvas_size(mask, centroid)
    resampler = _build_resampler(
        centroid, x_axis, y_axis, normal,
        mask.GetSpacing()[0], size_hw, fill_value=0,
        interpolator=sitk.sitkLinear
    )
    return resampler.Execute(sitk.Cast(mask, sitk.sitkFloat32))


def compute_br_plane_offset(br_points, r, l, n, t_threshold=2.5, min_offset_mm=0.3):
    """
    Computes the signed offset of 'BR - closed' points from the oblique plane R/L/N.

    For each BR point computes signed distance: dot(point - centroid, normal).
    Detection uses a t-statistic: |mean| / (std / sqrt(N)) > t_threshold.
    This is robust to annotation noise regardless of the number of points.

    t_threshold=2.5 corresponds roughly to p<0.02 for typical N (10-20 points).
    min_offset_mm guards against flagging noise when std itself is very small.

    Returns the mean signed offset (mm) when systematic, 0.0 otherwise.
    """
    centroid, _, _, normal = get_oblique_plane_params(r, l, n)
    pts = np.array(br_points, dtype=float)
    signed_dists = (pts - centroid) @ normal

    n = len(signed_dists)
    mean_d = float(np.mean(signed_dists))
    std_d = float(np.std(signed_dists))

    if std_d < 1e-6:
        return round(mean_d, 3) if abs(mean_d) > min_offset_mm else 0.0

    t_stat = abs(mean_d) / (std_d / np.sqrt(n))
    if t_stat > t_threshold and abs(mean_d) > min_offset_mm:
        return round(mean_d, 3)
    return 0.0


def correct_br_points_to_plane(br_points, r, l, n):
    """
    Projects 'BR - closed' points onto the R/L/N plane if a systematic offset is detected.

    Returns:
        offset      : detected signed offset in mm (0.0 if no correction needed)
        original    : copy of the original br_points
        corrected   : points shifted by -offset along the plane normal
    """
    offset = compute_br_plane_offset(br_points, r=r, l=l, n=n)
    original = [list(p) for p in br_points]
    if offset == 0.0:
        return offset, original, original
    _, _, _, normal = get_oblique_plane_params(r, l, n)
    corrected = [[p[0] - offset * normal[0],
                  p[1] - offset * normal[1],
                  p[2] - offset * normal[2]] for p in br_points]
    return offset, original, corrected


def process_br_plane_corrections(dict_all_case, result_folder):
    """
    Iterates over all cases, corrects 'BR - closed' points to the R/L/N plane,
    saves per-case offsets to CSV, and logs a summary.

    Modifies dict_all_case in-place:
        - 'BR_org - closed' : original annotation backup
        - 'BR - closed'     : corrected (projected) points
        - 'BR - plane offset': detected offset in mm (0.0 if no correction)

    Safe to re-run: if 'BR_org - closed' already exists, the offset and the correction are computed
    from that original annotation, so a repeated run gives the same result and keeps the original
    and the recorded offset (otherwise they would be overwritten by the already corrected points).

    Returns the modified dict_all_case.
    """
    # Lazy import: not part of the core install (see requirements-full.txt)
    import pandas as pd
    offset_rows = []
    for case_name, points_dict in dict_all_case.items():
        if "BR - closed" not in points_dict:
            continue
        r, l, n = points_dict['R'][0], points_dict['L'][0], points_dict['N'][0]
        # Repeated run: the original markup is already in "BR_org - closed", compute from it
        br_source = points_dict.get("BR_org - closed", points_dict["BR - closed"])
        offset, br_org, br_corrected = correct_br_points_to_plane(br_source, r=r, l=l, n=n)
        dict_all_case[case_name]["BR - plane offset"] = offset
        dict_all_case[case_name]["BR_org - closed"] = br_org
        dict_all_case[case_name]["BR - closed"] = br_corrected
        offset_rows.append({"case": case_name, "BR - plane offset": offset})

    csv_path = os.path.join(result_folder, "br_plane_offset.csv")
    if os.path.exists(csv_path):
        os.remove(csv_path)
    pd.DataFrame(offset_rows).to_csv(csv_path, index=False)

    total = len(offset_rows)
    shifted = sum(1 for row in offset_rows if row["BR - plane offset"] != 0.0)
    if total > 0:
        add_info_logging(
            f"BR plane offset: {shifted}/{total} cases with non-zero offset "
            f"({round(100 * shifted / total, 1)}%)",
            "result_logger"
        )

    return dict_all_case