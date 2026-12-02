"""Four square CT views of the aortic valve for each test case, positioned by the structures
found by the networks (the *_pred points in dict_all_case.json):

1. short axis: section parallel to the basal ring plane (plane of the nadirs R/L/N), shifted along
   the valve axis towards the commissures; N at the bottom, L on the left, R on the right;
2-4. long axis, one per nadir R, L, N: section perpendicular to the basal ring plane through the
   valve axis and the nadir; basal ring plane horizontal at the bottom, the nadir on the left.

The valve axis passes through the centre of the nadirs perpendicular to the basal ring plane and
points towards the commissures. All 4 views of a case share one square frame size (in mm) fitted to the
aortic root (predicted root mask + points, see fit_frames); every picture has IMAGE_SIZE_PX x IMAGE_SIZE_PX pixels, so the pixel size differs between cases.

Run: run.bat, or python standalone_scripts/valve_views_generator/main.py [path to data/]
"""
import os
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from configurator.local_paths import get_data_path
from data_preprocessing.csv_worker import read_csv
from data_preprocessing.oblique_slice_extractor import _build_resampler
from data_preprocessing.text_worker import json_reader, json_save

# ---------------------------------------------------------------- settings
IMAGE_FOLDER = "image_nii"               # folder in data/ with the CT images; "image_nii_crop" = cropped
OUTPUT_FOLDER = os.path.join("result", "valve_views")  # in data/
CASES = None                             # None = all test cases; or a list, e.g. ["g11", "n5"]

SHORT_AXIS_OFFSET_MM = 10.0              # shift of the short-axis section from the basal ring plane
IMAGE_SIZE_PX = 800                      # side of every picture in pixels
MARGIN_BOTTOM = 0.22                     # part of the frame height below the basal ring plane
MARGIN_TOP = 0.10                        # part of the frame height above the commissures / root mask
MARGIN_SIDE = 0.10                       # part of the frame width kept free on each side of the root
MASK_FOLDER = os.path.join("nnUNet_folder", "nnUNet_test", "Dataset421_AortaSegment_consolidated")  # in data/
MASK_SAMPLE_MM = 0.4                     # pixel of the mask sections used to fit the frame
MASK_SEARCH_MM = 160.0                   # side of the area searched for the root mask in each section

# brightness window: "auto" = from the blood of each case (contrast differs a lot between cases,
# blood median ~230..1000 HU): the blood median gets the brightness BLOOD_GRAY_LEVEL;
# "fixed" = WINDOW_LEVEL / WINDOW_WIDTH for all cases
WINDOW_MODE = "auto"
WINDOW_LOW_HU = -150                     # auto: HU shown as black
BLOOD_GRAY_LEVEL = 0.72                  # auto: brightness of the blood median, 0 = black, 1 = white
BLOOD_SAMPLE_RADIUS_MM = 2.0             # auto: radius of the blood samples on the valve axis
WINDOW_LEVEL = 300                       # fixed: HU
WINDOW_WIDTH = 900                       # fixed: HU
INTERPOLATOR = sitk.sitkBSpline
FILL_HU = -1024                          # value outside the CT image
DPI = 600

NADIRS = ("R", "L", "N")
COMMISSURES = ("RLC", "RNC", "LNC")
# ----------------------------------------------------------------


def _unit(vector):
    return vector / np.linalg.norm(vector)


def _point(case_data, key):
    """Predicted point as np.array [x, y, z] (mm); None if absent. *_pred is stored as [x, y, z],
    sometimes wrapped as [[x, y, z]]."""
    value = case_data.get(f"{key}_pred")
    if value is None:
        return None
    return np.asarray(value, dtype=float).reshape(-1)[:3]


def valve_geometry(points):
    """Centre of the nadirs, unit normal of the basal ring plane pointing towards the commissures,
    and the height of the highest commissure above the plane (mm)."""
    r, l, n = (points[k] for k in NADIRS)
    centre = (r + l + n) / 3.0
    normal = _unit(np.cross(l - r, n - r))
    commissures = np.array([points[k] for k in COMMISSURES])
    if np.dot(commissures.mean(axis=0) - centre, normal) < 0:
        normal = -normal
    comm_height = float(np.max((commissures - centre) @ normal))
    return centre, normal, comm_height


def _in_plane(vector, normal):
    """Projection of a vector onto the basal ring plane."""
    return vector - np.dot(vector, normal) * normal


def view_axes(points, centre, normal):
    """For each view: (frame centre offset along the axis, right, up) with unit right/up vectors."""
    views = {}

    # short axis: N down, R to the right (L then ends up on the left)
    up = -_unit(_in_plane(points["N"] - centre, normal))
    right = _unit(np.cross(normal, up))
    if np.dot(points["R"] - centre, right) < 0:
        right = -right
    views["short_axis"] = ("short", right, up)

    # long axis: the nadir on the left, the valve axis up
    for key in NADIRS:
        to_nadir = _unit(_in_plane(points[key] - centre, normal))
        views[f"long_axis_{key}"] = ("long", -to_nadir, normal)
    return views


def mask_section_extent(mask, anchor, right, up):
    """Bounding box (x_min, x_max, y_min, y_max) in mm of the root mask in the plane through anchor
    spanned by right/up; x along right, y along up, relative to anchor. None if the section is empty."""
    count = int(round(MASK_SEARCH_MM / MASK_SAMPLE_MM))
    down = -up
    resampler = _build_resampler(anchor, right, down, np.cross(right, down), MASK_SAMPLE_MM,
                                 (count, count), 0, sitk.sitkLinear)
    section = sitk.GetArrayFromImage(resampler.Execute(mask))[0] > 0.5   # (H, W), row 0 = up
    rows, cols = np.nonzero(section)
    if rows.size == 0:
        return None
    x = (cols - count / 2.0) * MASK_SAMPLE_MM
    y = -(rows - count / 2.0) * MASK_SAMPLE_MM
    return float(x.min()), float(x.max()), float(y.min()), float(y.max())


def fit_frames(points, centre, normal, comm_height, views, mask):
    """Common side S (mm) of the 4 square frames and the centre point of each frame.

    Long axis: the basal ring plane lies MARGIN_BOTTOM * S above the bottom edge in all 3 views (same
    level), MARGIN_TOP * S is left above the highest of the commissures and the root mask; horizontally
    the frame is centred on the root (mask + nadirs + commissures) with MARGIN_SIDE * S on each side.
    Short axis: the frame is centred on the root section with MARGIN_SIDE * S on each side."""
    structures = np.array([points[k] for k in NADIRS + COMMISSURES]) - centre
    top = comm_height
    size = 0.0
    spans = {}
    for name, (kind, right, up) in views.items():
        anchor = centre + SHORT_AXIS_OFFSET_MM * normal if kind == "short" else centre
        extent = mask_section_extent(mask, anchor, right, up) if mask is not None else None
        if kind == "long":
            xs = list(structures @ right)
            if extent is not None:
                xs += [extent[0], extent[1]]
                top = max(top, extent[3])
            spans[name] = (anchor, min(xs), max(xs), None, None)
            size = max(size, (max(xs) - min(xs)) / (1.0 - 2.0 * MARGIN_SIDE))
        else:
            if extent is None:   # no mask: the nadirs projected onto the section
                nadirs = np.array([points[k] for k in NADIRS]) - anchor
                extent = (float(np.min(nadirs @ right)), float(np.max(nadirs @ right)),
                          float(np.min(nadirs @ up)), float(np.max(nadirs @ up)))
            spans[name] = (anchor,) + tuple(extent)
            size = max(size, max(extent[1] - extent[0], extent[3] - extent[2]) / (1.0 - 2.0 * MARGIN_SIDE))
    size = max(size, top / (1.0 - MARGIN_BOTTOM - MARGIN_TOP))

    centres = {}
    for name, (kind, right, up) in views.items():
        anchor, x_min, x_max, y_min, y_max = spans[name]
        x_centre = (x_min + x_max) / 2.0
        if kind == "long":
            y_centre = (0.5 - MARGIN_BOTTOM) * size
        else:
            y_centre = (y_min + y_max) / 2.0
        centres[name] = anchor + x_centre * right + y_centre * up
    return size, centres, top


def _frame_inside_image(image, origin_centre, right, up, size):
    """True if the 4 corners of the frame lie inside the physical extent of the image."""
    corner_index = np.array(image.GetSize()) - 1
    for dx in (-0.5, 0.5):
        for dy in (-0.5, 0.5):
            corner = origin_centre + dx * size * right + dy * size * up
            index = image.TransformPhysicalPointToContinuousIndex(corner.tolist())
            if np.any(np.array(index) < 0) or np.any(np.array(index) > corner_index):
                return False
    return True


def crop_to_frames(image, centres, views, size, padding_mm=5.0):
    """Part of the image that holds all frames (+ padding): resampling the full image with B-spline
    interpolation is slow. The voxels are not changed, so the result is the same."""
    corners = [centres[name] + dx * size * right + dy * size * up
               for name, (_, right, up) in views.items()
               for dx in (-0.5, 0.5) for dy in (-0.5, 0.5)]
    padding = padding_mm / np.array(image.GetSpacing())
    indices = np.array([image.TransformPhysicalPointToContinuousIndex(c.tolist()) for c in corners])
    low = np.maximum(np.floor(indices.min(axis=0) - padding), 0).astype(int)
    high = np.minimum(np.ceil(indices.max(axis=0) + padding), np.array(image.GetSize()) - 1).astype(int)
    if np.any(high < low):
        return image
    return sitk.RegionOfInterest(image, (high - low + 1).tolist(), low.tolist())


def blood_median_hu(image, centre, normal, comm_height):
    """Median HU of the blood on the valve axis away from the leaflets: in the outflow tract
    5 mm below the basal ring plane and at the level of the highest commissure."""
    array = sitk.GetArrayFromImage(image)   # (z, y, x)
    spacing = np.array(image.GetSpacing())
    radius = np.ceil(BLOOD_SAMPLE_RADIUS_MM / spacing).astype(int)
    samples = []
    for point in (centre - 5.0 * normal, centre + comm_height * normal):
        x, y, z = image.TransformPhysicalPointToIndex(point.tolist())
        block = array[max(z - radius[2], 0):z + radius[2] + 1,
                      max(y - radius[1], 0):y + radius[1] + 1,
                      max(x - radius[0], 0):x + radius[0] + 1]
        samples.append(block.ravel())
    values = np.concatenate(samples)
    return float(np.median(values)) if values.size else None


def window_bounds(image, centre, normal, comm_height):
    """(low, high) HU mapped to black and white."""
    if WINDOW_MODE == "auto":
        blood = blood_median_hu(image, centre, normal, comm_height)
        if blood is not None:
            return WINDOW_LOW_HU, WINDOW_LOW_HU + (blood - WINDOW_LOW_HU) / BLOOD_GRAY_LEVEL
    return WINDOW_LEVEL - WINDOW_WIDTH / 2.0, WINDOW_LEVEL + WINDOW_WIDTH / 2.0


def render_view(image, centre_point, right, up, size, window):
    """Resamples the square frame of side size (mm) and returns it as a uint8 array, top row = up."""
    pixel = size / IMAGE_SIZE_PX
    # image index j grows downwards in the picture, so the j axis points along -up
    down = -up
    resampler = _build_resampler(centre_point, right, down, np.cross(right, down), pixel,
                                 (IMAGE_SIZE_PX, IMAGE_SIZE_PX), FILL_HU, INTERPOLATOR)
    section = sitk.GetArrayFromImage(resampler.Execute(image))[0]   # (H, W)
    low, high = window
    scaled = np.clip((section - low) / (high - low), 0.0, 1.0) * 255.0
    return np.round(scaled).astype(np.uint8)


def process_case(case_name, case_data, image_path, mask_path, output_folder):
    """Returns a list of messages (empty if everything went fine)."""
    points = {k: _point(case_data, k) for k in NADIRS + COMMISSURES}
    missing = [f"{k}_pred" for k, v in points.items() if v is None]
    if missing:
        return [f"{case_name}: no {', '.join(missing)} in dict_all_case.json, skipped"]
    if not os.path.exists(image_path):
        return [f"{case_name}: image not found: {image_path}, skipped"]

    centre, normal, comm_height = valve_geometry(points)
    if comm_height <= 0:
        return [f"{case_name}: commissures do not lie above the basal ring plane, skipped"]

    messages = []
    views = view_axes(points, centre, normal)
    if os.path.exists(mask_path):
        mask = sitk.Cast(sitk.ReadImage(mask_path), sitk.sitkFloat32)
    else:
        mask = None
        messages.append(f"{case_name}: root mask not found ({mask_path}), the frame is fitted to the points only")
    size, centres, top = fit_frames(points, centre, normal, comm_height, views, mask)
    image = sitk.Cast(sitk.ReadImage(image_path), sitk.sitkFloat32)

    if np.dot(points["L"] - centre, views["short_axis"][1]) > 0:
        messages.append(f"{case_name}: in the short-axis view L is not on the left")

    window = window_bounds(image, centre, normal, comm_height)
    full_image = image
    image = crop_to_frames(image, centres, views, size)
    case_folder = os.path.join(output_folder, case_name)
    os.makedirs(case_folder, exist_ok=True)
    for name, (kind, right, up) in views.items():
        centre_point = centres[name]
        if not _frame_inside_image(full_image, centre_point, right, up, size):
            messages.append(f"{case_name}: {name} frame goes beyond the image ({IMAGE_FOLDER}); "
                            f"the part outside is filled with {FILL_HU} HU")
        picture = render_view(image, centre_point, right, up, size, window)
        picture_path = os.path.join(case_folder, f"{name}.png")
        try:
            Image.fromarray(picture, mode="L").save(picture_path, dpi=(DPI, DPI))
        except OSError as error:   # e.g. the file is open in a viewer
            messages.append(f"{case_name}: could not write {picture_path}: {error}")

    json_save({"frame_size_mm": size,
               "pixel_size_mm": size / IMAGE_SIZE_PX,
               "commissure_height_mm": comm_height,
               "top_above_basal_ring_mm": top,
               "window_hu": list(window),
               "image": image_path},
              os.path.join(case_folder, "frame_info.json"))
    return messages


def main(data_path):
    dict_all_case = json_reader(os.path.join(data_path, "dict_all_case.json"))
    if CASES is None:
        split = read_csv(os.path.join(data_path, "result"), "train_test_lists.csv")
        cases = split.loc[split["type_series"] == "test", "used_case_name"].tolist()
    else:
        cases = list(CASES)
    output_folder = os.path.join(data_path, OUTPUT_FOLDER)

    all_messages = []
    for number, case_name in enumerate(cases, start=1):
        print(f"[{number}/{len(cases)}] {case_name}")
        if case_name not in dict_all_case:
            all_messages.append(f"{case_name}: not in dict_all_case.json, skipped")
            continue
        image_path = os.path.join(data_path, IMAGE_FOLDER, f"{case_name}.nii.gz")
        mask_path = os.path.join(data_path, MASK_FOLDER, f"{case_name}.nii.gz")
        all_messages += process_case(case_name, dict_all_case[case_name], image_path, mask_path, output_folder)

    print(f"\nDone: {output_folder}")
    if all_messages:
        print("Messages:")
        for message in all_messages:
            print("  " + message)


if __name__ == "__main__":
    main(get_data_path(sys.argv[1] if len(sys.argv) > 1 else None))
