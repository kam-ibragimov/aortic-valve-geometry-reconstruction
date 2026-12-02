"""
Crop statistics: how much of the original image is cut off by cropping to the common size (step crop_images).

Compares the volume (in voxels) of each image in image_nii with its version in image_nii_crop
and saves result/crop_coverage_statistics.csv. Run manually, outside main.py:

    python standalone_scripts/crop_coverage_stats.py [path to data]
"""
import os
import sys
from pathlib import Path

import pandas as pd
import SimpleITK as sitk

# repository root: to import the project packages when the script is run directly
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configurator.local_paths import get_data_path


def crop_coverage_statistics(image_folder, image_crop_folder, result_folder=None, file_ending=".nii.gz"):
    """
    :param image_folder: folder with the original (uncropped) images.
    :param image_crop_folder: folder with the cropped images (same file names).
    :param result_folder: if given, a CSV with per-case data is saved there.
    :param file_ending: image file extension.
    :return: pandas.DataFrame with per-case statistics.
    """
    rows = []
    for file_name in sorted(os.listdir(image_folder)):
        if not file_name.endswith(file_ending):
            continue

        full_path = os.path.join(image_folder, file_name)
        crop_path = os.path.join(image_crop_folder, file_name)
        if not os.path.isfile(crop_path):
            print(f"No cropped file for {file_name}, skipping.")
            continue

        full_size = sitk.ReadImage(full_path).GetSize()  # (x, y, z)
        crop_size = sitk.ReadImage(crop_path).GetSize()

        full_voxels = full_size[0] * full_size[1] * full_size[2]
        crop_voxels = crop_size[0] * crop_size[1] * crop_size[2]

        rows.append({
            "case_name": file_name.split('.')[0],
            "full_size_xyz": full_size,
            "crop_size_xyz": crop_size,
            "full_voxels": full_voxels,
            "crop_voxels": crop_voxels,
            "percent_cropped_unused": 100.0 * (1 - crop_voxels / full_voxels),
        })

    df = pd.DataFrame(rows)
    if df.empty:
        print("No matching cases found.")
        return df

    max_row = df.loc[df["percent_cropped_unused"].idxmax()]
    print(f"Crop coverage over {len(df)} cases: "
          f"average unused = {df['percent_cropped_unused'].mean():.2f}%, "
          f"max unused = {max_row['percent_cropped_unused']:.2f}% (case {max_row['case_name']})")

    if result_folder:
        csv_path = os.path.join(result_folder, "crop_coverage_statistics.csv")
        df.to_csv(csv_path, index=False)
        print(f"Saved: {csv_path}")

    return df


if __name__ == "__main__":
    data_path = get_data_path(sys.argv[1] if len(sys.argv) > 1 else None)
    crop_coverage_statistics(image_folder=os.path.join(data_path, "image_nii"),
                             image_crop_folder=os.path.join(data_path, "image_nii_crop"),
                             result_folder=os.path.join(data_path, "result"))
