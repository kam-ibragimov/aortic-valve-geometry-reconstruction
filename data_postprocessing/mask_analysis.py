import os
import numpy as np
import SimpleITK as sitk
from data_preprocessing.text_worker import add_info_logging
from scipy.ndimage import label


def extract_boundary_curve_world(mask_array, mask_sitk, binarize=True):
    """
    Extracts a face-connected closed boundary contour from an oblique 2D mask
    stored as a single-slice 3D nii.gz (one dimension == 1, any axis).
    binarize=True: a label mask, foreground is everything > 0.
    binarize=False: a mask resampled with linear interpolation (values 0..1); the 0.5 iso-line
    is taken directly, which keeps the sub-pixel position of the boundary.
    Returns np.ndarray of shape (N, 3) in world coordinates (mm).
    """
    from skimage.measure import find_contours

    origin = np.array(mask_sitk.GetOrigin())
    spacing = np.array(mask_sitk.GetSpacing())
    direction = np.array(mask_sitk.GetDirection()).reshape(3, 3)

    # numpy axes are (Z, Y, X) in ITK terms: numpy axis k → ITK axis (2-k)
    # Find which numpy axis has size 1 (the plane normal axis)
    thin_numpy = int(np.argmin(mask_array.shape))
    plane_numpy = [i for i in range(3) if i != thin_numpy]

    slice_2d = np.squeeze(mask_array, axis=thin_numpy)
    slice_2d = (slice_2d > 0).astype(np.uint8) if binarize else slice_2d.astype(float)
    contours = find_contours(slice_2d, level=0.5)
    if not contours:
        return np.empty((0, 3))

    contour = max(contours, key=len)
    coords = np.array(contour)  # (N, 2): [row, col] in the 2D slice

    # Map (row, col) back to 3D ITK pixel indices.
    # After squeezing thin_numpy, the 2D axes are plane_numpy in ascending order:
    #   2D axis 0 (row) → numpy axis plane_numpy[0] → ITK axis (2 - plane_numpy[0])
    #   2D axis 1 (col) → numpy axis plane_numpy[1] → ITK axis (2 - plane_numpy[1])
    idx_3d = np.zeros((len(coords), 3))
    idx_3d[:, 2 - plane_numpy[0]] = coords[:, 0]  # row
    idx_3d[:, 2 - plane_numpy[1]] = coords[:, 1]  # col
    # thin ITK axis index stays 0

    world_points = (idx_3d * spacing) @ direction.T + origin
    return world_points


def keep_largest_component(mask_path):
    """
    Keeps only the largest connected foreground component of the mask (all labels > 0 together),
    zeroes the other components and overwrites the file. 26-connectivity, as in nnU-Net
    (remove_all_but_largest_component). Components are searched inside the foreground bounding box:
    the result is the same, but no label array of the whole volume is needed (tens of GB on large CTs).
    Returns the number of removed voxels.
    Used both in training (models/controller_nnUnet.py) and in aortic-seg-infer,
    so it lives in the core package, not next to nnU-Net.
    """
    image = sitk.ReadImage(str(mask_path))
    seg = sitk.GetArrayFromImage(image)
    foreground = seg > 0
    if not foreground.any():
        return 0

    slices = []
    for axis in range(foreground.ndim):
        other = tuple(i for i in range(foreground.ndim) if i != axis)
        idx = np.flatnonzero(foreground.any(axis=other))
        slices.append(slice(idx[0], idx[-1] + 1))
    slices = tuple(slices)

    labeled, num = label(foreground[slices], structure=np.ones((3,) * foreground.ndim, dtype=bool))
    if num <= 1:
        return 0
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    remove = (labeled != 0) & (labeled != np.argmax(sizes))
    removed = int(np.count_nonzero(remove))

    seg_crop = seg[slices]
    seg_crop[remove] = 0

    new_image = sitk.GetImageFromArray(seg)
    new_image.CopyInformation(image)
    sitk.WriteImage(new_image, str(mask_path), useCompression=True)
    return removed


def mask_comparison(data_path, type_mask, folder_name, pred_folder_name=None):
    # pred_folder_name: prediction folder in nnUNet_test if it differs from folder_name
    # Lazy import: not part of the core install (see requirements-full.txt)
    import nibabel as nib
    from data_postprocessing.evaluation_analysis import  evaluate_segmentation
    nnUNet_folder = os.path.join(data_path, "nnUNet_folder")
    result_mask_folder = os.path.join(nnUNet_folder, "nnUNet_test", pred_folder_name or folder_name)
    original_mask_folder = os.path.join(nnUNet_folder, "original_mask", folder_name)

    per_case_data = []

    for case in os.listdir(result_mask_folder):
        if not case.endswith(".nii.gz"):
            continue
        case_name = case[:-7]
        first_char = case_name[0]

        result_mask_path = os.path.join(result_mask_folder, case)
        original_mask_path = os.path.join(original_mask_folder, f"{case_name}.nii.gz")

        if not os.path.exists(original_mask_path):
            add_info_logging(f"Missing {case_name} - no original mask", "work_logger")
            continue

        result_nii = nib.load(result_mask_path)
        original_nii = nib.load(original_mask_path)
        # Metrics are computed on voxel indices, so the geometry of the two files must match
        if not np.allclose(result_nii.affine, original_nii.affine, atol=1e-3):
            add_info_logging(f"Affine mismatch for the case: {case_name}", "work_logger")

        # uint8 instead of get_fdata() (float64): the masks are binary, same values, 8 times less memory
        result_mask = np.asanyarray(result_nii.dataobj).astype(np.uint8)
        mask_img = np.asanyarray(original_nii.dataobj).astype(np.uint8)

        if result_mask.shape != mask_img.shape:
            add_info_logging(f"The dimensions do not match for the case: {case_name}", "work_logger")
            add_info_logging(f"result_mask shape:  {result_mask.shape}", "work_logger")
            add_info_logging(f"original_mask shape:{mask_img.shape}", "work_logger")
            continue  # skip

        try:
            metrics = evaluate_segmentation(mask_img, result_mask)
            # Save per case
            metrics["case"] = case_name
            metrics["group"] = first_char
            per_case_data.append(metrics)
        except Exception as e:
            add_info_logging(f"Error while comparing {case_name}: {str(e)}", "work_logger")

    return per_case_data


class LandmarkCentersCalculator:

    @staticmethod
    def _compute_center_of_mass(binary_mask, spacing, origin, direction):
        # Function to compute center of mass in world coordinates
        # Voxels are weighted by their values: probabilities for npz, ones for a binary mask
        indices = np.argwhere(binary_mask)  # Get voxel indices of the mask
        if len(indices) == 0:
            return None  # No center of mass if mask is empty

        # Compute the mean position in voxel space
        weights = np.asarray(binary_mask, dtype=np.float64)[tuple(indices.T)]
        center_voxel = np.average(indices, axis=0, weights=weights)[::-1]  # (Z, Y, X) -> (X, Y, Z)

        # Convert to world coordinates using the corrected direction matrix
        center_world = np.dot(direction, center_voxel * spacing) + origin
        return center_world

    def extract_landmarks_com_nii(self, mask_nii):
        mask_image = sitk.ReadImage(mask_nii)
        mask_array = sitk.GetArrayFromImage(mask_image)  # Convert to NumPy array

        # Get image metadata
        spacing = np.array(mask_image.GetSpacing())  # (x, y, z) voxel size
        origin = np.array(mask_image.GetOrigin())  # World coordinate of (0,0,0)
        direction = np.array(mask_image.GetDirection()).reshape(3, 3)  # Reshape to 3x3 matrix

        # Find unique labels (excluding background 0)
        labels = np.unique(mask_array)
        labels = labels[labels != 0]  # Remove background if label 0 exists

        # Compute center of mass for each label
        centers_of_mass = {}
        for label in labels:
            binary_mask = (mask_array == label)  # Create binary mask for current label
            center_world = self._compute_center_of_mass(binary_mask, spacing, origin, direction)
            if center_world is not None:
                centers_of_mass[label] = center_world

        return centers_of_mass

    def extract_landmarks_com_npz(self, mask_nii, mask_npz):
        # Get image metadata
        mask_image = sitk.ReadImage(mask_nii)
        spacing = np.array(mask_image.GetSpacing())  # (x, y, z) voxel size
        origin = np.array(mask_image.GetOrigin())  # World coordinate of (0,0,0)
        direction = np.array(mask_image.GetDirection()).reshape(3, 3)  # Reshape to 3x3 matrix

        # Unpack the npz once: every access to prob_map_all["probabilities"] reads the whole array again
        probabilities = np.load(mask_npz)["probabilities"]
        labels = len(probabilities)

        # Compute center of mass for each label
        centers_of_mass = {}
        for label in range(1, labels):
            binary_mask = probabilities[label]  # Create binary mask for current label
            binary_mask[binary_mask < np.max(binary_mask)*0.2] = 0
            center_world = self._compute_center_of_mass(binary_mask, spacing, origin, direction)
            if center_world is not None:
                centers_of_mass[label] = center_world

        return centers_of_mass
