import numpy as np
import SimpleITK as sitk
from data_preprocessing.text_worker import add_info_logging
from scipy.interpolate import splprep, splev
from scipy.ndimage import binary_dilation


def _load_image(image_path):
    return sitk.ReadImage(image_path)


def _save_image(image, output_path):
    """Saves the image to a file."""
    sitk.WriteImage(image, output_path)


def _create_sphere_mask(shape, center, radius):
    """
    Creates a sphere at the given point with the given radius.
    :param shape: Mask dimensions (voxels).
    :param center: Center coordinates (voxels).
    :param radius: Sphere radius (in voxels).
    :return: uint8 array (z, y, x), 1 inside the sphere.
    """
    # center is expected as (X, Y, Z) — so we access center[2]=Z, [1]=Y, [0]=X
    z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]  # Z, Y, X
    distance = np.sqrt((z - center[2]) ** 2 + (y - center[1]) ** 2 + (x - center[0]) ** 2)
    sphere = distance <= radius
    return sphere.astype(np.uint8)


def _world_to_voxel(coord, image):
    """
    Converts physical coordinates (world) to voxel indices.
    :param coord: Coordinates in physical units (millimeters).
    :param image: SimpleITK image object.
    :return: Coordinates in voxel indices.
    """
    origin = np.array(image.GetOrigin())  # origin
    spacing = np.array(image.GetSpacing())  # voxel size
    direction = np.array(image.GetDirection()).reshape(3, 3)  # orientation

    coord = np.array(coord).reshape(-1)  # ensure shape (3,)
    # Transform
    voxel_coord = np.linalg.inv(direction).dot(np.array(coord) - origin) / spacing
    return np.round(voxel_coord).astype(int)


def process_mask_curve_lines(image_path, dict_case, output_path, radius, keys_to_need=None, step_vox=0.5):
    """
    Creates a mask with multiple curves, where each curve has its own mask value.

    :param image_path: path to the original .nii file
    :param dict_case: dictionary with point coordinates (in world coordinates)
    :param output_path: path to save the mask
    :param radius: tube radius (in pixels)
    :param keys_to_need: dictionary { 'RGH':1, 'LGH':2, ... }
    :param step_vox: step along the curve (in pixels)
    """
    # --- load the image ---
    image = _load_image(image_path)
    shape = image.GetSize()  # (x, y, z)
    mask = np.zeros(shape[::-1], dtype=np.uint8)  # (z, y, x)

    # --- structuring element for thickening ---
    rad = int(np.ceil(radius))
    zz, yy, xx = np.ogrid[-rad:rad + 1, -rad:rad + 1, -rad:rad + 1]
    struct = xx ** 2 + yy ** 2 + zz ** 2 <= radius ** 2

    # --- loop over the curves ---
    for key, point_list in dict_case.items():
        if not keys_to_need or key not in keys_to_need:
            continue
        if len(point_list) < 2:
            continue

        label_value = keys_to_need[key]  # value written to the mask

        # --- points to voxels ---
        vox_points = np.array([_world_to_voxel(p, image) for p in point_list])
        if vox_points.shape[0] < 2:
            continue

        # --- spline ---
        try:
            tck, _ = splprep(vox_points.T, s=0)
        except Exception as e:
            add_info_logging(f"Spline error for {key}: {e}", "work_logger")
            continue

        # --- curve length and number of points ---
        u_vals = np.linspace(0, 1, 100)
        pts = np.array(splev(u_vals, tck)).T
        dists = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        total_len = np.sum(dists)

        n_points = max(2, int(total_len / step_vox))
        u_new = np.linspace(0, 1, n_points)
        interp_points = np.array(splev(u_new, tck)).T

        # --- temporary mask of one curve ---
        curve_mask = np.zeros_like(mask, dtype=bool)

        # --- draw a thin line ---
        for p in interp_points:
            x, y, z = np.round(p).astype(int)
            if (0 <= x < shape[0]) and (0 <= y < shape[1]) and (0 <= z < shape[2]):
                curve_mask[z, y, x] = True

        # --- thicken to a tube ---
        curve_mask = binary_dilation(curve_mask, structure=struct)

        # --- write to the final mask ---
        mask[curve_mask] = label_value

    mask_image = sitk.GetImageFromArray(mask)
    mask_image.CopyInformation(image)
    _save_image(mask_image, output_path)


def process_markers(image_path, dict_case, output_path, radius, keys_to_need=None):
    """
    Processes one pair (image and coordinate table).
    Creates a mask and saves it.
    """
    image = _load_image(image_path)
    shape = image.GetSize()

    # Create an empty mask
    mask = np.zeros(shape[::-1], dtype=np.uint8)  # reversed order: Z, Y, X

    for key, coord in dict_case.items():
        if key not in keys_to_need:
            continue
        voxel_coord = _world_to_voxel(coord, image)

        # Check for out-of-bounds
        if not all(0 <= voxel_coord[d] < shape[d] for d in range(3)):
            add_info_logging(f"Point {coord} (voxel coordinates {voxel_coord}) is outside the image volume.",
                             "work_logger")
            continue

        # Create a sphere and add it to the mask
        sphere = _create_sphere_mask(mask.shape, voxel_coord, radius)
        # Fill the mask with a unique value
        mask[sphere > 0] = keys_to_need[key]

    # Convert the mask to a SimpleITK image
    mask_image = sitk.GetImageFromArray(mask)
    mask_image.SetSpacing(image.GetSpacing())
    mask_image.SetOrigin(image.GetOrigin())
    mask_image.SetDirection(image.GetDirection())

    # Save the mask
    _save_image(mask_image, output_path)
