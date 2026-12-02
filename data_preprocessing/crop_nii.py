import math
import numpy as np
import SimpleITK as sitk

from data_preprocessing.text_worker import add_info_logging


def find_global_size(image_paths, padding=16):
    """
    Finds the common size box for all images.
    :param image_paths: list of image paths in NIfTI format (.nii)
    :param padding: extra voxel margin around the found mask
    :return: [(z_min, z_max), (y_min, y_max), (x_min, x_max)]
    """
    global_size_z, global_size_y, global_size_x = 0, 0, 0

    for image_path in image_paths:
        image = sitk.ReadImage(image_path)
        image_array = sitk.GetArrayFromImage(image)

        nonzero_indices = np.argwhere(image_array > 0)  # coordinates of all nonzero voxels

        if nonzero_indices.size == 0:
            continue  # skip an empty mask

        # Min/max coordinates
        z_min, y_min, x_min = nonzero_indices.min(axis=0)
        z_max, y_max, x_max = nonzero_indices.max(axis=0)

        global_size_z = max(global_size_z, z_max - z_min)
        global_size_y = max(global_size_y, y_max - y_min)
        global_size_x = max(global_size_x, x_max - x_min)

    global_size_z = global_size_z + (2*padding)
    global_size_y = global_size_y + (2*padding)
    global_size_x = global_size_x + (2*padding)

    return [global_size_z, global_size_y, global_size_x]



def _calculate_new_bounds(mask, size):
    """
    Calculates the bounding box for the mask with padding.
    :param mask: NumPy array representing the mask.
    :param padding: Number of voxels to add to the bounding box.
    :return: Boundings in the format [(z_min, z_max), (y_min, y_max), (x_min, x_max)].
    """
    # Find the indices of nonzero voxels in the mask
    nonzero_indices = np.argwhere(mask > 0)

    if nonzero_indices.size == 0:
        add_info_logging("Cannot compute crop bounds: mask is empty (no nonzero voxels).",
                         "work_logger")
        raise ValueError("Cannot compute crop bounds: mask is empty (no nonzero voxels).")

    # Determine the minimum and maximum indices for each axis
    z_min, y_min, x_min = nonzero_indices.min(axis=0)
    z_max, y_max, x_max = nonzero_indices.max(axis=0)
    padding_z_st = (size[0] - (z_max - z_min)) / 2
    padding_z_fin = padding_z_st
    padding_y_st = (size[1] - (y_max - y_min)) / 2
    padding_y_fin = padding_y_st
    padding_x_st = (size[2] - (x_max - x_min)) / 2
    padding_x_fin = padding_x_st
    if math.ceil(padding_z_st) > z_min:
        padding_z_fin = math.floor(padding_z_fin) + math.ceil(padding_z_st) - z_min
        padding_z_st = z_min
    elif math.floor(padding_z_fin) + z_max > mask.shape[0]:
        padding_z_st = math.floor(padding_z_st) + math.ceil(padding_z_fin) - (mask.shape[0]-z_max)
        padding_z_fin = mask.shape[0]-z_max
    if math.ceil(padding_y_st) > y_min:
        padding_y_fin = math.floor(padding_y_fin) + math.ceil(padding_y_st) - y_min
        padding_y_st = y_min
    elif math.floor(padding_y_fin) + y_max > mask.shape[1]:
        padding_y_st = math.floor(padding_y_st) + math.ceil(padding_y_fin) - (mask.shape[1]-y_max)
        padding_y_fin = mask.shape[1]-y_max
    if math.ceil(padding_x_st) > x_min:
        padding_x_fin = math.floor(padding_x_fin) + math.ceil(padding_x_st) - x_min
        padding_x_st = x_min
    elif math.floor(padding_x_fin) + x_max > mask.shape[2]:
        padding_x_st = math.floor(padding_x_st) + math.ceil(padding_x_fin) - (mask.shape[2]-x_max)
        padding_x_fin = mask.shape[2]-x_max

    # Add the margin
    z_min = z_min - math.ceil(padding_z_st)
    y_min = y_min - math.ceil(padding_y_st)
    x_min = x_min - math.ceil(padding_x_st)
    z_max = z_max + math.floor(padding_z_fin)
    y_max = y_max + math.floor(padding_y_fin)
    x_max = x_max + math.floor(padding_x_fin)

    return [(z_min, z_max), (y_min, y_max), (x_min, x_max)]


def _crop_image(mask, image, size):
    """
    Crops the image to the given bounds.
    :param mask: NumPy array of the mask.
    :param image: NumPy array of the image.
    :param size: size of the cropped region [z, y, x].
    :return: the cropped image.
    """
    bounds = _calculate_new_bounds(mask, size)
    z_min, z_max = bounds[0]
    y_min, y_max = bounds[1]
    x_min, x_max = bounds[2]

    cropped = image[z_min:z_max, y_min:y_max, x_min:x_max]

    return cropped, (z_min, y_min, x_min)


def cropped_image(mask_image_path, input_image_path, output_image_path, size):
    mask_image = sitk.ReadImage(mask_image_path)
    mask_array = sitk.GetArrayFromImage(mask_image)

    input_image = sitk.ReadImage(input_image_path)
    input_array = sitk.GetArrayFromImage(input_image)

    # Crop the image and get the offset
    cropped_array_image, start_index = _crop_image(mask_array, input_array, size)

    cropped_image = sitk.GetImageFromArray(cropped_array_image)
    cropped_image.SetSpacing(input_image.GetSpacing())
    cropped_image.SetDirection(input_image.GetDirection())

    old_origin = input_image.GetOrigin()
    spacing = input_image.GetSpacing()

    # Important: array indices are (z, y, x), origin is (x, y, z)
    new_origin = [
        old_origin[0] + start_index[2] * spacing[0],  # x
        old_origin[1] + start_index[1] * spacing[1],  # y
        old_origin[2] + start_index[0] * spacing[2]  # z
    ]

    cropped_image.SetOrigin(new_origin)

    sitk.WriteImage(cropped_image, output_image_path)
