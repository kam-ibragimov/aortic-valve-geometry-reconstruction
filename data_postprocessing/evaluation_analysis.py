import numpy as np
from sklearn.metrics import jaccard_score, f1_score
from typing import Literal
from medpy.metric.binary import hd, assd


def _crop_to_union_bbox(a: np.ndarray, b: np.ndarray, margin: int = 2):
    """
    Crops both masks to one common bounding box of nonzero voxels (union of a and b)
    with a margin, without leaving the array bounds. Both arrays are cut by the same slices,
    so the relative position of the masks is preserved. Outside the box both masks are zero, so
    Dice/IoU/HD/ASSD do not change, while the distance transform runs on a small volume.
    """
    union = (a > 0) | (b > 0)
    if not union.any():
        return a, b
    slices = []
    for axis in range(union.ndim):
        other = tuple(i for i in range(union.ndim) if i != axis)
        idx = np.flatnonzero(union.any(axis=other))
        slices.append(slice(max(idx[0] - margin, 0), min(idx[-1] + margin + 1, union.shape[axis])))
    slices = tuple(slices)
    a_crop, b_crop = a[slices], b[slices]
    if (np.count_nonzero(a_crop) != np.count_nonzero(a) or
            np.count_nonzero(b_crop) != np.count_nonzero(b)):
        raise RuntimeError("Bounding-box crop lost foreground voxels")
    return a_crop, b_crop


def evaluate_segmentation(true_mask: np.ndarray, pred_mask: np.ndarray, num_classes: int = 1,
                          average: Literal['macro', 'weighted'] = 'macro'):
    """
    Computes Dice and IoU between masks.

    Parameters:
        true_mask (np.ndarray): ground truth mask (2D or 3D).
        pred_mask (np.ndarray): predicted mask (2D or 3D).
        num_classes (int): number of classes. 1 means binary segmentation.
        average (str): averaging method ('macro' or 'weighted').

    Returns:
        dict: {'Dice': ..., 'IoU': ...}
    """
    metrics = {}

    if num_classes == 1:
        true_mask, pred_mask = _crop_to_union_bbox(true_mask, pred_mask)

        # Same as sklearn f1_score / jaccard_score (pos_label=1, zero_division -> 0.0),
        # but without flattened copies and float arrays of the whole volume
        true_pos = true_mask == 1
        pred_pos = pred_mask == 1
        tp = int(np.count_nonzero(true_pos & pred_pos))
        n_true = int(np.count_nonzero(true_pos))
        n_pred = int(np.count_nonzero(pred_pos))
        del true_pos, pred_pos
        union = n_true + n_pred - tp

        metrics["Dice"] = 2 * tp / (n_true + n_pred) if (n_true + n_pred) > 0 else 0.0
        metrics["IoU"] = tp / union if union > 0 else 0.0

        try:
            # Convert to binary masks
            true_bin = (true_mask > 0).astype(np.bool_)
            pred_bin = (pred_mask > 0).astype(np.bool_)

            if np.count_nonzero(true_bin) == 0 or np.count_nonzero(pred_bin) == 0:
                metrics["HD"] = np.nan
                metrics["ASSD"] = np.nan
            else:
                # HD and ASSD are in voxels, not mm: medpy is called without voxelspacing
                metrics["HD"] = hd(pred_bin, true_bin)
                metrics["ASSD"] = assd(pred_bin, true_bin)
        except Exception as e:
            metrics["HD"] = np.nan
            metrics["ASSD"] = np.nan
    else:
        true_flat = true_mask.flatten()
        pred_flat = pred_mask.flatten()
        dice = f1_score(true_flat, pred_flat, average=average, labels=range(num_classes))
        iou = jaccard_score(true_flat, pred_flat, average=average, labels=range(num_classes))
        metrics["Dice"] = dice
        metrics["IoU"] = iou
        metrics["HD"] = np.nan  # multi-class HD/ASSD is harder to interpret
        metrics["ASSD"] = np.nan

    return metrics
