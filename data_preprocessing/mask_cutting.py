"""Cutting of the aortic root mask by planes through the nadirs and commissures. Shared by the
construction of the GT masks and the consolidation of the predicted masks."""
import numpy as np
import SimpleITK as sitk

MARGIN_MM = 2.0


def _inward_plane(points, inner_point):
    """Plane through three points: a point on the plane and the unit normal towards inner_point.
    None if the points are collinear or inner_point lies in the plane itself."""
    p1, p2, p3 = (np.asarray(p, dtype=float) for p in points)
    normal = np.cross(p2 - p1, p3 - p1)
    length = np.linalg.norm(normal)
    if length < 1e-6:
        return None
    normal = normal / length
    side = float((inner_point - p1) @ normal)
    if abs(side) < 1e-6:
        return None
    return p1, normal * np.sign(side)


def cut_mask_between_planes(mask_image, nadirs, commissures, margin_mm=MARGIN_MM):
    """
    Keeps only the mask voxels between the nadir plane and the commissure plane, each of them
    shifted outwards by margin_mm. The side is set explicitly: the inner side of the nadir plane
    faces the centre of the commissures and vice versa.
    Points are in world coordinates. Returns a (z, y, x) array, or None if the planes
    cannot be built.
    """
    nadirs = np.asarray(nadirs, dtype=float)
    commissures = np.asarray(commissures, dtype=float)
    planes = [_inward_plane(nadirs, commissures.mean(axis=0)),
              _inward_plane(commissures, nadirs.mean(axis=0))]
    if any(plane is None for plane in planes):
        return None

    mask = sitk.GetArrayFromImage(mask_image)
    zyx = np.argwhere(mask > 0)
    direction = np.array(mask_image.GetDirection()).reshape(3, 3)
    world = (zyx[:, ::-1] * np.array(mask_image.GetSpacing())) @ direction.T
    world += np.array(mask_image.GetOrigin())

    keep = np.ones(len(zyx), dtype=bool)
    for point, normal in planes:
        keep &= (world - point) @ normal >= -margin_mm
    outside = zyx[~keep]
    mask[outside[:, 0], outside[:, 1], outside[:, 2]] = 0
    return mask
