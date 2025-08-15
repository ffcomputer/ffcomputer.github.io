import numpy as np
import cv2
import torch
from util.version_util import get_np_float


def undistort(pts, intrinsic, dist_coeffs, is_fisheye):
    pts = np.array(pts).reshape((-1, 1, 2)).astype(get_np_float())
    if is_fisheye:
        dist_coeffs = dist_coeffs[:, :4]
        undistorted_pts = cv2.fisheye.undistortPoints(
            pts, intrinsic, dist_coeffs, P=intrinsic
        )
    else:
        undistorted_pts = cv2.undistortPoints(pts, intrinsic, dist_coeffs, P=intrinsic)

    return np.squeeze(undistorted_pts)


def distort(pts, intrinsic, dist_coeffs, is_fisheye):
    pts = np.array(pts).reshape((-1, 1, 2)).astype(get_np_float())
    rtemp = ttemp = np.array([0, 0, 0], dtype='float32')
    # normalize the undistorted pts
    pts[:, :, 0] = (pts[:, :, 0] - intrinsic[0, 2]) / intrinsic[0, 0]
    pts[:, :, 1] = (pts[:, :, 1] - intrinsic[1, 2]) / intrinsic[1, 1]
    pts_3d = cv2.convertPointsToHomogeneous(pts)
    if is_fisheye:
        dist_coeffs = dist_coeffs[:, :4]
        distorted_pts, _ = cv2.fisheye.projectPoints(pts_3d, rtemp, ttemp, intrinsic, dist_coeffs)
    else:
        distorted_pts, _ = cv2.projectPoints(pts_3d, rtemp, ttemp, intrinsic, dist_coeffs)
    return np.squeeze(distorted_pts)


def project_bev_to_image(bev_grid, intrinsic, extrinsic, dist_coeffs, height, width, is_fisheye, is_grid=True):
    if is_grid:
        bev_shape = bev_grid.shape[:3]
        bev_pts = bev_grid.transpose((3, 0, 1, 2)).reshape(4, -1)
        undistorted_cam_pts = np.dot(intrinsic, np.dot(extrinsic, bev_pts)[:3])
    else:
        undistorted_cam_pts = np.dot(intrinsic, np.dot(extrinsic, bev_grid)[:3])

    scale = undistorted_cam_pts[2, :]
    depth_valid = scale > 0
    undistorted_cam_pts = np.array([undistorted_cam_pts[0] / scale, undistorted_cam_pts[1] / scale])
    undistorted_cam_pts = undistorted_cam_pts.transpose()

    distorted_cam_pts = distort(undistorted_cam_pts, intrinsic, dist_coeffs, is_fisheye)
    distorted_x_valid = (0 < distorted_cam_pts[:, 0]) * (distorted_cam_pts[:, 0] < width)
    distorted_y_valid = (0 < distorted_cam_pts[:, 1]) * (distorted_cam_pts[:, 1] < height)
    distorted_valid = distorted_x_valid * distorted_y_valid

    if is_fisheye:
        valid = distorted_valid * depth_valid
    else:
        heights = np.arange(height)
        pts_left = np.vstack((np.zeros_like(heights), heights)).T
        pts_right = np.vstack((np.ones_like(heights) * width, heights)).T

        widths = np.arange(width)
        pts_top = np.vstack((widths, np.zeros_like(widths))).T
        pts_bottom = np.vstack((widths, np.ones_like(widths) * height)).T

        undistorted_pts = undistort(np.vstack([pts_left, pts_right, pts_top, pts_bottom]), intrinsic, dist_coeffs,
                                    is_fisheye)
        undistorted_left = undistorted_pts[:, 0].min()
        undistorted_right = undistorted_pts[:, 0].max()
        undistorted_top = undistorted_pts[:, 1].min()
        undistorted_bottom = undistorted_pts[:, 1].max()
        undistorted_valid = (undistorted_left < undistorted_cam_pts[:, 0]) * \
                            (undistorted_cam_pts[:, 0] < undistorted_right) * \
                            (undistorted_top < undistorted_cam_pts[:, 1]) * \
                            (undistorted_cam_pts[:, 1] < undistorted_bottom)
        valid = distorted_valid * depth_valid * undistorted_valid

    if is_grid:
        valid = valid.reshape(bev_shape[0], bev_shape[1], bev_shape[2]).astype(int)
        distorted_cam_pts = distorted_cam_pts.reshape(bev_shape[0], bev_shape[1], bev_shape[2], -1)
        return distorted_cam_pts, valid
    else:
        return distorted_cam_pts, valid


def perspective(coords, intrinsic, extrinsic, dist_coeffs, height, width, is_fisheye):
    intrinsic = intrinsic.numpy()
    extrinsic = extrinsic.numpy()
    dist_coeffs = dist_coeffs.numpy()
    cam_pts = np.dot(intrinsic, np.dot(extrinsic, coords)[:3])
    scale = cam_pts[2, :]
    depth_valid = scale > 0

    cam_pts = np.array([cam_pts[0] / scale, cam_pts[1] / scale])
    cam_pts = cam_pts.transpose()
    dist_cam_pts = distort(cam_pts, intrinsic, dist_coeffs, is_fisheye)
    distorted_x_valid = (0 < dist_cam_pts[:, 0]) * (dist_cam_pts[:, 0] < width)
    distorted_y_valid = (0 < dist_cam_pts[:, 1]) * (dist_cam_pts[:, 1] < height)
    distorted_valid = distorted_x_valid * distorted_y_valid
    if is_fisheye:
        valid = depth_valid * distorted_valid
    else:
        pts_left = np.arange(height)
        pts_left = np.vstack((np.zeros_like(pts_left), pts_left)).T
        undistorted_pts_left = undistort(pts_left, intrinsic, dist_coeffs, is_fisheye)
        undistorted_min = undistorted_pts_left[:, 0].min()

        pts_right = np.arange(height)
        pts_right = np.vstack((np.ones_like(pts_right) * width, pts_right)).T
        undistorted_pts_right = undistort(pts_right, intrinsic, dist_coeffs, is_fisheye)
        undistorted_max = undistorted_pts_right[:, 0].max()

        undistorted_valid = (undistorted_min < cam_pts[:, 0]) * \
                            (cam_pts[:, 0] < undistorted_max)
        valid = distorted_valid * depth_valid * undistorted_valid
    return dist_cam_pts[valid].astype(np.float32)


def distort_points_fisheye(points, intrinsic, dist_coeffs):
    k1 = dist_coeffs[..., 0:1]
    k2 = dist_coeffs[..., 1:2]
    k3 = dist_coeffs[..., 2:3]
    k4 = dist_coeffs[..., 3:4]

    fx, fy = intrinsic[..., 0, 0], intrinsic[..., 1, 1]
    cx, cy = intrinsic[..., 0, 2], intrinsic[..., 1, 2]

    z_clamp = torch.clamp(points[..., 2], min=1e-1)
    x = points[..., 0] / z_clamp
    y = points[..., 1] / z_clamp

    x = torch.clamp(x, min=-3, max=3)
    y = torch.clamp(y, min=-3, max=3)
    # Normalize points
    # Compute radius and theta
    r = torch.sqrt(x ** 2 + y ** 2)
    theta = torch.atan(r)
    theta_d = theta * (
            1 + k1 * theta ** 2 + k2 * theta ** 4 + k3 * theta ** 6 + k4 * theta ** 8
    )
    scale = torch.where(r == torch.zeros_like(r), torch.ones_like(r), theta_d / r)
    # Apply distortion
    x_distorted = x * scale
    y_distorted = y * scale

    # Convert back to pixel coordinates
    x_distorted = x_distorted * fx.unsqueeze(-1) + cx.unsqueeze(-1)
    y_distorted = y_distorted * fy.unsqueeze(-1) + cy.unsqueeze(-1)

    return torch.stack([x_distorted, y_distorted], dim=-1)


def distort_points_pinhole(points, intric_mat, distcoeffs):
    """Project points from camera coord to pixel coord with distortion.
    Args:
        points : torch.Tensor
            points in camera coord, (B, N, 3)
        intric_mat : torch.Tensor
            camera intrinsic matrx, (B, 3, 3)
        distcoeffs : torch.Tensor
            camera distcoeffs, (B, 8)
    Returns:
        image_pts : torch.Tensor
            points in pixel coord, (B, N, 2)
    """
    fx, fy = intric_mat[..., 0, 0], intric_mat[..., 1, 1]
    cx, cy = intric_mat[..., 0, 2], intric_mat[..., 1, 2]

    z_clamp = torch.clamp(points[..., 2], min=1e-1)
    x = points[..., 0] / z_clamp
    y = points[..., 1] / z_clamp

    x = torch.clamp(x, min=-2, max=2)
    y = torch.clamp(y, min=-2, max=2)

    r2 = x * x + y * y
    # k1, k2, p1, p2, k3, k4, k5, k6 = distcoeffs
    k1 = distcoeffs[..., 0:1]
    k2 = distcoeffs[..., 1:2]
    p1 = distcoeffs[..., 2:3]
    p2 = distcoeffs[..., 3:4]
    k3 = distcoeffs[..., 4:5]
    k4 = distcoeffs[..., 5:6]
    k5 = distcoeffs[..., 6:7]
    k6 = distcoeffs[..., 7:8]
    coef = (1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3) / (
            1 + k4 * r2 + k5 * r2 ** 2 + k6 * r2 ** 3
    )
    xp = x * coef + 2 * p1 * x * y + p2 * (r2 + 2 * x ** 2)
    yp = y * coef + p1 * (r2 + 2 * y ** 2) + 2 * p2 * x * y
    xp = xp * fx[..., None] + cx[..., None]
    yp = yp * fy[..., None] + cy[..., None]
    image_pts = torch.stack([xp, yp], dim=-1)
    return image_pts
