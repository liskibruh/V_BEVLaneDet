import cv2
import numpy as np


def ego2image(ego_points, camera_intrinsic, camera2ego_matrix):
    """
    :param ego_points:  3*n
    :param camera_intrinsic: 3*3
    :param camera2ego_matrix:  4*4
    :return:
    """
    ego2camera_matrix = np.linalg.inv(camera2ego_matrix)
    camera_points = np.dot(ego2camera_matrix[:3, :3], ego_points) + \
                    ego2camera_matrix[:3, 3].reshape(3, 1)
    image_points_ = camera_intrinsic @ camera_points
    image_points = image_points_ / image_points_[2]
    return image_points


def get_camera_matrix(cam_h, cam_p):
    """
    cam_h: camera height in meters
    cam_p: camera pitch in radians
    """
    theta = np.pi / 2 + cam_p

    homo = np.array([
        [1, 0,              0,               0    ],
        [0, np.cos(theta), -np.sin(theta),   cam_h],
        [0, np.sin(theta),  np.cos(theta),   0    ],
        [0, 0,              0,               1    ]
    ])

    return homo


def get_ground2ipm(x_range, y_range, m_per_pixel=0.5):
    """
    x_range: longitudnal
    y_range: lateral
    """
    s = m_per_pixel
    tx = int(x_range[1]/s)
    ty = int(-y_range[0]/s)

    ground2ipm = np.array([
        [-1/s,   0,    tx],
        [0,     1/s,   ty]
    ])

    return ground2ipm


def dedup_and_sort_x(x, y, z, min_dx=1e-4):
  """
    Sorts by longitudinal coordinate x, groups points within min_dx of each other,
    and replaces each group with the mean of (x, y, z).
    """
  if len(x) == 0:
    return x, y, z

  order = np.argsort(x)
  x, y, z = x[order], y[order], z[order]

  is_new_group = np.concatenate(([True], np.diff(x) >= min_dx))
  group_starts = np.flatnonzero(is_new_group)

  counts = np.diff(np.append(group_starts, len(x)))

  x_avg = np.add.reduceat(x, group_starts) / counts
  y_avg = np.add.reduceat(y, group_starts) / counts
  z_avg = np.add.reduceat(z, group_starts) / counts

  return x_avg, y_avg, z_avg


def calculate_dist(
    center,
    lanes_xy_dense,
    lanes_xz_dense,
    lanes_xy_dense_bin
):
    cond = np.where(
        (lanes_xy_dense_bin[0] == int(center[0])) &
        (lanes_xy_dense_bin[1] == int(center[1]))
    )

    if len(cond[0]) == 0:
        return None, None

    lane_xys_selected = lanes_xy_dense.T[cond]  # (M, 3)
    lane_xzs_selected = lanes_xz_dense.T[cond]

    offset_y = np.mean(lane_xys_selected[:, 1] - center[1])
    z        = np.mean(lane_xzs_selected[:, 1])

    return offset_y, z


class StandardCamera:
    def __init__(
        self,
        vc_height,
        vc_pitch,
        vc_im_shape,
        vc_intrinsic,
        cam_im_shape,
        cam_K,
        cam_ground2cam,
        vc_ground2cam=None,
    ):
        self.vc_K = np.array(vc_intrinsic)

        if vc_ground2cam is not None:
            self.vc_ground2cam = vc_ground2cam
        else:
            self.vc_ground2cam = get_camera_matrix(vc_height, vc_pitch)

        self.cam_K = cam_K
        self.ground2cam = cam_ground2cam

        self.vc_im_shape = vc_im_shape
        self.cam_im_shape = cam_im_shape

    def get_H(self, height):
        u1, u2 = int(0.6 * self.cam_im_shape[0]), int(0.8 * self.cam_im_shape[0])
        v1, v2 = int(0.33 * self.cam_im_shape[1]), int(0.66 * self.cam_im_shape[1])

        base_pts = np.array([[u1, v1, 1],
                            [u1, v2, 1],
                            [u2, v1, 1],
                            [u2, v2, 1]])

        H = self.get_project_matrix(base_pts, height)

        return H

    def get_project_matrix(self, base_pts, height):
        pts_ego = self.img2ego(base_pts, height)

        vc_ground2cam   = self.vc_ground2cam
        vc_ground2cam_R = vc_ground2cam[:3, :3]
        vc_ground2cam_T = vc_ground2cam[:3, 3]

        pts_vc_cam = np.dot(vc_ground2cam_R, pts_ego) + vc_ground2cam_T.reshape(3, 1)
        pts_vc_im  = self.vc_K @ pts_vc_cam
        pts_vc_im  = pts_vc_im / pts_vc_im[2]

        pts_im    = base_pts[:, :2].astype(np.float32)
        pts_vc_im = pts_vc_im[:2].T.astype(np.float32)

        H = cv2.getPerspectiveTransform(pts_im, pts_vc_im)

        return H

    def img2ego(self, pts_img, height):
        cam_K_inv = np.linalg.inv(self.cam_K)
        R_inv = self.ground2cam[:3, :3].T       # R.T = R_inverse
        T = self.ground2cam[:3, 3]

        mat1 = np.dot(np.dot(R_inv, cam_K_inv), pts_img.T)  # ((3,3) @ (3,3)) @ (3,4) -> (3,4)
        mat2 = np.dot(R_inv, T)

        Zc = (height + mat2[2]) / mat1[2]

        pts_ego = Zc * mat1 - np.expand_dims(mat2, 1)

        return pts_ego
