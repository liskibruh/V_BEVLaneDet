import torch
from torch import nn

from mmengine.model import BaseModule
from mmdet.registry import MODELS


@MODELS.register_module()
class GPUVoxelProjection(BaseModule):
    """Batched, on-device version of ``Voxel_Generator_Cont``'s projection.

    Projects the fixed 3D voxel grid into the backbone feature map, for the
    whole batch at once, in float32:

        ground -> camera (ground2cam) -> depth check -> K -> perspective divide
        -> H_vc (virtual camera) -> perspective divide -> feature-map scale
        -> validity mask

    The voxel centres, their ordering (flipped x) and the ``[1, 0, 2]`` axis
    reorder are identical to ``Voxel_Generator_Cont``. They are stored as a
    non-persistent buffer, so checkpoints are unaffected.

    There is no boolean indexing, ``nonzero`` or ``.item()``: all voxels are
    processed, invalid ones get coordinates 0 and ``mask == False``. This
    keeps shapes static and avoids host-device syncs.

    Coordinates use the same convention as the CPU code (feature-map pixels,
    0 = left/top edge of the map); the sampler handles normalisation.
    """

    def __init__(
        self,
        roi_x=(3, 103),
        roi_y=(-12, 12),
        z_range=7,
        grid_res=(0.5, 0.5, 0.5),
        input_shape=(576, 1024),
        feat_downscale=16,
        depth_eps=1e-3,
        homo_eps=1e-8,
        init_cfg=None,
    ):
        super().__init__(init_cfg=init_cfg)

        self.z_range = z_range
        self.input_shape = input_shape
        self.feat_downscale = feat_downscale
        self.depth_eps = depth_eps
        self.homo_eps = homo_eps

        # identical arithmetic (torch float32) to Voxel_Generator_Cont.__init__
        roi_x = torch.tensor(roi_x, dtype=torch.float32)
        roi_y = torch.tensor(roi_y, dtype=torch.float32)
        grid_res = torch.tensor(grid_res, dtype=torch.float32)

        self.num_grids_x = int((roi_x[1] - roi_x[0]) / grid_res[0])
        self.num_grids_y = int((roi_y[1] - roi_y[0]) / grid_res[1])
        self.num_grids_z = int((2 * z_range) / grid_res[2])
        self.num_voxels = self.num_grids_x * self.num_grids_y * self.num_grids_z

        self.featH = input_shape[0] / feat_downscale
        self.featW = input_shape[1] / feat_downscale

        centers = self._build_centers(roi_x, roi_y, grid_res)  # (3, N)
        # Voxel_Generator_Cont.transform: voxel_centers[[1, 0, 2], :]
        centers = centers[[1, 0, 2], :]
        centers_homo = torch.cat(
            [centers, torch.ones(1, centers.shape[1], dtype=torch.float32)],
            dim=0,
        ).contiguous()  # (4, N)

        self.register_buffer("voxel_centers_homo", centers_homo, persistent=False)

    def _build_centers(self, roi_x, roi_y, grid_res):
        """Same as ``Voxel_Generator_Cont._build_centers`` (3D part)."""
        x_centers = (
            torch.arange(self.num_grids_x) * grid_res[0]
            + roi_x[0]
            + grid_res[0] / 2
        )
        x_centers = torch.flip(x_centers, dims=[0])

        y_centers = (
            torch.arange(self.num_grids_y) * grid_res[1]
            + roi_y[0]
            + grid_res[1] / 2
        )
        z_centers = (
            torch.arange(self.num_grids_z) * grid_res[2]
            - self.z_range
            + grid_res[2] / 2
        )

        xx, yy, zz = torch.meshgrid(x_centers, y_centers, z_centers, indexing="ij")
        return torch.stack((xx, yy, zz), dim=-1).reshape(-1, 3).T.contiguous()

    def forward(self, K, ground2cam, H_vc, img_hw):
        """
        Args:
            K:          (B, 3, 3) camera intrinsics.
            ground2cam: (B, 3, 4) or (B, 4, 4) ground -> camera transform.
            H_vc:       (B, 3, 3) virtual-camera homography.
            img_hw:     (B, 2) = (img_h, img_w) of the image the voxels are
                        projected into (``VoxelCalibInfo``).

        Returns:
            voxel_proj_idx:   (B, 2, N) float32, (u, v) in feature pixels,
                              0 where invalid.
            voxel_valid_mask: (B, N) bool.
        """
        device = self.voxel_centers_homo.device

        # Run in float32 even under autocast: fp16 is far too coarse here.
        with torch.autocast(device_type=device.type, enabled=False):
            K = K.to(device=device, dtype=torch.float32)
            g2c = ground2cam.to(device=device, dtype=torch.float32)[:, :3, :]
            H = H_vc.to(device=device, dtype=torch.float32)
            # image -> feature-map scale (featW / img_w, featH / img_h).
            # Divided in float64, then rounded once to float32, exactly as
            # Voxel_Generator_Cont does it in numpy.
            img_hw = img_hw.to(device=device, dtype=torch.float64)
            scale = torch.stack(
                (self.featW / img_hw[:, 1], self.featH / img_hw[:, 0]), dim=-1
            ).to(torch.float32)

            # ground -> camera: (B, 3, 4) @ (4, N) -> (B, 3, N)
            cam = torch.matmul(g2c, self.voxel_centers_homo)
            depth = cam[:, 2, :]
            valid = depth > self.depth_eps

            # K projection + perspective divide
            uvz = torch.matmul(K, cam)
            w1 = uvz[:, 2:3, :]
            w1 = torch.where(valid.unsqueeze(1), w1, torch.ones_like(w1))
            uv = uvz[:, :2, :] / w1

            # virtual-camera homography + perspective divide
            uv_homo = torch.cat([uv, torch.ones_like(uv[:, :1, :])], dim=1)
            warped = torch.matmul(H, uv_homo)
            w2 = warped[:, 2:3, :]
            valid = valid & (w2.squeeze(1).abs() > self.homo_eps)
            w2 = torch.where(valid.unsqueeze(1), w2, torch.ones_like(w2))
            uv_warped = warped[:, :2, :] / w2

            # image -> feature map
            uv_feat = uv_warped * scale.unsqueeze(-1)
            u = uv_feat[:, 0, :]
            v = uv_feat[:, 1, :]
            valid = (
                valid
                & (u >= 0) & (u < self.featW)
                & (v >= 0) & (v < self.featH)
            )

            uv_feat = torch.where(
                valid.unsqueeze(1), uv_feat, torch.zeros_like(uv_feat)
            )

        return uv_feat, valid
