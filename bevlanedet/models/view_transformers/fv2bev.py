import torch
from torch import nn

from mmcv.cnn import ConvModule
from mmengine.model import BaseModule, Sequential
from mmdet.registry import MODELS

from ..utils.common_modules import Residual


@MODELS.register_module()
class FCTransform_(BaseModule):
    def __init__(self, image_featmap_size, space_featmap_size, init_cfg=None):
        super().__init__(init_cfg=init_cfg)

        ic, ih, iw = image_featmap_size
        sc, sh, sw = space_featmap_size

        self.image_featmap_size = image_featmap_size
        self.space_featmap_size = space_featmap_size

        self.fc_transform = Sequential(
            nn.Linear(ih*iw, sh*sw),
            nn.ReLU(),
            nn.Linear(sh*sw, sh*sw),
            nn.ReLU()
        )

        self.conv1 = ConvModule(
            in_channels=ic,
            out_channels=sc,
            kernel_size=1,
            stride=1,
            bias=False,
            norm_cfg=dict(type='BN'),
            act_cfg=dict(type='ReLU')
        )

        self.residual = Residual(
            module= ConvModule(
                in_channels=sc,
                out_channels=sc,
                kernel_size=1,
                stride=1,
                bias=False,
                norm_cfg=dict(type='BN'),
                act_cfg=None
            )
        )

    def forward(self, x):
        x = x.view(list(x.size()[:2]) + [self.image_featmap_size[1] * self.image_featmap_size[2], ]) # (B,C,H,W) -> (B,C,H*W)
        bev_view = self.fc_transform(x)
        bev_view = bev_view.view(list(bev_view.size()[:2]) + [self.space_featmap_size[1], self.space_featmap_size[2]])
        bev_view = self.conv1(bev_view)
        bev_view = self.residual(bev_view)

        return bev_view


@MODELS.register_module()
class ExplicitVoxelProjectionBilinear(BaseModule):
    """Gathers backbone features into a 3D voxel grid by bilinear sampling.

    ``voxel_proj_idx`` holds each voxel centre projected into the feature
    map (feature pixels, from ``Voxel_Generator_Cont`` or
    ``GPUVoxelProjection``); invalid voxels are zeroed by ``voxel_valid_mask``.
    """

    def __init__(self, z_range, roi_x, roi_y, grid_res):
        super().__init__()

        self.z_range = z_range
        self.roi_x = roi_x
        self.roi_y = roi_y
        self.grid_res = grid_res

        self.num_grids_x = int((roi_x[1] - roi_x[0]) / grid_res[0])
        self.num_grids_y = int((roi_y[1] - roi_y[0]) / grid_res[1])
        self.num_grids_z = int((2 * z_range) / grid_res[2])
        self.num_voxels = self.num_grids_x * self.num_grids_y * self.num_grids_z

    @staticmethod
    def _normalize(u, v, Wf, Hf):
        """Feature-pixel coordinates -> ``grid_sample`` coordinates in [-1, 1]."""
        return (2.0 * u + 1.0) / Wf - 1.0, (2.0 * v + 1.0) / Hf - 1.0

    def forward(self, x, voxel_proj_idx, voxel_valid_mask, height_distribution=None):
        """
        Args:
            x:                   (B, C, Hf, Wf) backbone feature map.
            voxel_proj_idx:      (B, 2, N) projected feature coordinates,
                                 index 0 = u (column), index 1 = v (row).
            voxel_valid_mask:    (B, N), True for valid projections.
            height_distribution: optional (B, Nz + 1, Hf, Wf) per-pixel height
                                 probabilities (softmax over the channels; the
                                 last channel is the invalid bin). If given,
                                 each voxel's feature is weighted by the
                                 probability of its own height bin, sampled at
                                 the same location as the feature. If None,
                                 plain sampling.

        Returns:
            voxel_feats: (B, C, Nx, Nz, Ny)
            voxel_mask:  (B, 1, Nx, Nz, Ny)
        """
        B, C, Hf, Wf = x.shape

        assert voxel_proj_idx.shape == (B, 2, self.num_voxels)
        assert voxel_valid_mask.shape == (B, self.num_voxels)

        idx = voxel_proj_idx.to(device=x.device, dtype=torch.float32)
        valid = voxel_valid_mask.to(device=x.device, dtype=torch.bool)

        u_norm, v_norm = self._normalize(idx[:, 0, :], idx[:, 1, :], Wf, Hf)
        sampling_grid = torch.stack([u_norm, v_norm], dim=-1).unsqueeze(1)  # (B, 1, N, 2)
        sampling_grid = sampling_grid.to(dtype=x.dtype)

        if height_distribution is not None:
            assert height_distribution.shape == (B, self.num_grids_z + 1, Hf, Wf), (
                f'Expected height distribution shape {(B, self.num_grids_z + 1, Hf, Wf)}, '
                f'got {tuple(height_distribution.shape)}')
            # sample features and height probabilities in one pass, so both
            # use exactly the same grid (and the same pixel convention)
            x = torch.cat([x, height_distribution.to(device=x.device, dtype=x.dtype)], dim=1)

        sampled = nn.functional.grid_sample(
            x,
            sampling_grid,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=False,
        ).squeeze(2)  # (B, C, N), or (B, C + Nz + 1, N) with a height distribution

        gathered = sampled[:, :C]

        if height_distribution is not None:
            # voxels are ordered (Nx, Ny, Nz) with z fastest, so voxel n lies
            # in height bin n % Nz: pick that bin's probability for each voxel
            z_idx = torch.arange(self.num_voxels, device=x.device) % self.num_grids_z
            height_weights = sampled[:, C:].gather(
                1, z_idx.view(1, 1, -1).expand(B, 1, -1))  # (B, 1, N)
            gathered = gathered * height_weights

        gathered = gathered * valid.unsqueeze(1).to(dtype=gathered.dtype)

        # (B, C, Nx, Ny, Nz) -> (B, C, Nx, Nz, Ny)
        voxel_feats = gathered.reshape(
            B, C, self.num_grids_x, self.num_grids_y, self.num_grids_z
        ).permute(0, 1, 2, 4, 3).contiguous()

        voxel_mask = valid.reshape(
            B, self.num_grids_x, self.num_grids_y, self.num_grids_z
        ).permute(0, 1, 3, 2).unsqueeze(1).contiguous()

        return voxel_feats, voxel_mask


@MODELS.register_module()
class ExplicitVoxelProjectionBilinearV2(ExplicitVoxelProjectionBilinear):
    """``ExplicitVoxelProjectionBilinear`` with the pixel-convention fix.

    The projected coordinates use the edge convention (0 = left/top edge of
    the feature map, Wf = right edge), so with ``align_corners=False`` they
    normalise as ``2u/Wf - 1``. The original ``(2u + 1)/Wf - 1`` assumes the
    centre convention and shifts every sample by half a feature cell.
    Everything else is identical to ``ExplicitVoxelProjectionBilinear``.
    """

    @staticmethod
    def _normalize(u, v, Wf, Hf):
        return 2.0 * u / Wf - 1.0, 2.0 * v / Hf - 1.0
