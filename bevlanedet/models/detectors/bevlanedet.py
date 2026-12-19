import math

import torch
from torch import nn

from mmengine.model import Sequential
from mmengine.config import Config, ConfigDict
from mmcv.cnn import ConvModule
from mmdet.models import BaseDetector
from mmdet.registry import MODELS

from ..utils.common_modules import Residual, ReshapeHeightCompression, MeanHeightCompression, MLPMixer, HeightBranch


@MODELS.register_module()
class BEVLaneDet(BaseDetector):
    def __init__(self,
                data_preprocessor,
                backbone,
                s32_view_transformer,
                s64_view_transformer,
                fv_lane_head,
                bev_lane_head,
                loss_seg,
                loss_embed,
                loss_offset,
                loss_z,
                bev_loss_seg_weight=3,
                bev_loss_embed_weight=0.5,
                bev_loss_offset_weight=60,
                bev_loss_z_weight=30,
                fv_loss_seg_weight=3,
                fv_loss_embed_weight=0.5,
                bb_out_ch=512,
                init_cfg=None):

        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)

        self.backbone = MODELS.build(backbone)

        self.down = Residual(
            module = Sequential(
                ConvModule(
                    in_channels=bb_out_ch,
                    out_channels=1024,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    norm_cfg=dict(type='BN'),
                    act_cfg=dict(type='ReLU')
                    ),
                ConvModule(
                    in_channels=1024,
                    out_channels=1024,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    norm_cfg=dict(type='BN'),
                    act_cfg=None
                    )
            ),
            downsample = nn.Conv2d(bb_out_ch, 1024, kernel_size=3, stride=2, padding=1)
        )

        self.s32_view_transformer = MODELS.build(s32_view_transformer)
        self.s64_view_transformer = MODELS.build(s64_view_transformer)
        self.fv_lane_head = MODELS.build(fv_lane_head)
        self.bev_lane_head = MODELS.build(bev_lane_head)

        self.loss_bce_logits = MODELS.build(loss_seg.bce_loss)
        self.loss_soft_iou = MODELS.build(loss_seg.iou_loss)
        self.loss_push_pull = MODELS.build(loss_embed)
        self.loss_bce_logits_offset = MODELS.build(loss_offset)
        self.loss_mse = MODELS.build(loss_z)

        self.bev_loss_seg_weight = bev_loss_seg_weight
        self.bev_loss_embed_weight = bev_loss_embed_weight
        self.bev_loss_offset_weight = bev_loss_offset_weight
        self.bev_loss_z_weight = bev_loss_z_weight
        self.fv_loss_seg_weight = fv_loss_seg_weight
        self.fv_loss_embed_weight = fv_loss_embed_weight

    def extract_feat(self, input):
        feat = self.backbone(input)
        return feat

    def _forward(self, inputs):
        img = inputs['img']
        img_s32 = self.extract_feat(img)[0]      # only last stage feature
        img_s64 = self.down(img_s32)
        bev_32 = self.s32_view_transformer(img_s32)
        bev_64 = self.s64_view_transformer(img_s64)
        bev = torch.cat([bev_32, bev_64], dim=1)

        if self.training:
            return self.bev_lane_head(bev), self.fv_lane_head(img_s32)
        else:
            return self.bev_lane_head(bev)

    def loss(self, inputs, data_samples):
        losses = dict()
        bev_out, fv_out = self._forward(inputs)

        pred, emb, offset_y, z = bev_out
        pred_2d, emb_2d = fv_out

        bev_seg_gt = torch.stack([
            sample.bev_gt.sem_seg
            for sample in data_samples
        ])

        bev_instance_gt = torch.stack([
            sample.bev_gt.instance_seg
            for sample in data_samples
        ])

        bev_offset_gt = torch.stack([
            sample.bev_gt.y_offset_map
            for sample in data_samples
        ])

        bev_z_gt = torch.stack([
            sample.bev_gt.z_map
            for sample in data_samples
        ])

        loss_seg = self.loss_bce_logits(pred, bev_seg_gt) + self.loss_soft_iou(torch.sigmoid(pred), bev_seg_gt)
        loss_emb = self.loss_push_pull(emb, bev_instance_gt)
        loss_offset = self.loss_bce_logits_offset(offset_y.squeeze(1), bev_offset_gt.squeeze(1), weight=bev_seg_gt.squeeze(1)).unsqueeze(0)
        loss_z = self.loss_mse(bev_seg_gt * z, bev_z_gt).unsqueeze(0)
        loss_total = self.bev_loss_seg_weight * loss_seg + self.bev_loss_embed_weight * loss_emb
        loss_total = loss_total.unsqueeze(0)
        loss_offset = self.bev_loss_offset_weight * loss_offset
        loss_z = self.bev_loss_z_weight * loss_z

        fv_seg_gt = torch.stack([
            sample.image_gt_segment.sem_seg
            for sample in data_samples
        ])

        fv_instance_gt = torch.stack([
            sample.image_gt_instance.instance_seg
            for sample in data_samples
        ])

        loss_seg_2d = self.loss_bce_logits(pred_2d, fv_seg_gt) + self.loss_soft_iou(torch.sigmoid(pred_2d), fv_seg_gt)
        loss_emb_2d = self.loss_push_pull(emb_2d, fv_instance_gt)
        loss_total_2d = self.fv_loss_seg_weight * loss_seg_2d + self.fv_loss_embed_weight * loss_emb_2d
        loss_total_2d = loss_total_2d.unsqueeze(0)

        losses['loss_total_bev'] = loss_total
        losses['loss_total_fv'] = loss_total_2d
        losses['loss_offset_bev'] = loss_offset
        losses['loss_z_bev'] = loss_z

        return losses

    def predict(self, inputs, data_samples):

        bev_out = self._forward(inputs)

        pred_seg      = bev_out[0].detach().cpu()
        pred_emb      = bev_out[1].detach().cpu()
        pred_offset_y = torch.sigmoid(bev_out[2]).detach().cpu()
        pred_z        = bev_out[3].detach().cpu()


        for idx, sample in enumerate(data_samples):
            sample.bev_pred = {
                'pred_seg': pred_seg[idx].unsqueeze(0),
                'pred_emb': pred_emb[idx].unsqueeze(0),
                'pred_offset_y': pred_offset_y[idx].unsqueeze(0),
                'pred_z': pred_z[idx].unsqueeze(0)
            }

        return data_samples


@MODELS.register_module()
class BEVLaneDetVoxUpscaled(BaseDetector):
    def __init__(self,
                data_preprocessor,
                backbone,
                view_transformer,
                fv_lane_head,
                bev_lane_head,
                loss_seg,
                loss_embed,
                loss_offset,
                loss_z,
                bev_loss_seg_weight=3,
                bev_loss_embed_weight=0.5,
                bev_loss_offset_weight=60,
                bev_loss_z_weight=30,
                fv_loss_seg_weight=3,
                fv_loss_embed_weight=0.5,
                bb_out_ch=512,
                bev_feat_ch=1792,
                init_cfg=None):

        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)

        self.backbone = MODELS.build(backbone)

        self.backbone_upsample = ConvModule(
            in_channels=256,
            out_channels=512,
            kernel_size=1,
            norm_cfg=dict(type='BN'),
            act_cfg=dict(type='ReLU'),
        )

        self.ch_reduce = ConvModule(
            in_channels=bb_out_ch,
            out_channels=64,
            kernel_size=1,
            norm_cfg=dict(type='BN'),
            act_cfg=dict(type='ReLU')
        )

        self.downscale = Sequential(
            ConvModule(
                in_channels=128,
                out_channels=bev_feat_ch,
                kernel_size=3,
                stride=2,
                padding=1,
                norm_cfg=dict(type='BN'),
                act_cfg=dict(type='ReLU')
            ),
            ConvModule(
                in_channels=bev_feat_ch,
                out_channels=bev_feat_ch,
                kernel_size=3,
                stride=2,
                padding=1,
                norm_cfg=dict(type='BN'),
            )
        )

        self.view_transformer = MODELS.build(view_transformer)
        
        if isinstance(fv_lane_head, (dict, Config, ConfigDict)):
            self.fv_lane_head = MODELS.build(fv_lane_head)
        
        self.bev_lane_head = MODELS.build(bev_lane_head)

        self.loss_bce_logits = MODELS.build(loss_seg.bce_loss)
        self.loss_soft_iou = MODELS.build(loss_seg.iou_loss)
        self.loss_push_pull = MODELS.build(loss_embed)
        self.loss_bce_logits_offset = MODELS.build(loss_offset)
        self.loss_mse = MODELS.build(loss_z)

        self.height_compressor = ReshapeHeightCompression(channels=64, out_channels=128, num_z=28)
        self.mlp_mixer = MLPMixer(in_shape=(50, 12), in_ch=128, token_mlp_dim=600, ch_mlp_ratio=4, dropout_prob=0)

        self.bev_loss_seg_weight = bev_loss_seg_weight
        self.bev_loss_embed_weight = bev_loss_embed_weight
        self.bev_loss_offset_weight = bev_loss_offset_weight
        self.bev_loss_z_weight = bev_loss_z_weight
        self.fv_loss_seg_weight = fv_loss_seg_weight
        self.fv_loss_embed_weight = fv_loss_embed_weight

    def extract_feat(self, input):
        feat = self.backbone(input)
        return feat

    def _forward(self, inputs):
        img = inputs['img']
        vox_proj_idx = inputs['voxel_proj_index']
        vox_valid_mask = inputs['voxel_valid_mask']

        img_16, img_32 = self.extract_feat(img)

        # multiscale feature fusion
        img_16 = self.backbone_upsample(img_16)
        img_32 = nn.functional.interpolate(
            img_32,
            scale_factor=2,
            mode='bilinear',
            align_corners=False
        )
        img = img_16 + img_32

        img_16_bev = self.ch_reduce(img)
        voxel_feats, voxel_mask = self.view_transformer(img_16_bev, vox_proj_idx, vox_valid_mask)

        bev_feats = self.height_compressor(voxel_feats, voxel_mask)

        bev_feats = self.downscale(bev_feats)

        bev_feats = self.mlp_mixer(bev_feats)

        if self.training:
            return self.bev_lane_head(bev_feats), self.fv_lane_head(img)
        else:
            return self.bev_lane_head(bev_feats)

    def loss(self, inputs, data_samples):
        losses = dict()
        bev_out, fv_out = self._forward(inputs)

        pred, emb, offset_y, z = bev_out
        pred_2d, emb_2d = fv_out

        bev_seg_gt = torch.stack([
            sample.bev_gt.sem_seg
            for sample in data_samples
        ])

        bev_instance_gt = torch.stack([
            sample.bev_gt.instance_seg
            for sample in data_samples
        ])

        bev_offset_gt = torch.stack([
            sample.bev_gt.y_offset_map
            for sample in data_samples
        ])

        bev_z_gt = torch.stack([
            sample.bev_gt.z_map
            for sample in data_samples
        ])

        loss_seg = self.loss_bce_logits(pred, bev_seg_gt) + self.loss_soft_iou(torch.sigmoid(pred), bev_seg_gt)
        loss_emb = self.loss_push_pull(emb, bev_instance_gt)
        loss_offset = self.loss_bce_logits_offset(offset_y.squeeze(1), bev_offset_gt.squeeze(1), weight=bev_seg_gt.squeeze(1)).unsqueeze(0)
        loss_z = self.loss_mse(bev_seg_gt * z, bev_z_gt).unsqueeze(0)
        loss_total = self.bev_loss_seg_weight * loss_seg + self.bev_loss_embed_weight * loss_emb
        loss_total = loss_total.unsqueeze(0)
        loss_offset = self.bev_loss_offset_weight * loss_offset
        loss_z = self.bev_loss_z_weight * loss_z

        fv_seg_gt = torch.stack([
            sample.image_gt_segment.sem_seg
            for sample in data_samples
        ])

        fv_instance_gt = torch.stack([
            sample.image_gt_instance.instance_seg
            for sample in data_samples
        ])

        loss_seg_2d = self.loss_bce_logits(pred_2d, fv_seg_gt) + self.loss_soft_iou(torch.sigmoid(pred_2d), fv_seg_gt)
        loss_emb_2d = self.loss_push_pull(emb_2d, fv_instance_gt)
        loss_total_2d = self.fv_loss_seg_weight * loss_seg_2d + self.fv_loss_embed_weight * loss_emb_2d
        loss_total_2d = loss_total_2d.unsqueeze(0)

        losses['loss_total_bev'] = loss_total
        losses['loss_total_fv'] = loss_total_2d
        losses['loss_offset_bev'] = loss_offset
        losses['loss_z_bev'] = loss_z

        return losses

    def predict(self, inputs, data_samples):

        bev_out = self._forward(inputs)

        pred_seg      = bev_out[0].detach().cpu()
        pred_emb      = bev_out[1].detach().cpu()
        pred_offset_y = torch.sigmoid(bev_out[2]).detach().cpu()
        pred_z        = bev_out[3].detach().cpu()


        for idx, sample in enumerate(data_samples):
            sample.bev_pred = {
                'pred_seg': pred_seg[idx].unsqueeze(0),
                'pred_emb': pred_emb[idx].unsqueeze(0),
                'pred_offset_y': pred_offset_y[idx].unsqueeze(0),
                'pred_z': pred_z[idx].unsqueeze(0)
            }

        return data_samples


@MODELS.register_module()
class BEVLaneDetVoxUpscaledGPU(BEVLaneDetVoxUpscaled):
    """``BEVLaneDetVoxUpscaled`` with the voxel projection done on the GPU.

    Expects ``inputs`` to carry the per-sample calibration batched by
    ``CustomDataPreprocessorCalib`` (``voxel_calib_K``,
    ``voxel_calib_ground2cam``, ``voxel_calib_H_vc``,
    ``voxel_calib_img_hw``) instead of precomputed
    ``voxel_proj_index`` / ``voxel_valid_mask``.

    ``voxel_projection`` holds only a non-persistent buffer, and every other
    layer keeps its name, so ``BEVLaneDetVoxUpscaled`` checkpoints load with
    ``strict=True``. Use it with ``ExplicitVoxelProjectionBilinearV2`` as the
    view transformer for the pixel-convention fix.
    """

    def __init__(self, *args, voxel_projection, **kwargs):
        super().__init__(*args, **kwargs)
        self.voxel_projection = MODELS.build(voxel_projection)

    def _forward(self, inputs):
        vox_proj_idx, vox_valid_mask = self.voxel_projection(
            inputs['voxel_calib_K'],
            inputs['voxel_calib_ground2cam'],
            inputs['voxel_calib_H_vc'],
            inputs['voxel_calib_img_hw'],
        )
        return super()._forward({
            'img': inputs['img'],
            'voxel_proj_index': vox_proj_idx,
            'voxel_valid_mask': vox_valid_mask,
        })

@MODELS.register_module()
class BEVLaneDetVoxUpscaledGPUCenterness(BEVLaneDetVoxUpscaledGPU):
    """V-BEVLaneDet with distance-based (M2BEV-style) BEV loss weights.

    Weight of a BEV cell = 1 + d / d_max, where d is the Euclidean distance
    (longitudinal and lateral) from the ego origin to the cell centre, so
    iso-weight lines are half circles around the ego vehicle and far cells
    get the largest weight.

    BEV map layout (same as the targets and the lane decoding):
      row 0 = far edge (x_range[1]), last row = near edge (x_range[0]);
      columns span y_range (lateral), symmetric, so their order does not matter.

    If ``normalize_centerness`` is True, the map is divided by its mean, so the
    average weight is 1 and only the spatial distribution of the loss changes,
    not its overall scale.
    """

    def __init__(self, *args,
                 bev_x_range=(3.0, 103.0),
                 bev_y_range=(-12.0, 12.0),
                 bev_res=0.5,
                 normalize_centerness=True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        weights = self.get_bev_centerness_weights(
            bev_x_range, bev_y_range, bev_res, normalize_centerness)
        # Deterministic from the config: keep it out of the checkpoint.
        self.register_buffer('bev_centerness_weights', weights, persistent=False)

    @staticmethod
    def get_bev_centerness_weights(x_range, y_range, res, normalize=True):
        num_rows = int(round((x_range[1] - x_range[0]) / res))   # 200
        num_cols = int(round((y_range[1] - y_range[0]) / res))   # 48

        # longitudinal centre of each row: row 0 is the FAR edge
        x = x_range[1] - (torch.arange(num_rows, dtype=torch.float32) + 0.5) * res
        # lateral centre of each column
        y = y_range[0] + (torch.arange(num_cols, dtype=torch.float32) + 0.5) * res

        xx, yy = torch.meshgrid(x, y, indexing='ij')             # (rows, cols)
        distance = torch.sqrt(xx.square() + yy.square())          # ego at (0, 0)

        max_distance = math.sqrt(
            max(abs(x_range[0]), abs(x_range[1])) ** 2
            + max(abs(y_range[0]), abs(y_range[1])) ** 2)
        centerness = 1.0 + distance / max_distance                # ~1.03 (near) .. ~2.0 (far)

        if normalize:
            centerness = centerness / centerness.mean()
        return centerness[None, None]                             # (1, 1, rows, cols)

    def loss(self, inputs, data_samples):
        losses = dict()
        bev_out, fv_out = self._forward(inputs)
        pred, emb, offset_y, z = bev_out
        pred_2d, emb_2d = fv_out

        bev_seg_gt = torch.stack([s.bev_gt.sem_seg for s in data_samples]).float()
        bev_instance_gt = torch.stack([s.bev_gt.instance_seg for s in data_samples])
        bev_offset_gt = torch.stack([s.bev_gt.y_offset_map for s in data_samples])
        bev_z_gt = torch.stack([s.bev_gt.z_map for s in data_samples])

        assert self.bev_centerness_weights.shape[-2:] == pred.shape[-2:], (
            f'centerness map {tuple(self.bev_centerness_weights.shape[-2:])} '
            f'!= BEV output {tuple(pred.shape[-2:])}')

        valid_mask = (bev_seg_gt != 255).float()
        positive_mask = (bev_seg_gt == 1).float()
        safe_seg_gt = torch.where(valid_mask.bool(), bev_seg_gt,
                                  torch.zeros_like(bev_seg_gt))
        centerness = self.bev_centerness_weights.to(device=pred.device, dtype=pred.dtype)
        seg_weight_map = centerness * valid_mask

        # segmentation BCE (with weight 1 this equals the base model's mean BCE)
        bce_map = self.loss_bce_logits(pred, safe_seg_gt, reduction_override='none')
        loss_seg_bce = (bce_map * seg_weight_map).sum() / valid_mask.sum().clamp_min(1.0)

        # soft IoU over the whole batch, like the base model's SoftIOULoss
        prob = torch.sigmoid(pred)
        intersection = (seg_weight_map * prob * safe_seg_gt).sum()
        union = (seg_weight_map * (prob + safe_seg_gt - prob * safe_seg_gt)).sum()
        loss_seg_iou = 1.0 - intersection / (union + 1e-6)

        loss_seg = loss_seg_bce + loss_seg_iou
        loss_emb = self.loss_push_pull(emb, bev_instance_gt)

        # offset
        # regression_weight = positive_mask.squeeze(1) * centerness.squeeze(1)
        regression_weight = positive_mask.squeeze(1)
        offset_loss_map = self.loss_bce_logits_offset(
            offset_y.squeeze(1), bev_offset_gt.squeeze(1), reduction_override='none')
        loss_offset = (offset_loss_map * regression_weight).mean().unsqueeze(0)

        # height
        safe_z_gt = torch.where(valid_mask.bool(), bev_z_gt, torch.zeros_like(bev_z_gt))
        z_loss_map = self.loss_mse((safe_seg_gt * z).squeeze(1), safe_z_gt.squeeze(1),
                                   reduction_override='none')
        # loss_z
        loss_z = (z_loss_map * valid_mask.squeeze(1)).mean().unsqueeze(0)

        loss_total = (self.bev_loss_seg_weight * loss_seg
                      + self.bev_loss_embed_weight * loss_emb).unsqueeze(0)

        # front-view losses (unchanged)
        fv_seg_gt = torch.stack([s.image_gt_segment.sem_seg for s in data_samples])
        fv_instance_gt = torch.stack([s.image_gt_instance.instance_seg for s in data_samples])
        loss_seg_2d = (self.loss_bce_logits(pred_2d, fv_seg_gt)
                       + self.loss_soft_iou(torch.sigmoid(pred_2d), fv_seg_gt))
        loss_emb_2d = self.loss_push_pull(emb_2d, fv_instance_gt)
        loss_total_2d = (self.fv_loss_seg_weight * loss_seg_2d
                         + self.fv_loss_embed_weight * loss_emb_2d).unsqueeze(0)

        losses['loss_total_bev'] = loss_total
        losses['loss_total_fv'] = loss_total_2d
        losses['loss_offset_bev'] = self.bev_loss_offset_weight * loss_offset
        losses['loss_z_bev'] = self.bev_loss_z_weight * loss_z
        return losses

@MODELS.register_module()
class BEVLaneDetVoxUpscaledGPUAblations(BEVLaneDetVoxUpscaledGPU):
    def __init__(self, *args,
                 mean_or_reshape_compression="reshape",
                 with_mlp_mixer=True,
                 with_centerness_weighting=False,
                 with_height_weighting=False,
                 with_aux_fv_head=True,
                 
                 fv_lane_head=None,
                 x_range=(3.0, 103.0),
                 y_range=(-12.0, 12.0),
                 meter_per_pixel=0.5,
                 normalize_centerness=True,
                 bev_feat_ch=128,
                 **kwargs):
        
        super().__init__(*args, bev_feat_ch=bev_feat_ch, fv_lane_head=fv_lane_head, **kwargs)
        
        if mean_or_reshape_compression not in ("mean", "reshape"):
            raise ValueError(f"{self.__class__.__name__}: mean_or_reshape_compression \
                only accepts 'mean' or 'reshape', but got {mean_or_reshape_compression}")
        
        if mean_or_reshape_compression == "mean":
            # override reshape height compression
            self.height_compressor = MeanHeightCompression(channels=64, out_channels=128, num_z=28)
        
        if not with_mlp_mixer:
            # None the mlp_mixer module
            self.mlp_mixer = None
        
        if with_centerness_weighting:
            weights = self.get_bev_centerness_weights(
            x_range, y_range, meter_per_pixel, normalize_centerness)
            self.register_buffer('bev_centerness_weights', weights, persistent=False)
        
        if with_height_weighting:
            self.height_distr_branch = HeightBranch(in_channels=64, 
                                                    out_channels=28, 
                                                    hidden_channels=128, 
                                                    num_blocks=2
                                                    )
        
        if not with_aux_fv_head:
            self.fv_lane_head = None
        
        self.with_mlp_mixer = with_mlp_mixer
        self.with_centerness_weighting = with_centerness_weighting
        self.with_height_weighting = with_height_weighting
        self.with_aux_fv_head = with_aux_fv_head
    
    @staticmethod
    def get_bev_centerness_weights(x_range, y_range, res, normalize=True):
        num_rows = int(round((x_range[1] - x_range[0]) / res))   # 200
        num_cols = int(round((y_range[1] - y_range[0]) / res))   # 48

        # longitudinal centre of each row: row 0 is the FAR edge
        x = x_range[1] - (torch.arange(num_rows, dtype=torch.float32) + 0.5) * res
        # lateral centre of each column
        y = y_range[0] + (torch.arange(num_cols, dtype=torch.float32) + 0.5) * res

        xx, yy = torch.meshgrid(x, y, indexing='ij')             # (rows, cols)
        distance = torch.sqrt(xx.square() + yy.square())          # ego at (0, 0)

        max_distance = math.sqrt(
            max(abs(x_range[0]), abs(x_range[1])) ** 2
            + max(abs(y_range[0]), abs(y_range[1])) ** 2)
        centerness = 1.0 + distance / max_distance                # ~1.03 (near) .. ~2.0 (far)

        if normalize:
            centerness = centerness / centerness.mean()
        return centerness[None, None]

    def _forward(self, inputs):
        
        vox_proj_idx, vox_valid_mask = self.voxel_projection(
            inputs['voxel_calib_K'],
            inputs['voxel_calib_ground2cam'],
            inputs['voxel_calib_H_vc'],
            inputs['voxel_calib_img_hw'],
        )
        
        img = inputs['img']

        img_16, img_32 = self.extract_feat(img)

        # multiscale feature fusion
        img_16 = self.backbone_upsample(img_16)
        img_32 = nn.functional.interpolate(
            img_32,
            scale_factor=2,
            mode='bilinear',
            align_corners=False
        )
        img = img_16 + img_32

        img_16_bev = self.ch_reduce(img)
        
        if self.with_height_weighting:      # height-aware sampling
            h_dis = self.height_distr_branch(img_16_bev)
            voxel_feats, voxel_mask = self.view_transformer(img_16_bev, vox_proj_idx, vox_valid_mask, h_dis)
        else:
            voxel_feats, voxel_mask = self.view_transformer(img_16_bev, vox_proj_idx, vox_valid_mask)
        
        bev_feats = self.height_compressor(voxel_feats, voxel_mask)
        bev_feats = self.downscale(bev_feats)
        
        if self.with_mlp_mixer:     # mlp-mixer block for global context
            bev_feats = self.mlp_mixer(bev_feats)

        if self.training:
            if self.with_aux_fv_head:
                return self.bev_lane_head(bev_feats), self.fv_lane_head(img)
            else:
                return self.bev_lane_head(bev_feats), None
        else:
            return self.bev_lane_head(bev_feats)
    
    
    def compute_bev_segmentation_loss(self, pred, bev_seg_gt):
        
        # unweighted segmentation loss
        if not self.with_centerness_weighting:
            return (
                self.loss_bce_logits(pred, bev_seg_gt)
                + self.loss_soft_iou(torch.sigmoid(pred), bev_seg_gt)
            )

        # centerness-weighted segmentation loss
        valid_mask = (bev_seg_gt != 255).float()

        safe_seg_gt = torch.where(
            valid_mask.bool(),
            bev_seg_gt,
            torch.zeros_like(bev_seg_gt)
        )

        centerness = self.bev_centerness_weights.to(
            device=pred.device,
            dtype=pred.dtype
        )

        assert centerness.shape[-2:] == pred.shape[-2:], (
            f'Centerness map {tuple(centerness.shape[-2:])} '
            f'!= BEV prediction {tuple(pred.shape[-2:])}'
        )

        seg_weight_map = centerness * valid_mask

        # weighted bce
        bce_map = self.loss_bce_logits(
            pred,
            safe_seg_gt,
            reduction_override='none'
        )

        loss_seg_bce = (
            (bce_map * seg_weight_map).sum()
            / valid_mask.sum().clamp_min(1.0)
        )

        # weighted soft iou
        prob = torch.sigmoid(pred)

        intersection = (
            seg_weight_map * prob * safe_seg_gt
        ).sum()

        union = (
            seg_weight_map *
            (prob + safe_seg_gt - prob * safe_seg_gt)
        ).sum()

        loss_seg_iou = 1.0 - intersection / (union + 1e-6)

        return loss_seg_bce + loss_seg_iou
    
    
    def loss(self, inputs, data_samples):

        losses = dict()

        bev_out, fv_out = self._forward(inputs)

        pred, emb, offset_y, z = bev_out

        # ground truth
        bev_seg_gt = torch.stack([
            sample.bev_gt.sem_seg
            for sample in data_samples
        ]).float()

        bev_instance_gt = torch.stack([
            sample.bev_gt.instance_seg
            for sample in data_samples
        ])

        bev_offset_gt = torch.stack([
            sample.bev_gt.y_offset_map
            for sample in data_samples
        ])

        bev_z_gt = torch.stack([
            sample.bev_gt.z_map
            for sample in data_samples
        ])

        # --------------------------------------------------
        # BEV losses
        # --------------------------------------------------

        # centerness-conditioned segmentation loss
        loss_seg = self.compute_bev_segmentation_loss(
            pred, bev_seg_gt
        )

        loss_emb = self.loss_push_pull(
            emb, bev_instance_gt
        )

        # offset loss
        loss_offset = self.loss_bce_logits_offset(
            offset_y.squeeze(1),
            bev_offset_gt.squeeze(1),
            weight=bev_seg_gt.squeeze(1)
        ).unsqueeze(0)

        # height loss
        loss_z = self.loss_mse(
            bev_seg_gt * z,
            bev_z_gt
        ).unsqueeze(0)

        loss_total = (
            self.bev_loss_seg_weight * loss_seg
            + self.bev_loss_embed_weight * loss_emb
        )

        loss_total = loss_total.unsqueeze(0)

        loss_offset = self.bev_loss_offset_weight * loss_offset
        loss_z = self.bev_loss_z_weight * loss_z
        
        losses['loss_total_bev'] = loss_total
        losses['loss_offset_bev'] = loss_offset
        losses['loss_z_bev'] = loss_z
        
        if not self.with_aux_fv_head:
            return losses
        
        # --------------------------------------------------
        # Front-view losses
        # --------------------------------------------------

        pred_2d, emb_2d = fv_out
        fv_seg_gt = torch.stack([
            sample.image_gt_segment.sem_seg
            for sample in data_samples
        ])

        fv_instance_gt = torch.stack([
            sample.image_gt_instance.instance_seg
            for sample in data_samples
        ])

        loss_seg_2d = (
            self.loss_bce_logits(pred_2d, fv_seg_gt)
            + self.loss_soft_iou(
                torch.sigmoid(pred_2d), fv_seg_gt
            )
        )

        loss_emb_2d = self.loss_push_pull(
            emb_2d, fv_instance_gt
        )

        loss_total_2d = (
            self.fv_loss_seg_weight * loss_seg_2d
            + self.fv_loss_embed_weight * loss_emb_2d
        )

        loss_total_2d = loss_total_2d.unsqueeze(0)

        losses['loss_total_fv'] = loss_total_2d

        return losses