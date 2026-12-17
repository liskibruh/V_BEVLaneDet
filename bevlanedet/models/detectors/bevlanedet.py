import torch
from torch import nn

from mmengine.model import Sequential
from mmcv.cnn import ConvModule
from mmdet.models import BaseDetector
from mmdet.registry import MODELS

from ..utils.common_modules import Residual, LearnedHeightCompression, MLPMixer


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
        self.fv_lane_head = MODELS.build(fv_lane_head)
        self.bev_lane_head = MODELS.build(bev_lane_head)

        self.loss_bce_logits = MODELS.build(loss_seg.bce_loss)
        self.loss_soft_iou = MODELS.build(loss_seg.iou_loss)
        self.loss_push_pull = MODELS.build(loss_embed)
        self.loss_bce_logits_offset = MODELS.build(loss_offset)
        self.loss_mse = MODELS.build(loss_z)

        self.learned_height_compressor = LearnedHeightCompression(channels=64, out_channels=128, num_z=28)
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

        bev_feats = self.learned_height_compressor(voxel_feats, voxel_mask)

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
