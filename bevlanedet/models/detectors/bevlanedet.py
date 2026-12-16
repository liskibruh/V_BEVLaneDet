import logging
import math
import torch
from torch import nn
from ..utils.common_modules import Residual, masked_mean_height, LearnedHeightCompression, \
    SimpleSpatialLinear, SimpleSpatialLinear2, CBAMSpatialModule, CBAM_Block, MLPMixer, \
    HeightBranch
# from ...utils.cluster import embedding_post
# from ...evaluation.utils.post_process_utils import bev_instance2points_with_offset_z

from mmengine.model import kaiming_init, constant_init, Sequential
from mmengine.logging import print_log
from mmcv.cnn import ConvModule, build_conv_layer
from mmdet.models import BaseDetector
from mmdet.registry import MODELS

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
        
        # MODELS
        self.s32_view_transformer = MODELS.build(s32_view_transformer)
        self.s64_view_transformer = MODELS.build(s64_view_transformer)
        self.fv_lane_head = MODELS.build(fv_lane_head)
        self.bev_lane_head = MODELS.build(bev_lane_head)
        
        # LOSSES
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
class BEVLaneDetMod(BaseDetector):
    def __init__(self,
                data_preprocessor,
                backbone,
                s32_view_transformer,
                # s64_view_transformer,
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
                bev_feat_ch=64,
                init_cfg=None):
        
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        
        self.backbone = MODELS.build(backbone)
        
        self.ch_reduce = ConvModule(
            in_channels=bb_out_ch,
            out_channels=64,
            kernel_size=1,
            norm_cfg=dict(type='BN'),
            act_cfg=dict(type='ReLU')
        )
        
        self.downscale = ConvModule(
            in_channels=64,
            out_channels=bev_feat_ch,
            kernel_size=3,
            stride=2,
            padding=1,
            norm_cfg=dict(type='BN'),
            act_cfg=dict(type='ReLU')
        )
        
        # MODELS
        self.s32_view_transformer = MODELS.build(s32_view_transformer)
        # self.s64_view_transformer = MODELS.build(s64_view_transformer)
        self.fv_lane_head = MODELS.build(fv_lane_head)
        self.bev_lane_head = MODELS.build(bev_lane_head)
        
        # LOSSES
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
        img_32 = self.extract_feat(inputs)[0]      # only last stage feature
        # img_s64 = self.down(img_s32)
        img_32_bev = self.ch_reduce(img_32)
        bev_feats = self.s32_view_transformer(img_32_bev)
        bev_feats = self.downscale(bev_feats)
        
        if self.training:
            return self.bev_lane_head(bev_feats), self.fv_lane_head(img_32)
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
class BEVLaneDetVoxOcc(BaseDetector):
    def __init__(self,
                data_preprocessor,
                backbone,
                view_transformer,
                fv_lane_head,
                lane_occ_head,
                bev_lane_head,
                loss_seg,
                loss_embed,
                loss_offset,
                loss_z,
                loss_occ,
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
        
        self.ch_reduce = ConvModule(
            in_channels=bb_out_ch,
            out_channels=64,
            kernel_size=1,
            norm_cfg=dict(type='BN'),
            act_cfg=dict(type='ReLU')
        )
        
        self.downscale = ConvModule(
            in_channels=64,
            out_channels=bev_feat_ch,
            kernel_size=3,
            stride=2,
            padding=1,
            norm_cfg=dict(type='BN'),
            act_cfg=dict(type='ReLU')
        )
        
        # MODELS
        self.view_transformer = MODELS.build(view_transformer)
        self.fv_lane_head = MODELS.build(fv_lane_head)
        
        self.lane_occ_head=None
        self.loss_occ=None
        if lane_occ_head is not None:
            self.lane_occ_head = MODELS.build(lane_occ_head)
            self.loss_occ = MODELS.build(loss_occ)
            
        self.bev_lane_head = MODELS.build(bev_lane_head)
        
        # LOSSES
        self.loss_bce_logits = MODELS.build(loss_seg.bce_loss)
        self.loss_soft_iou = MODELS.build(loss_seg.iou_loss)
        self.loss_push_pull = MODELS.build(loss_embed)
        self.loss_bce_logits_offset = MODELS.build(loss_offset)
        self.loss_mse = MODELS.build(loss_z)
        
        self.learned_height_compressor = LearnedHeightCompression(channels=64, out_channels=64, num_z=28)
        # self.learned_height_compressor = LearnedHeightCompression(channels=64, out_channels=128, num_z=28)
        self.spatial_relation_module = SimpleSpatialLinear(in_shape=(100, 24), out_shape=(50, 12), in_ch=64, context_ch=8, out_ch=72)
        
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
        
        img_32 = self.extract_feat(img)[0]      # only last stage feature
        img_32_bev = self.ch_reduce(img_32)
        voxel_feats, voxel_mask = self.view_transformer(img_32_bev, vox_proj_idx, vox_valid_mask)
        
        if self.lane_occ_head:
            occ_logits = self.lane_occ_head(voxel_feats)
            
        # B, C, Nx, Nz, Ny = voxel_feats.shape
        # bev_feats = masked_mean_height(voxel_feats, voxel_mask)
        
        bev_feats = self.learned_height_compressor(voxel_feats, voxel_mask)
                
        
        bev_feats = self.downscale(bev_feats)
        
        bev_feats = self.spatial_relation_module(bev_feats)
        
        if self.training:
            return self.bev_lane_head(bev_feats), self.fv_lane_head(img_32), occ_logits
        else:
            return self.bev_lane_head(bev_feats)
        
    def loss(self, inputs, data_samples):
        losses = dict()
        bev_out, fv_out, occ_out = self._forward(inputs)
        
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
        
        gt_occ = torch.stack([
            sample.gt_occ.gt_occ.float()
            for sample in data_samples
        ])
        
        loss_occ = self.loss_occ(
            occ_out,
            gt_occ,
            reduction_override='none'
        ).mean()
        
        losses['loss_total_bev'] = loss_total
        losses['loss_total_fv'] = loss_total_2d
        losses['loss_offset_bev'] = loss_offset
        losses['loss_z_bev'] = loss_z
        losses['loss_occ'] = loss_occ
        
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
class BEVLaneDetVox(BaseDetector):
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
        
        self.ch_reduce = ConvModule(
            in_channels=bb_out_ch,
            out_channels=64,
            kernel_size=1,
            norm_cfg=dict(type='BN'),
            act_cfg=dict(type='ReLU')
        )
        
        self.downscale = ConvModule(
            in_channels=64,
            out_channels=bev_feat_ch,
            kernel_size=3,
            stride=2,
            padding=1,
            norm_cfg=dict(type='BN'),
            act_cfg=dict(type='ReLU')
        )
        
        # MODELS
        self.view_transformer = MODELS.build(view_transformer)
        self.fv_lane_head = MODELS.build(fv_lane_head)
        self.bev_lane_head = MODELS.build(bev_lane_head)
        
        # LOSSES
        self.loss_bce_logits = MODELS.build(loss_seg.bce_loss)
        self.loss_soft_iou = MODELS.build(loss_seg.iou_loss)
        self.loss_push_pull = MODELS.build(loss_embed)
        self.loss_bce_logits_offset = MODELS.build(loss_offset)
        self.loss_mse = MODELS.build(loss_z)
        
        self.learned_height_compressor = LearnedHeightCompression(channels=64, out_channels=64, num_z=28)
        self.spatial_relation_module = SimpleSpatialLinear(in_shape=(100, 24), out_shape=(50, 12), in_ch=64, context_ch=8, out_ch=72)
        # self.cbam_spatial_module = CBAMSpatialModule(in_channels=2, out_channels=1, kernel_size=7)
        self.cbam_module = CBAM_Block(channels=128, ratio=16, kernel_size=7)
        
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
        
        img_32 = self.extract_feat(img)[0]      # only last stage feature
        img_32_bev = self.ch_reduce(img_32)
        voxel_feats, voxel_mask = self.view_transformer(img_32_bev, vox_proj_idx, vox_valid_mask)
            
        # B, C, Nx, Nz, Ny = voxel_feats.shape
        # bev_feats = masked_mean_height(voxel_feats, voxel_mask)
        
        bev_feats = self.learned_height_compressor(voxel_feats, voxel_mask)
        
        bev_feats = self.downscale(bev_feats)
        bev_feats = self.spatial_relation_module(bev_feats)
        # bev_feats = self.distance_based_spatial_module(bev_feats)
        # bev_feats = self.cbam_spatial_module(bev_feats)
        # bev_feats = self.cbam_module(bev_feats)
        
        if self.training:
            return self.bev_lane_head(bev_feats), self.fv_lane_head(img_32)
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
                # act_cfg=dict(type='ReLU')
            )
        )
        
        # MODELS
        self.view_transformer = MODELS.build(view_transformer)
        self.fv_lane_head = MODELS.build(fv_lane_head)
        self.bev_lane_head = MODELS.build(bev_lane_head)
        
        # LOSSES
        self.loss_bce_logits = MODELS.build(loss_seg.bce_loss)
        self.loss_soft_iou = MODELS.build(loss_seg.iou_loss)
        self.loss_push_pull = MODELS.build(loss_embed)
        self.loss_bce_logits_offset = MODELS.build(loss_offset)
        self.loss_mse = MODELS.build(loss_z)
        
        self.learned_height_compressor = LearnedHeightCompression(channels=64, out_channels=128, num_z=28)
        # self.spatial_relation_module = SimpleSpatialLinear(in_shape=(50, 12), out_shape=(50, 12), in_ch=128, context_ch=8, out_ch=128)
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
        # B, C, Nx, Nz, Ny = voxel_feats.shape
        # bev_feats = masked_mean_height(voxel_feats, voxel_mask)
        
        bev_feats = self.learned_height_compressor(voxel_feats, voxel_mask)
        
        bev_feats = self.downscale(bev_feats)
        
        # bev_feats = self.spatial_relation_module(bev_feats)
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
class BEVLaneDetVoxUpscaledCenterness(BEVLaneDetVoxUpscaled):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        weights = self.get_bev_centerness_weights(
            height=200,
            width=48,
            x_min=-12.0,
            y_min=3.0,
            res=0.5
        )
        
        self.register_buffer(
            'bev_centerness_weights',
            weights,
            persistent=True
        )
    
    def get_bev_centerness_weights(
        self,
        height,
        width,
        x_min,
        y_min,
        res,
        x_center=0.0,
        y_center=0.0,
        save_dir="data"
    ):
        H, W = height, width

        x = x_min + (torch.arange(W) + 0.5) * res
        y = y_min + (torch.arange(H) + 0.5) * res

        yy, xx = torch.meshgrid(y, x, indexing='ij')

        # euclidean distance from ego vehicle.
        distance = torch.sqrt(
            (xx - x_center).square()
            + (yy - y_center).square()
        )

        x_max = x_min + width * res
        y_max = y_min + height * res

        max_dx = max(
            abs(x_min - x_center),
            abs(x_max - x_center)
        )

        max_dy = max(
            abs(y_min - y_center),
            abs(y_max - y_center)
        )

        max_distance = math.sqrt(max_dx**2 + max_dy**2)

        centerness = 1.0 + distance / max_distance
        
        # -------------------------------------------------
        # Save visualization
        # -------------------------------------------------
         
        # import matplotlib.pyplot as plt
        # import os
        
        # if save_dir is not None:
        #     os.makedirs(save_dir, exist_ok=True)

        #     distance_np = distance.cpu().numpy()
        #     centerness_np = centerness.cpu().numpy()

        #     extent = [x_min, x_max, y_min, y_max]

        #     fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        #     # Distance map
        #     im0 = axes[0].imshow(
        #         distance_np,
        #         origin='lower',
        #         extent=extent,
        #         aspect='auto',
        #         cmap='viridis'
        #     )
        #     axes[0].scatter(
        #         x_center, y_center,
        #         c='red', marker='x', s=100,
        #         label='Ego position'
        #     )
        #     axes[0].set_title('BEV Euclidean Distance (m)')
        #     axes[0].set_xlabel('X (m)')
        #     axes[0].set_ylabel('Y (m)')
        #     axes[0].legend()
        #     fig.colorbar(im0, ax=axes[0], label='Distance (m)')

        #     # Centerness map
        #     im1 = axes[1].imshow(
        #         centerness_np,
        #         origin='lower',
        #         extent=extent,
        #         aspect='auto',
        #         cmap='viridis',
        #         vmin=1.0,
        #         vmax=2.0
        #     )
        #     axes[1].scatter(
        #         x_center, y_center,
        #         c='red', marker='x', s=100,
        #         label='Ego position'
        #     )
        #     axes[1].set_title('BEV Centerness Weights')
        #     axes[1].set_xlabel('X (m)')
        #     axes[1].set_ylabel('Y (m)')
        #     axes[1].legend()
        #     fig.colorbar(im1, ax=axes[1], label='Weight')

        #     plt.tight_layout()

        #     plt.savefig(
        #         os.path.join(save_dir, 'bev_distance_centerness.png'),
        #         dpi=200,
        #         bbox_inches='tight'
        #     )

        #     plt.close(fig)
            
        #     exit()

        return centerness.unsqueeze(0).unsqueeze(0)
    

    def loss(self, inputs, data_samples):
        losses = dict()

        bev_out, fv_out = self._forward(inputs)

        pred, emb, offset_y, z = bev_out
        pred_2d, emb_2d = fv_out

        # ---------------------------
        # 1. Collect BEV ground truth
        # ---------------------------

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

        # ---------------------------------------
        # 2. Prepare masks and centerness weights
        # ---------------------------------------

        valid_mask = (bev_seg_gt != 255).float()
        positive_mask = (bev_seg_gt == 1).float()

        safe_seg_gt = torch.where(
            valid_mask.bool(),
            bev_seg_gt,
            torch.zeros_like(bev_seg_gt)
        )

        centerness = self.bev_centerness_weights.to(
            device=pred.device,
            dtype=pred.dtype
        )

        seg_weight_map = centerness * valid_mask

        # ----------------------------------------
        # 3. BEV segmentation BCE with centerness
        # ----------------------------------------
        
        bce_map = self.loss_bce_logits(
            pred,
            safe_seg_gt,
            reduction_override='none'
        )

        loss_seg_bce = (
            (bce_map * seg_weight_map).sum()
            / valid_mask.sum().clamp_min(1.0)
        )

        # --------------------------------------------
        # 4. BEV segmentation Soft IoU with centerness
        # --------------------------------------------

        prob = torch.sigmoid(pred)

        intersection = (
            seg_weight_map * prob * safe_seg_gt
        ).sum(dim=(1, 2, 3))

        union = (
            seg_weight_map * (
                prob + safe_seg_gt - prob * safe_seg_gt
            )
        ).sum(dim=(1, 2, 3))

        eps = 1e-6

        iou = (intersection + eps) / (union + eps)

        loss_seg_iou = (1.0 - iou).mean()

        loss_seg = loss_seg_bce + loss_seg_iou

        # ------------------------------
        # 5. BEV instance embedding loss
        # ------------------------------

        loss_emb = self.loss_push_pull(
            emb,
            bev_instance_gt
        )

        # -------------------
        # 6. BEV offset loss
        # -------------------
        positive_mask_2d = positive_mask.squeeze(1).to(
            device=pred.device,
            dtype=pred.dtype
        )

        regression_weight = (
            positive_mask_2d * centerness.squeeze(1)
        )

        offset_loss_map = self.loss_bce_logits_offset(
            offset_y.squeeze(1),
            bev_offset_gt.squeeze(1),
            reduction_override='none'
        )

        loss_offset = (
            offset_loss_map * regression_weight
        ).mean().unsqueeze(0)

        # -------------------
        # 7. BEV height loss 
        # -------------------

        safe_z_gt = torch.where(
            valid_mask.bool(),
            bev_z_gt,
            torch.zeros_like(bev_z_gt)
        )

        z_pred_masked = safe_seg_gt * z

        z_loss_map = self.loss_mse(
            z_pred_masked.squeeze(1),
            safe_z_gt.squeeze(1),
            reduction_override='none'
        )

        z_weight = (
            centerness * valid_mask
        ).squeeze(1)

        loss_z = (
            z_loss_map * z_weight
        ).mean().unsqueeze(0)
        
        # ---------------------
        # 8. Combine BEV losses
        # ---------------------

        loss_total = (
            self.bev_loss_seg_weight * loss_seg
            + self.bev_loss_embed_weight * loss_emb
        ).unsqueeze(0)

        loss_offset = (
            self.bev_loss_offset_weight * loss_offset
        )

        loss_z = (
            self.bev_loss_z_weight * loss_z
        )

        # ---------------------------
        # 9. Front-view ground truth
        # ---------------------------

        fv_seg_gt = torch.stack([
            sample.image_gt_segment.sem_seg
            for sample in data_samples
        ])

        fv_instance_gt = torch.stack([
            sample.image_gt_instance.instance_seg
            for sample in data_samples
        ])

        # ---------------------
        # 10. Front-view losses
        # ---------------------

        loss_seg_2d = (
            self.loss_bce_logits(pred_2d, fv_seg_gt)
            + self.loss_soft_iou(
                torch.sigmoid(pred_2d),
                fv_seg_gt
            )
        )

        loss_emb_2d = self.loss_push_pull(
            emb_2d,
            fv_instance_gt
        )

        loss_total_2d = (
            self.fv_loss_seg_weight * loss_seg_2d
            + self.fv_loss_embed_weight * loss_emb_2d
        ).unsqueeze(0)

        # ------------------
        # 11. Return losses
        # ------------------

        losses['loss_total_bev'] = loss_total
        losses['loss_total_fv'] = loss_total_2d
        losses['loss_offset_bev'] = loss_offset
        losses['loss_z_bev'] = loss_z

        return losses

@MODELS.register_module()
class BEVLaneDetVoxUpscaledCenternessHeightAware(BEVLaneDetVoxUpscaledCenterness):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        self.height_branch = HeightBranch(in_channels=64, out_channels=28, hidden_channels=128, num_blocks=2)
    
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
        
        img_32_bev = self.ch_reduce(img)
        
        # height distribution
        h_dis = self.height_branch(img_32_bev)
        
        voxel_feats, voxel_mask = self.view_transformer(img_32_bev, vox_proj_idx, vox_valid_mask, h_dis)
        # B, C, Nx, Nz, Ny = voxel_feats.shape
        # bev_feats = masked_mean_height(voxel_feats, voxel_mask)
        
        bev_feats = self.learned_height_compressor(voxel_feats, voxel_mask)
        
        bev_feats = self.downscale(bev_feats)
        
        # bev_feats = self.spatial_relation_module(bev_feats)
        bev_feats = self.mlp_mixer(bev_feats)
        
        if self.training:
            return self.bev_lane_head(bev_feats), self.fv_lane_head(img)
        else:
            return self.bev_lane_head(bev_feats)



@MODELS.register_module()
class BEVLaneDetVoxUpscaledGPU(BEVLaneDetVoxUpscaled):
    """``BEVLaneDetVoxUpscaled`` with the voxel projection done on the GPU.

    Expects ``inputs`` to carry the per-sample calibration batched by
    ``CustomDataPreprocessorCalib`` (``voxel_calib_K``,
    ``voxel_calib_ground2cam``, ``voxel_calib_H_vc``,
    ``voxel_calib_feat_scale``) instead of precomputed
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
            inputs['voxel_calib_feat_scale'],
        )
        return super()._forward({
            'img': inputs['img'],
            'voxel_proj_index': vox_proj_idx,
            'voxel_valid_mask': vox_valid_mask,
        })
