from mmengine.config import read_base

with read_base():
    from ..commons import *

# Stride of the backbone features the voxel projection samples
# (ResNet out_indices=(2, 3): stage 3, stride 16).
feat_downscale = 16

model = dict(
    type="BEVLaneDetVoxUpscaledGPU",
    # type="BEVLaneDetVoxUpscaledCenterness",
    # type="BEVLaneDetVoxUpscaledCenternessHeightAware",
    # init_cfg=dict(type='Pretrained', checkpoint='path/to/bevlanedet_checkpoint.pth'),
    data_preprocessor=dict(
        type='CustomDataPreprocessorCalib',
        # mean=[124.67  138.17 145.12]      # mean and std computed for Apollo
        # std=[56.87 58.62 62.50]
        mean=[123.675, 116.288, 103.53],    # mean and std of ImageNet
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_size_divisor=1
    ),
    backbone=dict(
        type="ResNet",
        depth=34,
        in_channels=3,
        num_stages=4,
        out_indices=(2, 3),
        norm_eval=False,
        init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet34'),
    ),
    view_transformer=dict(
        # V1 sampler ((2u + 1)/W - 1), matching the checkpoints trained with
        # BEVLaneDetVoxUpscaled. V2 (2u/W - 1) fixes a half-cell shift but
        # would need retraining.
        type="ExplicitVoxelProjectionBilinear",
        # type="ExplicitVoxelProjectionBilinearV2",
        # type="ExplicitVoxelProjectionBilinearHeightAware",
        z_range=z_range,
        roi_x=x_range,
        roi_y=y_range,
        grid_res=(meter_per_pixel, meter_per_pixel, meter_per_pixel),
    ),
    # GPU replacement for the Voxel_Generator_Cont transform (same grid settings)
    voxel_projection=dict(
        type="GPUVoxelProjection",
        z_range=z_range,
        roi_x=x_range,
        roi_y=y_range,
        grid_res=(meter_per_pixel, meter_per_pixel, meter_per_pixel),
        input_shape=input_shape,
        feat_downscale=feat_downscale,
    ),
    fv_lane_head=dict(
        type="FVLaneHead",
        output_size=output_2d_shape,
        input_channels=512,
        # input_channels=256,
        embed_net_cfg=dict(
            type="InstanceEmbedding",
            ci=32,
            co=2
        ),
        init_cfg=None
    ),
    bev_lane_head=dict(
        type="BEVLaneHeadVoxMod",
        output_size=bev_shape,
        # input_channels=64,
        input_channels=128,
        embed_net_cfg=dict(
            type="InstanceEmbeddingWithOffset",
            ci=64,
            co=2
        ),
        init_cfg=None
    ),
    loss_seg=dict(
        type='SegLoss',
        bce_loss=dict(
            type='CrossEntropyLoss',
            use_sigmoid=True,
            class_weight=[10.0],
            loss_weight=1.0
        ),
        iou_loss=dict(
            type='SoftIOULoss',
            ignore_index=255,
            eps=1e-6
        )
    ),
    loss_embed=dict(
        type='NDPushPullLoss',
        var_weight=1.0,
        dist_weight=1.0,
        margin_var=1.0,
        margin_dist=5.0,
        ignore_label=200
    ),
    loss_offset=dict(
        type='CrossEntropyLoss',
        use_sigmoid=True,
        loss_weight=1.0
    ),
    loss_z=dict(
        type='MSELoss',
        reduction='mean',
        loss_weight=1.0
    ),
    # loss weights
    bev_loss_seg_weight=3,
    bev_loss_embed_weight=0.5,
    bev_loss_offset_weight=60,
    bev_loss_z_weight=30,
    fv_loss_seg_weight=3,
    fv_loss_embed_weight=0.5,
    bb_out_ch=512,      # depends on backbone's (resnet) "out_indices" parameter
                        # [64, 128, 256, 512] for out_indices (0, 1, 2, 3)
    # bev_feat_ch=int(64*((2*z_range)/meter_per_pixel)),
    bev_feat_ch=128,
)