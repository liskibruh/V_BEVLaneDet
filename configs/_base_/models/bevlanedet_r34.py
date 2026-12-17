from mmengine.config import read_base

with read_base():
    from ..commons import *

# Stride of the backbone features the view transformer reads
# (ResNet out_indices=(3,): stage 4, stride 32).
feat_downscale = 32

model = dict(
    type="BEVLaneDet",
    # init_cfg=dict(type='Pretrained', checkpoint='path/to/bevlanedet_checkpoint.pth'),
    data_preprocessor=dict(
        type='CustomDataPreprocessor',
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
        out_indices=(3,),  # only last stage features
        norm_eval=False,
        init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet34'),
    ),
    s32_view_transformer=dict(
        type="FCTransform_",
        image_featmap_size=(512, input_shape[0]//feat_downscale, input_shape[1]//feat_downscale),
        space_featmap_size=(256, 25, 5),
        init_cfg=None
    ),
    s64_view_transformer=dict(
        type="FCTransform_",
        image_featmap_size=(1024, input_shape[0]//(feat_downscale*2), input_shape[1]//(feat_downscale*2)),
        space_featmap_size=(256, 25, 5),
        init_cfg=None
    ),
    fv_lane_head=dict(
        type="FVLaneHead",
        output_size=output_2d_shape,
        input_channels=512,
        embed_net_cfg=dict(
            type="InstanceEmbedding",
            ci=32,
            co=2
        )
    ),
    bev_lane_head=dict(
        type="BEVLaneHead",
        output_size=bev_shape,
        input_channels=512,
        embed_net_cfg=dict(
            type="InstanceEmbeddingWithOffset",
            ci=64,
            co=2
        )
    ),
    # lane_head=dict(
    #     fv_lane_head=dict(
    #         type="FVLaneHead",
    #         output_size=output_2d_shape,
    #         input_channels=512,
    #         embed_net_cfg=dict(
    #             type="InstanceEmbedding",
    #             ci=32,
    #             co=2
    #         )
    #     ),
    #     bev_lane_head=dict(
    #         type="BEVLaneHead",
    #         output_size=bev_shape,
    #         input_channels=512,
    #         embed_net_cfg=dict(
    #             type="InstanceEmbedding_offset_y_z",
    #             ci=64,
    #             co=2
    #         )
    #     )
    # ),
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
    bb_out_ch=512,      # depends on backbone's (resenet) "out_indices" parameter
                        # [64, 128, 256, 512] for out_indices (0, 1, 2, 3)
)