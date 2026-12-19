from mmengine.config import read_base

with read_base():
    from ..commons import *

data_root = "./data/Apollo_Sim_3D_Lane_Release/"
train_ann_path = "data_splits/standard/train.json"          # this is just the default path, overriden in main (root) configs (configs/bevlanedet/main_configs/*)
val_ann_path = "data_splits/standard/test.json"             # this is just the default path, overriden in main (root) configs (configs/bevlanedet/main_configs/*)

dataset = "ApolloSimDataset"

# virtual camera
vc_config = dict(
    use_virtual_cam=True,
    vc_height=1.7860000133514404,      # same as BEVLaneDet
    vc_pitch=0.04325083977888603,
    vc_intrinsic=[[2015., 0., 960.],
                [0., 2015., 540.],
                [0., 0., 1.]],
    vc_im_shape=(1920, 1080)           # (width, height)
)

albu_train_transforms = [
    dict(type="MotionBlur", p=0.2),
    dict(type="RandomBrightnessContrast"),
    dict(type="ColorJitter", p=0.1)
]

train_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(
        type="GenerateLaneTargets",
        x_range=x_range,
        y_range=y_range,
        meter_per_pixel=meter_per_pixel,
        vc_config=vc_config
        ),
    dict(type="VoxelCalibInfo"),
    dict(
        type="MultiTargetResize",
        image_size=input_shape,
        image_gt_size=output_2d_shape
        ),
    dict(
        type="Albu",
        transforms=albu_train_transforms,
        keymap={'img': 'image'}
        ),
    dict(type="PackLaneDataVoxCalib")
]

val_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(
        type="GenerateLaneTargets",     # warps the image into the virtual camera (GT targets unused at test time)
        x_range=x_range,
        y_range=y_range,
        meter_per_pixel=meter_per_pixel,
        vc_config=vc_config
        ),
    dict(type="VoxelCalibInfo"),
    dict(type="Resize", scale=(input_shape[1], input_shape[0]), keep_ratio=True),
    dict(type="PackLaneDataVoxCalib")
]

train_dataloader = dict(
    batch_size=4,
    num_workers=2,
    shuffle=True,
    dataset=dict(
        type=dataset,
        data_root=data_root,
        ann_file=train_ann_path,
        pipeline=train_pipeline,
    )
)

val_dataloader = dict(
    batch_size=4,
    num_workers=2,
    shuffle=False,
    dataset=dict(
        type=dataset,
        data_root=data_root,
        ann_file=val_ann_path,
        pipeline=val_pipeline,
    )
)

val_evaluator = dict(
    type="LaneEvalVis",
    post_conf=0.9,
    post_emb_margin=6.0,
    post_min_cluster_size=15,
    x_range=x_range,
    meter_per_pixel=meter_per_pixel,
    data_root=data_root,
    visualize=False,
    vis_max_num=1500,
)
