_base_ = ["../_base_/default_runtime.py"]

# misc custom setting
batch_size = 32  # bs: total bs in all gpus
num_worker = 2 * batch_size

mix_prob = 0.0
empty_cache = False
empty_cache_per_epoch = True
enable_amp = True
evaluate = False
find_unused_parameters = True

use_semantic = True
# model settings
model = dict(
    type="GaussianCross",
    backbone_out_channels=96,
    backbone=dict(
        type="SpUNet-v1m1",
        in_channels=6,
        num_classes=0,
        channels=(32, 64, 128, 256, 256, 128, 96, 96),
        layers=(2, 3, 4, 6, 2, 2, 2, 2),
    ),
    projection=dict(
        type="UNet3D-v1m2",
        in_channels=96,
        out_channels=128,
    ),
    regressor=dict(
        type="GaussianRegressor",
        in_dim=128,
        hidden_size=256,
        scale_range=(0.02, 0.01),
        delta_range=0.1,
        feat_dim=None if not use_semantic else 29,
    ),
    loss_weights=dict(
        depth_loss=1.0,
        rgb_loss=10.0,
        feat_loss=2.0,
    ),
    grid_shape=(128, 128, 32),
    bg_color=0.0,
    opacity_thr=0.3,
    semantic=dict(
        type="radio",
        use_semantic=use_semantic,
        version="radio_v2.5-b"
    ),
    use_depth=True,
)

# scheduler settings
epoch = 1200
optimizer = dict(type="AdamW", lr=0.002, weight_decay=0.05)
scheduler = dict(
    type="OneCycleLR",
    max_lr=optimizer["lr"],
    pct_start=0.05,
    anneal_strategy="cos",
    div_factor=10.0,
    final_div_factor=10000.0,
)

# dataset settings
num_cameras = 5
data = dict(
    train=dict(
        type="ScanNetRGBDDataset",
        split=["train", "val", "test"],
        data_root="data/scannet",
        rgb_root="data/scannet/rgbd",
        num_cameras=num_cameras,
        transform=[
            dict(type="ToTensor"),
            dict(type="CenterShift", apply_z=True, keys=["extrinsic",],),
            dict(type="RandomDropout", dropout_ratio=0.8, dropout_application_ratio=1.0,),
            dict(
                type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=1, keys=["extrinsic",],
            ),
            dict(
                type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="x", p=1, keys=["extrinsic",],
            ),
            dict(
                type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="y", p=1, keys=["extrinsic",],
            ),
            dict(type="RandomScale", scale=[0.9, 1.1], keys=["extrinsic",],),
            dict(type="RandomFlip", p=0.5, keys=["extrinsic",],),
            dict(
                type="GridSample",
                grid_size=0.02,
                hash_type="fnv",
                mode="train",
                return_grid_coord=True,
                keys=("coord", "color", "normal"),
            ),
            dict(type="CenterShift", apply_z=False, keys=["extrinsic",],),
            dict(type="NormalizeColor"),
            dict(type="ShufflePoint"),
            dict(
                type="Collect",
                keys=(
                    "coord",
                    "grid_coord",
                    "depth_scale",
                ),
                stack_keys=(
                    "intrinsic",
                    "extrinsic",
                    "rgb",
                    "depth",
                ),
                feat_keys=("color", "normal"),
            ),
        ],
        test_mode=False,
        loop=2,  # sampling weight
    ),
)

hooks = [
    dict(type="CheckpointLoader"),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="CustomInformationWriter", interval=50, key=("loss", "psnr")),
    dict(type="CheckpointSaver", save_freq=None),
]
