import torch
from torch import nn

from mmcv.cnn import ConvModule, build_conv_layer
from mmengine.model import BaseModule, Sequential


class Residual(nn.Module):
    def __init__(self, module, downsample=None):
        super().__init__()
        self.module = module
        self.downsample = downsample
        self.relu = nn.ReLU()

    def forward(self, x):
        identity = x
        out = self.module(x)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity

        return self.relu(out)


class MeanHeightCompression(nn.Module):
    def __init__(self, channels=64, out_channels=128, num_z=28):
        super().__init__()
        self.channel_mix=ConvModule(
            in_channels=channels + num_z,
            out_channels=out_channels,
            kernel_size=1,
            bias=False,
            norm_cfg=dict(type='BN'),
            act_cfg=dict(type='ReLU'),
            inplace=True
        )
    
    def forward(self, voxel_feats, voxel_mask):
        
        mask = voxel_mask.to(
            device=voxel_feats.device,
            dtype=voxel_feats.dtype
        )
        
        # masked mean over the height axis (dim 3 of (B, C, Nx, Nz, Ny)):
        # average only the valid voxels of each column; columns with no valid
        # voxel give 0 (clamp avoids dividing by zero).
        feats = (voxel_feats * mask).sum(dim=3)
        num_valid = mask.sum(dim=3).clamp_min(1.0)      # (B, 1, Nx, Ny)
        feats = feats / num_valid

        mask_channels = mask[:, 0].permute(0, 2, 1, 3).contiguous()
        feats = torch.cat([feats, mask_channels], dim=1)
        
        return self.channel_mix(feats)


class ReshapeHeightCompression(nn.Module):
    def __init__(self, channels=64, out_channels=64, num_z=28):
        super().__init__()
        self.compress=ConvModule(
            in_channels=channels * num_z + num_z,
            out_channels=out_channels,
            kernel_size=1,
            bias=False,
            norm_cfg=dict(type='BN'),
            act_cfg=dict(type='ReLU'),
            inplace=True
        )

    def forward(self, voxel_feats, voxel_mask):

        B, C, Nx, Nz, Ny = voxel_feats.shape

        mask = voxel_mask.to(
            device=voxel_feats.device,
            dtype=voxel_feats.dtype
        )

        feats = voxel_feats * mask
        feats = feats.permute(0, 1, 3, 2, 4).contiguous()
        feats = feats.reshape(B, C*Nz, Nx, Ny)

        mask_channels = mask[:, 0].permute(0, 2, 1, 3).contiguous()
        feats = torch.cat([feats, mask_channels], dim=1)

        return self.compress(feats)


class MLPMixer(nn.Module):
    def __init__(self, in_shape, in_ch=128, token_mlp_dim=600, ch_mlp_ratio=4, dropout_prob=0):
        super().__init__()

        num_tokens = in_shape[0] * in_shape[1]
        channel_mlp_dim = in_ch * ch_mlp_ratio

        self.ln1 = nn.LayerNorm(in_ch)

        self.token_mlp = nn.Sequential(
            nn.Linear(num_tokens, token_mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(token_mlp_dim, num_tokens),
            nn.Dropout(dropout_prob)
        )

        self.ln2 = nn.LayerNorm(in_ch)

        self.channel_mlp = nn.Sequential(
            nn.Linear(in_ch, channel_mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(channel_mlp_dim, in_ch),
            nn.Dropout(dropout_prob)
        )

    def forward(self, x):
        B, C, H, W = x.shape

        x = x.flatten(2).transpose(1, 2) # (B, C, H, W) -> (B, C, H * W) -> (B, N, C)
        y = self.ln1(x)
        y = y.transpose(1, 2) # (B, N, C) -> (B, C, N)
        y = self.token_mlp(y)
        y = y.transpose(1, 2) # (B, C, N) -> (B, N, C)

        x = x + y

        y = self.ln2(x)
        y = self.channel_mlp(y)
        x = x + y

        x = x.transpose(1, 2).reshape(B, C, H, W)

        return x

class HeightBranch(BaseModule):
    """
    Implementation based on HeightBranch in https://github.com/Zhou-Renjie/HeightAware-BEV/blob/main/nets/segnet.py#L224
    """
    def __init__(self,
                 in_channels,
                 out_channels,
                 hidden_channels=128,
                 num_blocks=2):
        super().__init__()
        
        self.conv_bn_gelu1 = ConvModule(
            in_channels=in_channels,
            out_channels=hidden_channels,
            kernel_size=3,
            padding=1,
            bias=False,
            norm_cfg=dict(type='BN'),
            act_cfg=dict(type='GELU')
        )
        
        self.residual_blocks = Sequential(
            *[
                Residual(
                module = Sequential(
                    ConvModule(
                        in_channels=hidden_channels,
                        out_channels=hidden_channels,
                        kernel_size=3,
                        padding=1,
                        bias=False,
                        norm_cfg=dict(type='BN'),
                        act_cfg=dict(type='GELU')
                    ),
                    ConvModule(
                        in_channels=hidden_channels,
                        out_channels=hidden_channels,
                        kernel_size=3,
                        padding=1,
                        norm_cfg=dict(type='BN'),
                        act_cfg=None
                    )
                )
            )
            for _ in range(num_blocks)
            ]
        )
        
        self.height_net = Sequential(
            build_conv_layer(
                dict(type='Conv2d'),
                in_channels=hidden_channels,
                out_channels=out_channels + 1,
                kernel_size=1
            ),
            nn.Softmax(dim=1)
        )
    
    def forward(self, x):
        out = self.conv_bn_gelu1(x)
        out = self.residual_blocks(out)
        out = self.height_net(out)
        return out