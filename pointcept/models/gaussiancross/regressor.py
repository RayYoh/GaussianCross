import torch
from torch import nn
from timm.layers import trunc_normal_

from ..builder import MODELS


class MLP(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels=None,
        out_channels=None,
        drop=0.0,
    ):
        super().__init__()
        out_channels = out_channels or in_channels
        hidden_channels = hidden_channels or in_channels
        self.drop = nn.Dropout(drop)
        self.net = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(drop),
            nn.Linear(hidden_channels, out_channels),
            nn.Dropout(drop),
        )

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.net(x)
        return x


@MODELS.register_module()
class GaussianRegressor(nn.Module):
    def __init__(
        self,
        in_dim=96,
        hidden_size=256,
        scale_range=(0., 0.01),
        delta_range=0.1,
        feat_dim=None,
        feat_out_dim=768
    ):
        super().__init__()
        self.feat_dim = feat_dim
        self.out_dims = [3, 3, 3, 4, 1]
        if self.feat_dim is not None:
            self.out_dims.append(self.feat_dim)
            self.feat_expand = nn.Sequential(
                nn.Upsample(scale_factor=0.25, mode="bilinear"),
                nn.Conv2d(feat_dim, 256, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Upsample(scale_factor=0.25, mode="bilinear"),
                nn.Conv2d(256, feat_out_dim, kernel_size=1),
                nn.ReLU(inplace=True),
            )
        self.scale_range = scale_range
        self.delta_range = delta_range
        self.gs_head = MLP(in_dim, hidden_size, sum(self.out_dims))
        self.delta_act = nn.Tanh()
        self.color_act = nn.Sigmoid()
        self.scale_act = nn.Softplus(beta=100)
        self.opacity_act = nn.Sigmoid()


    def forward(self, grid_center, grid_feat):
        B, C = grid_feat.shape[:2]
        # (B, X*Y*Z, C)
        grid_feat = grid_feat.view(B, -1, C)
        feat = self.gs_head(grid_feat)
        if self.feat_dim is not None:
            delta, color, scale, rot, opacity, sem_feat = torch.split(feat, self.out_dims, dim=-1)
        else:
            delta, color, scale, rot, opacity = torch.split(feat, self.out_dims, dim=-1)
        delta = self.delta_act(delta) * self.delta_range
        # mean range: [-0.5, 0.5]
        points = torch.clamp(grid_center + delta, 0.0, 1.0)
        mean = points - 0.5
        color = self.color_act(color)
        # https://github.com/nerfstudio-project/gsplat/issues/248#issuecomment-2200427361
        scale = self.scale_act(scale) + 1e-4
        scale = torch.clamp_max(scale, self.scale_range[1])
        opacity = self.opacity_act(opacity)

        gaussian_dict = dict(
            mean=mean,
            color=color,
            scale=scale,
            rot=rot,
            opacity=opacity,
            sem_feat=sem_feat.float() if self.feat_dim is not None else None,
        )

        return gaussian_dict
