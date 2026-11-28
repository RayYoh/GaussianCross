from collections.abc import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter

from pointcept.models.builder import MODELS, build_model
from pointcept.models.utils import offset2batch
EPS = 1e-8


@MODELS.register_module()
class GaussianCross(nn.Module):
    def __init__(
        self,
        backbone,
        projection,
        regressor,
        loss_weights,
        grid_shape=64,
        grid_size=0.02,
        backbone_out_channels=96,
        pool_type="mean",
        bg_color=0.0,
        opacity_thr=0.3,
        use_depth=False,
        semantic=None,
    ):
        super().__init__()
        self.grid_shape = (
            tuple(grid_shape) if isinstance(grid_shape, Sequence) else (grid_shape,) * 3
        )
        self.grid_size = grid_size
        self.pool_type = pool_type

        self.backbone = build_model(backbone)
        self.proj_net = build_model(projection)
        self.regressor = build_model(regressor)
        self.loss_weights = loss_weights
        self.backbone_out_channels = backbone_out_channels
        self.bg_color = bg_color
        self.opacity_thr = opacity_thr
        self.use_depth = use_depth
        self.semantic = semantic

        self.use_semantic = (
            self.semantic.get("use_semantic", True)
            if self.semantic is not None
            else False
        )
        if self.use_semantic:
            self.load_semantic_model()

    def train(self, mode=True):
        super().train(mode)
        if self.use_semantic:
            self.radio.eval()
        return self

    @torch.no_grad()
    def load_semantic_model(self):
        if self.semantic.type != "radio":
            raise ValueError(f"Unsupported semantic model type: {self.semantic.type}")
        self.radio = torch.hub.load(
            "NVlabs/RADIO",
            "radio_model",
            version=self.semantic.version,
            trust_repo=True,
        )
        self.radio.eval().requires_grad_(False)

    @torch.no_grad()
    def extract_semantic(self, data_dict):
        assert self.use_semantic
        rgb = data_dict["rgb"].clone()
        B, V, H, W, C = rgb.shape
        rgb = rgb.view(-1, H, W, C).permute(0, 3, 1, 2).contiguous()
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            _, sem_feat = self.radio(rgb, feature_fmt='NCHW')
        sem_feat = sem_feat.to(torch.float32)
        # B, V, 768, H//16, W//16
        sem_feat = sem_feat.view(B, V, -1, H // 16, W // 16)
        return sem_feat

    def extract_feature(self, data_dict):
        data_dict["coords_feat"] = self.backbone(data_dict)
        return data_dict

    def to_dense(self, data_dict):
        coords = data_dict["coord"]
        coords_feat = data_dict["coords_feat"]
        offset = data_dict["offset"]
        batch = offset2batch(offset)
        device = coords_feat.device

        B = batch[-1].tolist() + 1
        c_dim = coords_feat.shape[1]
        grid_shape = torch.tensor(self.grid_shape).to(device)

        fea_grid = torch.zeros(
            (B, torch.prod(grid_shape), c_dim),
        ).to(coords_feat)
        # average pooling each tensor to out_resolution
        for i in range(len(offset)):
            start, end = offset[i - 1] * int(i != 0), offset[i]
            coord, feat = coords[start:end], coords_feat[start:end]
            coord = (coord // self.grid_size).int()
            current_resolution = int(data_dict["resolution"][i] + 1)
            if current_resolution >= min(self.grid_shape):  # downsample, pooling
                # define the index of the grid of the current tensor
                grid_index = (
                    coord
                    // (
                        current_resolution
                        / torch.FloatTensor(self.grid_shape).to(device)
                    )
                ).long()
                grid_index = (
                    grid_index[:, 0:1] * self.grid_shape[1] * self.grid_shape[2]
                    + grid_index[:, 1:2] * self.grid_shape[2]
                    + grid_index[:, 2:3]
                )
                # average the features to the grid according to the grid index
                fea_grid[i] = scatter(
                    feat, grid_index, dim=0, reduce=self.pool_type, out=fea_grid[i]
                )
            elif current_resolution <= min(self.grid_shape):  # upsample, resize
                grid_index = (
                    coord[:, 0:1] * current_resolution**2
                    + coord[:, 1:2] * current_resolution
                    + coord[:, 2:3]
                ).long()
                dense_tensor = torch.zeros(
                    (current_resolution**3, c_dim),
                    device=device,
                )
                dense_tensor = (
                    scatter(
                        feat, grid_index, dim=0, reduce=self.pool_type, out=dense_tensor
                    )
                    .view(
                        1,
                        current_resolution,
                        current_resolution,
                        current_resolution,
                        c_dim,
                    )
                    .permute(0, 4, 3, 2, 1)
                )
                fea_grid[i] = (
                    F.interpolate(
                        dense_tensor, size=self.grid_shape[::-1], mode="trilinear"
                    )
                    .permute(0, 4, 3, 2, 1)
                    .contiguous()
                    .view(np.prod(self.grid_shape), c_dim)
                )
        return fea_grid.view(B, *self.grid_shape, c_dim)

    @torch.no_grad()
    def to_unit_cube(self, data_dict, z_level=-0.5):
        batch_coords = data_dict["coord"].clone()
        batch_offsets = data_dict["offset"]
        B = len(batch_offsets)
        device = batch_coords.device
        data_dict["pc_scale"] = torch.ones_like(data_dict["depth_scale"])
        data_dict["pc_range"] = torch.ones((B, 2, 3), device=device)

        for b_idx in range(B):
            start, end = (
                batch_offsets[b_idx - 1] * int(b_idx != 0),
                batch_offsets[b_idx]
            )
            coords = batch_coords[start:end]

            pc_min = coords.min(dim=0)[0]
            pc_max = coords.max(dim=0)[0]
            pc_range = torch.stack([pc_min, pc_max], dim=0)

            # get center and scale
            loc = (pc_range[0] + pc_range[1]) / 2  # center
            scale = 1.0 / (pc_range[1] - pc_range[0]).max()
            tmp_coords = (coords - loc.reshape(-1, 3)) * scale
            z_min = tmp_coords[:, 2].min()
            # create first transalte matrix
            S_loc = torch.eye(4, device=device)
            S_loc[:-1, -1] = -loc
            # create scale mat
            S_scale = torch.diag(torch.tensor([scale, scale, scale, 1.0], device=device))
            # create last translate matrix
            S_loc2 = torch.eye(4, device=coords.device)
            S_loc2[2, -1] = -z_min + z_level
            S = S_loc2 @ S_scale @ S_loc
            # transform points
            stack = torch.column_stack(
                (coords, torch.ones(coords.shape[0], device=device))
            )
            coords = torch.mm(S, stack.T).T[:, :3]
            coords = torch.clamp(coords, -0.5, 0.5).float()

            # transform cameras parameters, K, R, T
            pose = torch.zeros(
                (data_dict["extrinsic"][b_idx].shape[0], 4, 4),
                device=device,
            )  # V, 4, 4
            pose[:, :, :] = data_dict["extrinsic"][b_idx]
            pose[:, 3, 3] = 1
            for v_idx in range(
                (data_dict["extrinsic"][b_idx].shape[0])
            ):  # for each camera
                cam_pose = torch.mm(
                    pose[v_idx, :, :], torch.linalg.inv(S.float())
                )  # 4, 4
                data_dict["extrinsic"][b_idx][v_idx, :, :] = cam_pose

            # records scale
            data_dict["depth_scale"][b_idx] *= scale
            # record PC size
            data_dict["pc_scale"][b_idx] = (pc_range[1] - pc_range[0]).max()
            # re-compute pc_range
            data_dict["pc_range"][b_idx] = torch.stack(
                [coords.min(dim=0)[0], coords.max(dim=0)[0]]
            )

            # to grid resolution
            coords = (coords + 0.5) * data_dict["pc_scale"][b_idx]
            data_dict["pc_range"][b_idx] = (
                data_dict["pc_range"][b_idx] + 0.5
            ) * data_dict["pc_scale"][b_idx]

            data_dict["coord"][start:end] = coords

        return data_dict

    def grid_sample(self, data_dict):
        data_dict["pc_range"] = (data_dict["pc_range"] // self.grid_size).int()
        data_dict["resolution"] = (
            data_dict["pc_range"][:, 1] - data_dict["pc_range"][:, 0]
        ).max(dim=1)[0].int() + 1
        return data_dict

    def grid_center(self, grid_feat):
        B, X, Y, Z, C = grid_feat.shape
        device = grid_feat.device

        vx = torch.arange(X, device=device) + 0.5
        vy = torch.arange(Y, device=device) + 0.5
        vz = torch.arange(Z, device=device) + 0.5

        xx, yy, zz = torch.meshgrid(vx, vy, vz, indexing="ij")
        # normalize to [0, 1]
        xx, yy, zz = xx / X, yy / Y, zz / Z
        grid_center = torch.stack((xx, yy, zz), dim=-1).reshape(-1, 3)
        # (B, X*Y*Z, 3)
        grid_center = grid_center.unsqueeze(0).expand(B, -1, -1)

        return grid_center

    def prepare_grid(self, data_dict):
        data_dict = self.grid_sample(data_dict)
        grid_feat = self.to_dense(data_dict)
        grid_center = self.grid_center(grid_feat)
        grid_feat = grid_feat.permute(0, 4, 3, 2, 1).contiguous()
        grid_feat = self.proj_net(grid_feat) # (B, C, Z, Y, X)
        # (B, C, Z, Y, X) -> (B, X, Y, Z, C)
        grid_feat = grid_feat.permute(0, 4, 3, 2, 1).contiguous()
        return grid_feat, grid_center

    @torch.amp.autocast('cuda', enabled=False)
    def render(self, idx, filter_dict, data_dict):
        import gsplat

        rgbs = data_dict["rgb"].float()[idx]  # n, h, w, 3
        intrinsics = data_dict["intrinsic"].float()[idx]
        extrinsics = data_dict["extrinsic"].float()[idx]

        V, H, W = rgbs.shape[:-1]
        assert len(intrinsics.shape) == 2
        K = intrinsics[:3, :3]
        K = K.unsqueeze(0).expand(V, -1, -1)

        # w2c metrix
        # https://github.com/nerfstudio-project/gsplat/issues/162#issuecomment-2056485663
        viewmat = []
        for v_idx in range(V):
            RT = extrinsics[v_idx]
            viewmat.append(RT)
        viewmat = torch.stack(viewmat, dim=0)

        xyz = filter_dict["xyz"]
        if self.bg_color == 0.0:
            bg_color = torch.zeros(3, device=xyz.device)
        else: # white
            bg_color = torch.ones(3, device=xyz.device)

        render_mode = "RGB+ED" if self.use_depth else "RGB"
        if filter_dict["sem_feat"] is not None:
            input_feat = torch.cat([filter_dict["rgb"], filter_dict["sem_feat"]], dim=-1)
        else:
            input_feat = filter_dict["rgb"]
        renders, alpha, _ = gsplat.rasterization(
            means=filter_dict["xyz"],
            quats=filter_dict["rot"],
            scales=filter_dict["scale"],
            opacities=filter_dict["opacity"].squeeze(-1), # [N]
            colors=input_feat,
            viewmats=viewmat,
            Ks=K,
            width=W,
            height=H,
            near_plane=0.01,
            far_plane=100,
            render_mode=render_mode,
            packed=False,

        )
        rgb = renders[..., :3] + (1 - alpha) * bg_color
        rgb = torch.clamp(rgb, 0.0, 1.0)
        render_out = dict(rgb=rgb)
        if self.use_depth:
            depth = renders[..., -1]

            min_vals = torch.amin(depth, dim=(1, 2), keepdim=True)
            max_vals = torch.amax(depth, dim=(1, 2), keepdim=True)
            depth = (depth - min_vals) / (max_vals - min_vals + EPS)
            render_out["depth"] = depth

        if self.use_semantic:
            feat = renders[..., 3:3+filter_dict["sem_feat"].shape[-1]]
            render_out["feat"] = feat.permute(0, 3, 1, 2).contiguous()


        return render_out

    def render_func(self, gaussian_dict, data_dict):
        means = gaussian_dict["mean"].float()
        colors = gaussian_dict["color"].float()
        scales = gaussian_dict["scale"].float()
        rots = gaussian_dict["rot"].float()
        opacities = gaussian_dict["opacity"].float()
        sem_feats = gaussian_dict["sem_feat"]

        B = means.shape[0]
        batch_render_out = []
        for b_idx in range(B):
            opacity = opacities[b_idx]

            mask = opacity.squeeze(-1) > self.opacity_thr
            xyz = means[b_idx][mask]
            rgb = colors[b_idx][mask]
            scale = scales[b_idx][mask]
            rot = rots[b_idx][mask]
            opacity = opacities[b_idx][mask]
            sem_feat = sem_feats[b_idx][mask] if self.use_semantic else None

            filter_dict = dict(
                xyz=xyz,
                rgb=rgb,
                scale=scale,
                rot=rot,
                opacity=opacity,
                sem_feat=sem_feat,
            )

            render_out = self.render(b_idx, filter_dict, data_dict)
            batch_render_out.append(render_out)

        render_out = dict()
        for k in batch_render_out[0].keys():
            render_out[k] = torch.stack([v[k] for v in batch_render_out], dim=0)
        return render_out

    def render_loss(self, render_out, data_dict):
        loss_dict = dict()
        pred_rgb, gt_rgb = render_out["rgb"], data_dict["rgb"]
        loss_rgb = F.l1_loss(pred_rgb, gt_rgb)
        psnr = 20.0 * torch.log10(1.0 / (pred_rgb - gt_rgb).pow(2).mean().sqrt())
        loss_dict["rgb_loss"] = loss_rgb * self.loss_weights["rgb_loss"]
        loss_dict["psnr"] = psnr

        if self.use_depth:
            pred_depth, gt_depth = render_out["depth"], data_dict["depth"]
            masks = gt_depth > 0.0
            for b_idx in range(gt_depth.shape[0]):
                for v_idx in range(gt_depth.shape[1]):
                    depth = gt_depth[b_idx, v_idx]
                    mask = masks[b_idx, v_idx]
                    depth = depth * mask.float() * data_dict["depth_scale"][b_idx].float()
                    depth_min, depth_max = depth[mask].min(), depth[mask].max()
                    depth[mask] = (depth[mask] - depth_min) / (depth_max - depth_min)
                    gt_depth[b_idx, v_idx] = depth
            loss_depth = torch.sum(
                masks * torch.abs(pred_depth - gt_depth)
            ) / torch.clamp(masks.sum(), min=1.0)
            loss_dict["depth_loss"] = loss_depth * self.loss_weights["depth_loss"]

        if self.use_semantic:
            feat = render_out["feat"]
            B, V, C, H, W = feat.shape
            feat = feat.view(B * V, C, H, W)
            gt_feat = self.extract_semantic(data_dict)
            fH, fW = gt_feat.shape[-2:]
            assert fH == H // 16 and fW == W // 16
            pred_feat = self.regressor.feat_expand(feat)
            pred_feat = pred_feat.view(B, V, -1, fH, fW)
            loss_feat = (1 - F.cosine_similarity(pred_feat, gt_feat, dim=1)).mean()
            loss_dict["feat_loss"] = loss_feat * self.loss_weights["feat_loss"]

        loss = sum(_value for _key, _value in loss_dict.items() if "loss" in _key)
        return loss, loss_dict

    def forward(self, data_dict):
        data_dict = self.extract_feature(data_dict)
        data_dict = self.to_unit_cube(data_dict)
        grid_feat, grid_center = self.prepare_grid(data_dict)
        gaussian_dict = self.regressor(grid_center, grid_feat)
        render_out = self.render_func(gaussian_dict, data_dict)
        loss, loss_dict = self.render_loss(render_out, data_dict)
        return dict(loss=loss, **loss_dict)
