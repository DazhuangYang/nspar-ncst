# Modified for the NSPAR-NCST RGB-D pipeline. See THIRD_PARTY_NOTICES.md for NICE-SLAM attribution.
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet34, resnet18, mobilenet_v3_small, mnasnet0_5
from torch.cuda.amp import custom_fwd, custom_bwd
import numpy as np

import mathutils as mu
import matplotlib.pyplot as plt
# Copyright (c) Facebook, Inc. and its affiliates. All rights reserved.
# PyTorch3D rotation conversion, distributed under the BSD 3-Clause License.
def quaternion_to_matrix(quaternions):
    """
    Convert rotations given as quaternions to rotation matrices.

    Args:
        quaternions: quaternions with real part first,
            as tensor of shape (..., 4).

    Returns:
        Rotation matrices as tensor of shape (..., 3, 3).
    """
    r, i, j, k = torch.unbind(quaternions, -1)
    two_s = 2.0 / (quaternions * quaternions).sum(-1)

    o = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return o.reshape(quaternions.shape[:-1] + (3, 3))


def T2qt(tf, TQFlag = False, QaT = False):
    """
    Return the host-side quaternion and translation for a 4 x 4 transform.

    """
    if type(tf)  == torch.Tensor:
        if tf.get_device() != -1:
            tf = tf.detach().cpu()
        tf = tf.numpy()
    R, T = tf[:3, :3], tf[:3, 3]
    q = mu.Matrix(R).to_quaternion()
    if QaT:
        T = torch.from_numpy(T).float()
        q = np.array(q)
        q = torch.from_numpy(q).float()
        return q,T
    else:
        if TQFlag:
            tensor = np.concatenate([T, q], 0)
        else:
            tensor = np.concatenate([q, T], 0)
        tensor = torch.from_numpy(tensor).float()
        return tensor


def qt2T(qt, t = None, SE3Flag = False):
    """
    Convert quaternion and translation to transformation matrix.

    """
    N = len(qt.shape)
    if N == 1:
        qt = qt.unsqueeze(0)
        if t is not None:
            t = t.unsqueeze(0)
    if t is not None:
        q = qt
    else:
        q, t = qt[:, :4], qt[:, 4:]
    R = quaternion_to_matrix(q)
    RT = torch.cat([R, t.unsqueeze(-1)], 2)
    if SE3Flag:
        RT = torch.cat([RT, torch.tensor([0, 0, 0, 1]).float().unsqueeze(0).expand(RT.shape[0], 1, 4).to(RT.device)], 1)
    if N == 1:
        RT = RT.squeeze(0)
    return RT


def get_rays(H, W, fx, fy, cx, cy, c2w, device):
    """
    Get rays for a whole image.
    ray = o+td, o is origin, d is direction, t is a scalar.

    """
    if type(c2w) == np.ndarray:
        c2w = torch.from_numpy(c2w)
    i, j = torch.meshgrid(torch.linspace(0, W-1, W), torch.linspace(0, H-1, H))
    i = i.t()
    j = j.t()
    dirs = torch.stack([(i-cx)/fx, (j-cy)/fy, torch.ones_like(i)], -1).to(device)
    dirs = dirs.reshape(H, W, 1, 3)
    rays_d = torch.sum(dirs * c2w[:3, :3], -1)
    rays_o = c2w[:3, -1].expand(rays_d.shape)
    return rays_o, rays_d


def sample_uv(H0, H1, W0, W1, n, fx, fy, cx, cy, depth, color, device, inv_flag=True, gt_mask=None):
    """
    Sample n uv coordinates from the image region.

    """

    depth = depth[H0:H1, W0:W1]
    color = color[H0:H1, W0:W1]
    i, j = torch.meshgrid(torch.linspace(W0, W1-1, W1-W0).to(device), torch.linspace(H0, H1-1, H1-H0).to(device))
    i = i.t()
    j = j.t()

    if gt_mask is None:
        mask = depth > 1e-9
        if not inv_flag:
            mask = mask & (depth != depth.max())
    elif isinstance(gt_mask, str) and gt_mask == 'all':
        mask = True
    else:
        mask = gt_mask[H0:H1, W0:W1]

    i = i[mask].reshape(-1)
    j = j[mask].reshape(-1)
    if i.numel() == 0:
        raise ValueError("No pixels are available for ray sampling. Check positive depth, camera crop and occlusion.")
    ind = torch.randint(i.shape[0], (n,), device=device)
    ind = ind.clamp(0, i.shape[0])
    i = i[ind]
    j = j[ind]
    depth = depth[mask].reshape(-1)[ind]
    color = color[mask].reshape(-1, 3)[ind]

    dirs = torch.stack([(i-cx)/fx, (j-cy)/fy, torch.ones_like(i)], -1).to(device)

    dirs = dirs.reshape(-1, 1, 3)
    return i, j, depth, color, dirs


def get_samples(H0, H1, W0, W1, n, fx, fy, cx, cy, c2w, depth, color, device, gt_ft = None, inv_flag = True, gt_mask = None):
    """
    Get n rays from the image region

    """
    i, j, depth, color, dirs = sample_uv(H0, H1, W0, W1, n, fx, fy, cx, cy, depth, color, device, inv_flag, gt_mask)
    c2w = torch.from_numpy(c2w).to(device) if isinstance(c2w, np.ndarray) else c2w
    rays_d = torch.sum(dirs * c2w[:3, :3], -1)
    rays_o = c2w[:3, -1].expand(rays_d.shape)

    if gt_ft is None:
        return rays_o, rays_d, depth, color
    else:
        uv_pos = torch.stack([i * fx / cx,  j * fy / cy], dim = -1).unsqueeze(0).unsqueeze(0)
        f_proj = F.grid_sample(gt_ft, uv_pos, padding_mode='border', mode='bilinear', align_corners=True)
        return rays_o, rays_d, depth, color, f_proj


def creat3d_vec(start_points, end_points, ax, n_img, idx, output='.', c_num:int=0, c_start='b', view_angle=20, azimuth=30):
    """Draw the position and viewing direction of one trajectory frame."""
    assert start_points.shape == end_points.shape

    colors = np.zeros((n_img,3), dtype=np.uint8)
    colors[:,c_num] = np.linspace(0, 255, num=n_img, dtype=np.uint8)

    color = '#'
    for i in range(3):
        color += str(hex(colors[idx, i]))[-2:].replace('x', '0').upper()

    ax.plot3D([start_points[idx, 0], end_points[idx, 0]], [start_points[idx, 1], end_points[idx, 1]], [start_points[idx, 2], end_points[idx, 2]], color=color)
    ax.scatter3D([start_points[idx, 0]], [start_points[idx, 1]], [start_points[idx, 2]], c=c_start)

    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')

    ax.view_init(view_angle, azimuth)
    ax.set_title('coordinates-xyz')
    plt.savefig(f'{output}/3d_vec.png', dpi=300, bbox_inches='tight')


class ImageEncoder(nn.Module):
    def __init__(self, weights_path=None):
        super(ImageEncoder, self).__init__()
        self.resnet = resnet34(weights=None if weights_path else "IMAGENET1K_V1")
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, 5)
        if weights_path:
            self.resnet.load_state_dict(torch.load(weights_path, map_location='cpu', weights_only=True))
        self.resnet.avgpool = nn.Sequential()
        for param in self.resnet.parameters():
            param.requires_grad = False

    def forward(self, x):
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        feats1 = self.resnet.relu(x)

        feats2 = self.resnet.layer1(self.resnet.maxpool(feats1))
        feats3 = self.resnet.layer2(feats2)
        feats4 = self.resnet.layer3(feats3)

        latents = [feats1, feats2, feats3, feats4]

        latent_sz = latents[0].shape[-2:]
        for i in range(len(latents)):
            latents[i] = F.interpolate(
                latents[i], latent_sz, mode="bilinear", align_corners=True
            )

        latents = torch.cat(latents, dim=1)
        return latents


class ResNet18Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = resnet18(weights="IMAGENET1K_V1")
        self.model.fc = nn.Linear(self.model.fc.in_features, 5)
        self.model.avgpool = nn.Sequential()
        for param in self.model.parameters():
            param.requires_grad = False

    def forward(self, x):
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        feats1 = self.model.relu(x)
        feats2 = self.model.layer1(self.model.maxpool(feats1))
        feats3 = self.model.layer2(feats2)
        feats4 = self.model.layer3(feats3)

        latents = [feats1, feats2, feats3, feats4]
        latent_sz = latents[0].shape[-2:]
        for i in range(len(latents)):
            latents[i] = F.interpolate(
                latents[i], latent_sz, mode="bilinear", align_corners=True
            )
        latents = torch.cat(latents, dim=1)
        return latents


class MobileNetEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = mobilenet_v3_small(weights="IMAGENET1K_V1")
        self.model.classifier = nn.Sequential()
        for param in self.model.parameters():
            param.requires_grad = False

    def forward(self, x):
        features = []
        for i, layer in enumerate(self.model.features):
            x = layer(x)
            if i in [0, 1, 2, 3, 5]:
                features.append(x)
        target_size = features[0].shape[-2:]
        latents = []
        for feat in features:
            feat_resized = F.interpolate(
                feat, target_size, mode="bilinear", align_corners=True
            )
            latents.append(feat_resized)
        latents = torch.cat(latents, dim=1)
        return latents


class MnasNetEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = mnasnet0_5(weights="IMAGENET1K_V1")
        self.model.classifier = nn.Sequential()
        for param in self.model.parameters():
            param.requires_grad = False

    def forward(self, x):
        features = []
        for i, layer in enumerate(self.model.layers):
            x = layer(x)
            if i <2:
                features.append(x)
        target_size = features[0].shape[-2:]
        latents = []
        for feat in features:
            feat_resized = F.interpolate(
                feat, target_size, mode="bilinear", align_corners=True
            )
            latents.append(feat_resized)
        latents = torch.cat(latents, dim=1)
        return latents


class RepViTEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        import timm
        self.model = timm.create_model('repvit_m0_9.dist_300e_in1k' , out_indices=(0,1),features_only=True, pretrained=True)
        for param in self.model.parameters():
            param.requires_grad = False

    def forward(self, x):
        x = self.model.stem(x)
        feats1 = self.model.stages_0(x)
        latents = [x, feats1]

        target_size = latents[0].shape[-2:]
        for i in range(len(latents)):
            latents[i] = F.interpolate(
                latents[i], target_size, mode="bilinear", align_corners=True
            )
        latents = torch.cat(latents, dim=1)
        return latents


class TruncExp(torch.autograd.Function):
    @staticmethod
    @custom_fwd(cast_inputs=torch.float32)
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.exp(x)

    @staticmethod
    @custom_bwd
    def backward(ctx, dL_dout):
        x = ctx.saved_tensors[0]
        return dL_dout * torch.exp(x.clamp(-25, 25))


def make_encoder(config):
    name = config['encoder']
    if name == 'resnet34':
        return ImageEncoder(config['encoder_weights'])
    if name == 'resnet34-imagenet':
        return ImageEncoder()
    return {'resnet18': ResNet18Encoder, 'mobilenet': MobileNetEncoder,
            'mnasnet': MnasNetEncoder, 'repvit': RepViTEncoder}[name]()


def SE32se3(T):
    R = T[:3, :3]
    theta = torch.acos((torch.trace(R) - 1) / 2)

    # Handling zero rotation
    if theta == 0:
        w = torch.tensor([0, 0, 0], dtype=T.dtype, device=T.device)
        v = T[:3, 3]
        ksi = torch.cat((v, w))
    else:
        w = theta * (1 / (2 * torch.sin(theta)) * torch.tensor([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=T.dtype, device=T.device))
        wx = torch.tensor([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], dtype=T.dtype, device=T.device)
        t = T[:3, 3]
        # Computing the linear velocity 3 x 1 vector (expression from Ethan Eade's document)
        v = (torch.eye(3, dtype=T.dtype, device=T.device) - 0.5 * wx + ((1 / (theta ** 2)) * (1 - (theta * torch.sin(theta)) / (2 * (1 - torch.cos(theta)))) * (wx @ wx))) @ t
        ksi = torch.cat((v, w))

    return ksi
