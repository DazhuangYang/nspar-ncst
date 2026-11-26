"""Read SPARD RGB-D sequences and normalize them to the scene bounds."""
# Modified for the NSPAR-NCST RGB-D pipeline. See THIRD_PARTY_NOTICES.md for NICE-SLAM attribution.

from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset
from tqdm import tqdm

from src.utils.motion_blur import motion_blur
from src.utils.noise import generate_mask2


def readEXR_onlydepth(filename):
    """
    Read depth data from EXR image file.

    Args:
        filename (str): File path.

    Returns:
        Y (numpy.array): Depth buffer in float32 format.
    """
    import Imath
    import OpenEXR as exr

    pt = Imath.PixelType(Imath.PixelType.FLOAT)
    exrfile = exr.InputFile(filename)
    try:
        header = exrfile.header()
        channel = 'FinalImageMovieRenderQueue_WorldDepth.R'
        if channel not in header['channels']:
            raise ValueError(f"Missing depth channel {channel} in {filename}")
        dw = header['dataWindow']
        sz = (dw.max.y - dw.min.y + 1, dw.max.x - dw.min.x + 1)
        depth = np.frombuffer(exrfile.channel(channel, pt), dtype=np.float32).reshape(sz)
    finally:
        exrfile.close()
    return depth


def read_trajectory(path, shift, scale):
    with open(path, "r") as file:
        tra_txt = file.read()
    x_value = []
    y_value = []
    z_value = []
    pitch_value = []
    yaw_value = []
    roll_value = []
    tra_ls = tra_txt.strip().split("\n")
    for tra_l in tra_ls:
        val = tra_l.split()
        x_value.append(float(val[0].split("=")[1])/100)
        y_value.append(float(val[1].split("=")[1])/100)
        z_value.append(float(val[2].split("=")[1])/100)
        pitch_value.append(float(val[3].split("=")[1]))
        yaw_value.append(float(val[4].split("=")[1]))
        roll_value.append(float(val[5].split("=")[1]))

    # Convert Unreal pitch/roll signs, then permute both camera and world axes.
    pitch_value = [-i for i in pitch_value]
    roll_value = [-i for i in roll_value]
    tra_eul = np.array([roll_value, pitch_value, yaw_value]).T
    tra_rot = Rotation.from_euler('xyz', tra_eul, degrees=True).as_matrix()
    tra_T = np.concatenate([tra_rot, np.array([x_value, y_value, z_value]).T[:, :, None]], axis=2)
    tra_T = np.concatenate([tra_T, np.array([0, 0, 0, 1]).reshape(1, 1, 4).repeat(tra_T.shape[0], axis=0)], axis=1)
    tra_T = np.concatenate([tra_T[:, :, 1:2], - tra_T[:, :, 2:3], tra_T[:, :, 0:1], tra_T[:, :, 3:4]], axis=2)
    tra_T = np.concatenate([tra_T[:, 1:2, :], - tra_T[:, 2:3, :], tra_T[:, 0:1, :], tra_T[:, 3:4, :]], axis=1)

    tra_T = torch.from_numpy(tra_T).float()
    tra_T[:,:3, 3] = tra_T[:,:3, 3] - shift
    tra_T[:,:3, 3] /= 2*scale

    return tra_T


class SDataset(Dataset):
    def __init__(self, cfg, slam, build_reference=True):
        self.scale = slam.scale
        self.H, self.W = slam.H, slam.W
        self.fx, self.fy, self.cx, self.cy = slam.fx, slam.fy, slam.cx, slam.cy
        root = Path(slam.input)
        real = cfg.get('real', False)
        colors = sorted((root / 'color').glob('*.png' if real else '*.jpg'))
        depths = sorted((root / 'depth').glob('*.tiff' if real else '*.exr'))
        if not colors or len(colors) != len(depths):
            raise ValueError(f"Expected paired {'PNG/TIFF' if real else 'JPEG/EXR'} frames in {root}/color and {root}/depth, found {len(colors)} and {len(depths)}.")
        try:
            self.c2w = read_trajectory(root / 'traj.txt', slam.shift, slam.scale)
        except (IndexError, ValueError) as exc:
            raise ValueError("Expected six space-separated name=value fields per trajectory row (X Y Z Pitch Yaw Roll).") from exc
        if len(self.c2w) != len(colors):
            raise ValueError(f"Found {len(self.c2w)} trajectory rows for {len(colors)} RGB-D pairs.")

        self.color, self.depth = [], []
        for color_path, depth_path in tqdm(zip(colors, depths), total=len(colors), desc='Reading RGB-D'):
            rgb = cv2.imread(str(color_path))
            if rgb is None:
                raise ValueError(f"Could not read {color_path}")
            if real:
                depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
                if depth is None or depth.dtype != np.float32:
                    raise ValueError(f"Expected a single-channel float32 TIFF in metres at {depth_path}")
            else:
                depth = readEXR_onlydepth(str(depth_path)).astype(np.float32) / slam.depth_scale
            if depth.shape != (self.H, self.W):
                raise ValueError(f"Depth dimensions {depth.shape} at {depth_path} differ from the camera dimensions {(self.H, self.W)}.")
            rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB) / 255.0
            rgb = torch.from_numpy(cv2.resize(rgb, (self.W, self.H))).float()
            depth = torch.from_numpy(depth)
            depth /= 2 * self.scale
            depth[depth > slam.bound.max() * 4] = 0
            self.color.append(rgb)
            self.depth.append(depth)

        self.uv_mask = torch.stack(self.depth) > 1e-5
        kernel = np.ones((10, 10), np.uint8)
        for i, mask in enumerate(self.uv_mask):
            self.uv_mask[i] = torch.from_numpy(cv2.dilate(mask.numpy().astype(np.uint8), kernel, iterations=3).astype(bool))

        # Fuse the clean RGB-D reference before applying a robustness condition.
        self.reference_cloud = Path(slam.output) / 'gt.ply'
        if build_reference:
            self.get_mesh()
        self.uv_mask2 = None
        percent = cfg['data']['occlusion_percent']
        if percent:
            self.uv_mask2 = torch.stack([
                torch.from_numpy(generate_mask2(rgb.numpy(), mask.numpy(), None, percent))
                for rgb, mask in zip(self.color, self.uv_mask)
            ])
        length = cfg['data']['blur_length']
        if cfg['data'].get('blur_source') == 'cache':
            path = root / f'color_blur{length}.pth'
            cached = torch.load(path, map_location='cpu', weights_only=True)
            expected = (len(colors), self.H, self.W, 3)
            if not isinstance(cached, torch.Tensor) or cached.dtype != torch.float32 or tuple(cached.shape) != expected:
                raise ValueError(f'Expected a float32 RGB tensor of shape {expected} at {path}.')
            if not all(torch.isfinite(frame).all().item() for frame in cached):
                raise ValueError(f'Non-finite RGB values in {path}.')
            self.color = cached
        elif length:
            self.color = [torch.from_numpy(motion_blur(rgb.numpy() * 255, length)) / 255 for rgb in self.color]

    def __len__(self):
        return len(self.color)

    def __getitem__(self, idx):
        color_data = self.color[idx]
        depth_data = self.depth[idx]
        uv_mask = self.uv_mask[idx]
        c2w = self.c2w[idx].clone()
        return idx, color_data.contiguous(), depth_data.contiguous(), c2w, uv_mask

    def get_mesh(self):
        import open3d as o3d

        volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=0.0005,
            sdf_trunc=0.001,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
        for i in range(self.c2w.shape[0]):
            c2w = self.c2w[i].numpy()
            color = self.color[i].numpy()*255
            depth = self.depth[i].numpy()
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.asarray(color, order="C", dtype=np.uint8)), o3d.geometry.Image(depth), depth_scale=1, depth_trunc=2, convert_rgb_to_intensity=False)
            volume.integrate(rgbd, o3d.camera.PinholeCameraIntrinsic(self.W, self.H, self.fx, self.fy, self.cx, self.cy), np.linalg.inv(c2w))
        cloud = volume.extract_point_cloud()
        if cloud.is_empty() or not o3d.io.write_point_cloud(str(self.reference_cloud), cloud):
            raise ValueError('Reference fusion produced no point cloud. Check depth units, poses and scene bounds.')
