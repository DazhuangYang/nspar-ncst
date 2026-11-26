"""Export the sequence camera poses and relative image paths as NeRF transforms."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import yaml

from src.datasets import read_trajectory


def colmap_to_nerf(c2w):
    c2w = c2w.clone()
    c2w[:3, 2] *= -1
    c2w[:3, 1] *= -1
    c2w = c2w[[1, 0, 2, 3], :]
    c2w[2, :] *= -1
    return c2w


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='RGB-D sequence directory')
    parser.add_argument('--output', required=True, type=Path, help='New transforms JSON path')
    parser.add_argument('--scale', type=float, default=1.0, help='Translation divisor is twice this scale')
    parser.add_argument('--depth-dir', default='depth_png', help='Directory of aligned TIFF images within the sequence')
    args = parser.parse_args()
    if args.scale <= 0:
        parser.error('--scale must be positive.')
    with (args.input / 'cam_info.yaml').open() as f:
        cam = yaml.safe_load(f)['cam']
    colors = sorted((args.input / 'color').glob('*.jpg')) or sorted((args.input / 'color').glob('*.png'))
    depths = sorted((args.input / args.depth_dir).glob('*.tiff'))
    poses = read_trajectory(args.input / 'traj.txt', torch.zeros(3), args.scale)
    if not colors or len(colors) != len(depths) or len(colors) != len(poses):
        parser.error('Expected one color image, one TIFF and one trajectory row per frame. Check --depth-dir.')
    frames = [
        dict(file_path=os.path.relpath(color, args.output.parent),
             depth_file_path=os.path.relpath(depth, args.output.parent),
             transform_matrix=colmap_to_nerf(pose).tolist())
        for color, depth, pose in zip(colors, depths, poses)
    ]
    result = dict(camera_angle_x=2*np.arctan(cam['W']/(2*cam['fx'])),
                  camera_angle_y=2*np.arctan(cam['H']/(2*cam['fy'])),
                  fl_x=cam['fx'], fl_y=cam['fy'], cx=cam['cx'], cy=cam['cy'],
                  w=cam['W'], h=cam['H'], frames=frames)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2)


if __name__ == '__main__':
    main()
