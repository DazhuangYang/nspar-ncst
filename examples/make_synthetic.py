"""Create a short RGB-D sequence and a reduced run configuration for a smoke test."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='New directory for the generated example')
    root = parser.parse_args().directory.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / 'color').mkdir()
    (root / 'depth').mkdir()
    h, w = 48, 64
    y, x = np.indices((h, w))
    poses = []
    for i in range(12):
        u = x + i // 3
        foreground = ((u - 34) / 21) ** 2 + ((y - 24) / 17) ** 2 < 1
        color = np.stack(((u * 5) % 256, (y * 7) % 256, ((u + y) * 3) % 256), axis=-1)
        color[~foreground] = 0
        depth = np.where(foreground, 0.39 + 0.012 * np.cos(u / 11), 0)
        if not cv2.imwrite(str(root / 'color' / f'{i:04d}.png'), color.astype(np.uint8)):
            raise OSError('Could not write the example PNG.')
        if not cv2.imwrite(str(root / 'depth' / f'{i:04d}.tiff'), depth.astype(np.float32)):
            raise OSError('Could not write the example TIFF.')
        poses.append(f'X=-40 Y={i * 0.1} Z=0 Pitch=0 Yaw=0 Roll=0')
    (root / 'traj.txt').write_text('\n'.join(poses) + '\n')
    camera = dict(H=h, W=w, fx=85., fy=85., cx=w/2, cy=h/2, depth_scale=100., crop_edge=0)
    scene = dict(real=True, cam=camera, bound=[[-0.5, 0.5]] * 3)
    (root / 'cam_info.yaml').write_text(yaml.safe_dump(scene))
    with (Path(__file__).resolve().parents[1] / 'config.yaml').open() as f:
        cfg = yaml.safe_load(f)
    cfg['data'].update(input='.', output='../smoke-run', blur_length=0)
    cfg['model']['encoder'] = 'resnet34-imagenet'
    cfg['tracking'].update(iters=82, pixels=64)
    cfg['mapping'].update(iters1=3, iters=4, pixels=96, decoder_lr=0.00005)
    (root / 'smoke.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f'Wrote a 12-frame sequence and smoke.yaml to {root}')


if __name__ == '__main__':
    main()
