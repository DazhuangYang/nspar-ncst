"""Run the RGB-D mapper and tracker on one calibrated sequence."""
# Modified for the NSPAR-NCST RGB-D pipeline. See THIRD_PARTY_NOTICES.md for NICE-SLAM attribution.

import argparse
import datetime
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.multiprocessing as mp
import yaml

from src.datasets import SDataset

FEATURE_CHANNELS = {
    'resnet34': 512, 'resnet34-imagenet': 512, 'resnet18': 512,
    'mobilenet': 120, 'mnasnet': 32, 'repvit': 96,
}


def load_config(args):
    config_path = args.config.resolve()
    with config_path.open() as f:
        cfg = yaml.safe_load(f)
    data = cfg['data']
    model = cfg['model']
    if args.input is None and not data.get('input'):
        raise ValueError('Specify --input or set data.input in the configuration.')
    root = (args.input if args.input is not None else config_path.parent / data['input']).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'Dataset directory does not exist: {root}')
    camera_path = root / 'cam_info.yaml'
    if camera_path.is_file():
        with camera_path.open() as f:
            scene = yaml.safe_load(f)
        if not isinstance(scene, dict):
            raise ValueError(f'Expected a YAML mapping in {camera_path}')
        for key in ('cam', 'bound', 'real'):
            if key in scene:
                cfg[key] = scene[key]
    if args.format:
        cfg['real'] = args.format == 'real'
    data['input'] = str(root)
    output = args.output if args.output is not None else config_path.parent / data['output']
    data['output'] = str(output.resolve())
    if root == output.resolve() or root in output.resolve().parents:
        raise ValueError('Choose an output directory outside the input sequence.')
    if args.device:
        cfg['device'] = args.device
    # Older release configs with a numeric length always generated blur from raw frames.
    blur_source = data.get('blur_source', 'raw' if data.get('blur_length') is not None else 'auto')
    if args.blur_length is not None and args.blur_length != data.get('blur_length'):
        data['blur_length'] = args.blur_length
        blur_source = 'auto'
    # An original cached run loaded blur-50, while a first run on raw frames used clean RGB.
    if data.get('blur_length') is None:
        has_original_cache = (root / 'color.pth').is_file() and (root / 'color_blur50.pth').is_file()
        data['blur_length'] = 50 if blur_source == 'cache' or (blur_source == 'auto' and has_original_cache) else 0
    blur_cache = root / f"color_blur{data['blur_length']}.pth"
    if blur_source == 'auto':
        blur_source = 'cache' if data['blur_length'] and blur_cache.is_file() else 'raw'
    if blur_source not in ('raw', 'cache'):
        raise ValueError('data.blur_source must be auto, raw or cache.')
    if blur_source == 'cache' and (not data['blur_length'] or not blur_cache.is_file()):
        raise ValueError(f'The run configuration requires a preprocessed RGB tensor at {blur_cache}.')
    data['blur_source'] = blur_source
    if args.occlusion_percent is not None:
        data['occlusion_percent'] = args.occlusion_percent
    if args.encoder:
        model['encoder'] = args.encoder
    if args.encoder_weights:
        model['encoder_weights'] = str(args.encoder_weights.resolve())
    elif model.get('encoder_weights'):
        model['encoder_weights'] = str((config_path.parent / model['encoder_weights']).resolve())
    if model['encoder'] not in FEATURE_CHANNELS:
        raise ValueError(f"Unknown encoder {model['encoder']}. Choose from {', '.join(FEATURE_CHANNELS)}.")
    if not args.prepare_only and model['encoder'] == 'resnet34':
        if not model.get('encoder_weights') or not Path(model['encoder_weights']).is_file():
            raise ValueError('Supply the fine-tuned ResNet-34 state dict with --encoder-weights. Use --encoder resnet34-imagenet for the public-weight comparison.')
    bounds = np.asarray(cfg.get('bound'), dtype=float)
    if bounds.shape != (3, 2) or not np.isfinite(bounds).all() or not (bounds[:, 1] > bounds[:, 0]).all():
        raise ValueError('Provide three increasing [min, max] pairs in metres as bound in cam_info.yaml or the run configuration.')
    cam = cfg['cam']
    if any(cam.get(k, 0) <= 0 for k in ('H', 'W', 'fx', 'fy', 'depth_scale')) or not {'cx', 'cy'} <= cam.keys():
        raise ValueError('Camera calibration requires H, W, fx, fy, cx, cy and a positive depth_scale.')
    if data['blur_length'] < 0 or not 0 <= data['occlusion_percent'] < 100:
        raise ValueError('Blur length must be nonnegative and occlusion must be in [0, 100).')
    if not args.prepare_only and args.render_checkpoint is None:
        if cfg['tracking']['iters'] < 82:
            raise ValueError('The recovered tracker selects poses after iteration 80 (zero-based). Set tracking.iters to at least 82.')
        if cfg['mapping']['every_frame'] < 2 or cfg['mapping']['pixels'] < 3:
            raise ValueError('The recovered mapper needs every_frame >= 2 and pixels >= 3.')
        if cfg['mapping']['BA']:
            raise ValueError('The recovered mapper does not return a bundle-adjusted pose. Use mapping.BA: false.')
    return cfg


class SNeRF_SLAM:
    def __init__(self, cfg, prepare_only=False, render_only=False):
        self.cfg = cfg
        self.output = cfg['data']['output']
        self.input = cfg['data']['input']
        self.device = cfg['device']
        if not prepare_only:
            from src.utils.SDecoderVcu import NGP

            device = torch.device(self.device)
            if device.type != 'cuda' or not torch.cuda.is_available():
                raise ValueError('Mapping and tracking require a CUDA GPU. --prepare-only also runs on CPU.')
            if device.index is not None:
                torch.cuda.set_device(device)

        # Each invocation owns a fresh output directory, including its worker logs.
        Path(self.output).mkdir(parents=True, exist_ok=False)
        cam = cfg['cam']
        self.H, self.W = cam['H'], cam['W']
        self.fx, self.fy, self.cx, self.cy = cam['fx'], cam['fy'], cam['cx'], cam['cy']
        self.K = np.array([[self.fx, 0., self.cx], [0., self.fy, self.cy], [0., 0., 1.]], dtype=np.float32)
        self.depth_scale = cam['depth_scale']
        self.bound = torch.tensor(cfg['bound']).float()
        self.scale = (self.bound[:, 1] - self.bound[:, 0]).max() / 2
        self.shift = (self.bound[:, 1] + self.bound[:, 0]) / 2
        self.bound = (self.bound - self.shift.unsqueeze(1)) / (2*self.scale)

        with open(os.path.join(self.output, 'config.yaml'), 'w') as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        self.idata = SDataset(cfg, self, build_reference=not render_only)
        self.n_img = len(self.idata)
        if prepare_only:
            print(f'Prepared {self.n_img} RGB-D frames at {self.W} x {self.H}. Reference cloud: {self.idata.reference_cloud}')
            return

        self.feature_channels = FEATURE_CHANNELS[cfg['model']['encoder']]
        self.shared_decoder = NGP(self)
        if render_only:
            self.shared_decoder.to(self.device)
            return

        from src.utils.SLogger import SLogger
        from src.utils.SMapper import SMapper
        from src.utils.STracker import STracker

        for name in ('ckpts', 'csv_data'):
            os.makedirs(os.path.join(self.output, name))
        date = datetime.datetime.now().strftime('%m%d-%H%M')
        self.date_path = os.path.join(self.output, 'ckpts', f'log {date}.md')
        mp.set_start_method('spawn', force=True)
        self.est_c2w_list = torch.zeros((self.n_img, 4, 4)).share_memory_()
        self.gt_c2w_list = torch.zeros((self.n_img, 4, 4)).share_memory_()
        self.idx = torch.zeros((1,)).int().share_memory_()
        self.map_idx = torch.tensor([-1]).int().share_memory_()
        self.kf_add = torch.zeros((1,)).int().share_memory_()
        self.shared_decoder = self.shared_decoder.to(self.device)
        self.shared_decoder.share_memory()
        self.logger = SLogger(cfg, self)
        self.mapper = SMapper(cfg, self)
        self.tracker = STracker(cfg, self)

    @torch.no_grad()
    def render_frame(self, checkpoint, view, reference, poses_path=None):
        from src.common import make_encoder
        from src.evaluate import load_poses
        from src.utils.SVisualizer import SVisualizer

        if not all(0 <= idx < self.n_img for idx in (view, reference)):
            raise ValueError(f'View and reference indices must be in [0, {self.n_img - 1}].')
        state = torch.load(checkpoint, map_location=self.device, weights_only=True)
        self.shared_decoder.load_state_dict(state['shared_decoder'] if 'shared_decoder' in state else state)
        _, color, depth, pose, _ = self.idata[view]
        _, ref_color, _, ref_pose, _ = self.idata[reference]
        if poses_path is not None:
            poses = load_poses(poses_path)
            if reference >= len(poses):
                raise ValueError('The supplied reference trajectory has no row for --reference-frame.')
            ref_pose = torch.as_tensor(poses[reference], dtype=torch.float32)
        encoder = make_encoder(self.cfg['model'])
        features = encoder(ref_color.permute(2, 0, 1).unsqueeze(0).float()).to(self.device)
        camera = (self.H, self.W, self.fx, self.fy, self.cx, self.cy)
        vis = SVisualizer(1, 1, self.output, self.device, self.scale)
        vis.vis_now2(view, depth, color, pose.to(self.device), features,
                     ref_pose.unsqueeze(0).to(self.device), self.shared_decoder, camera)

    def worker(self, rank):
        device = torch.device(self.device)
        if device.index is not None:
            torch.cuda.set_device(device)
        if rank == 0:
            while self.map_idx[0] == -1:
                time.sleep(1)
            self.tracker.run()
        else:
            self.mapper.run()

    def run(self):
        # Propagate a worker exception and stop its peer if it is waiting for a frame.
        mp.spawn(self.worker, nprocs=2, join=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('config.yaml'))
    parser.add_argument('--input', type=Path, help='RGB-D sequence directory')
    parser.add_argument('--output', type=Path, help='New directory for this run')
    parser.add_argument('--format', choices=['synthetic', 'real'], help='JPEG/EXR or PNG/float32 TIFF')
    parser.add_argument('--device', help='CUDA device visible to this process')
    parser.add_argument('--encoder', choices=FEATURE_CHANNELS)
    parser.add_argument('--encoder-weights', type=Path, help='Complete five-class ResNet-34 state dict')
    parser.add_argument('--blur-length', type=int, help='Horizontal motion blur in pixels, zero for clean RGB')
    parser.add_argument('--occlusion-percent', type=int, help='Percentage of valid mask pixels withheld from sampling')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--render-checkpoint', type=Path, help='Render an RGB-D view from a saved decoder')
    parser.add_argument('--view-frame', type=int, default=0, help='Target view at this ground-truth camera pose')
    parser.add_argument('--reference-frame', type=int, default=0, help='Frame supplying the reference features')
    parser.add_argument('--reference-poses', type=Path, help='Optional estimate_c2w.csv for the reference pose')
    modes.add_argument('--prepare-only', action='store_true', help='Read RGB-D, normalize poses and fuse the reference cloud on CPU')
    args = parser.parse_args()
    try:
        cfg = load_config(args)
        if args.render_checkpoint is not None and not args.render_checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint does not exist: {args.render_checkpoint}")
        slam = SNeRF_SLAM(cfg, args.prepare_only, args.render_checkpoint is not None)
        if args.render_checkpoint is not None:
            slam.render_frame(args.render_checkpoint, args.view_frame, args.reference_frame, args.reference_poses)
    except (FileNotFoundError, FileExistsError, KeyError, ValueError) as exc:
        parser.exit(2, f'{parser.prog}: {exc}\n')
    if not args.prepare_only and args.render_checkpoint is None:
        slam.run()


if __name__ == '__main__':
    main()
