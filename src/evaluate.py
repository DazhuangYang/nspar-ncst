"""Evaluate a run from its exported camera poses and normalized point clouds."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import yaml


def chamfer(reference, predicted, scale):
    """Align reference to prediction by point-to-point ICP in normalized space."""
    import open3d as o3d

    if reference.is_empty() or predicted.is_empty():
        raise ValueError('Chamfer distance requires two nonempty point clouds.')
    registration = o3d.pipelines.registration
    alignment = registration.registration_icp(
        reference, predicted, 0.1, np.identity(4),
        registration.TransformationEstimationPointToPoint(),
    )
    reference.transform(alignment.transformation)
    d1 = np.asarray(predicted.compute_point_cloud_distance(reference))
    d2 = np.asarray(reference.compute_point_cloud_distance(predicted))
    cm = (np.abs(d1).mean() + np.abs(d2).mean()) * 2 * scale * 100
    cm2 = ((d1**2).mean() + (d2**2).mean()) * (4 * scale**2) * 1e4
    return cm, cm2


def load_poses(path):
    rows = np.loadtxt(path, delimiter=',', ndmin=2)
    if rows.shape[1] != 12 or not np.isfinite(rows).all():
        raise ValueError(f'Expected 12 finite row-major camera-to-world values per row in {path}')
    poses = np.tile(np.eye(4), (len(rows), 1, 1))
    poses[:, :3, :] = rows.reshape(-1, 3, 4)
    return poses


def pose_rmse(reference, estimated, scale):
    error = np.linalg.inv(reference) @ estimated
    translation_cm = np.linalg.norm(error[:, :3, 3], axis=1) * (2 * scale * 100)
    angle_deg = np.rad2deg(Rotation.from_matrix(error[:, :3, :3]).magnitude())
    return np.sqrt(np.mean(translation_cm**2)), np.sqrt(np.mean(angle_deg**2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Output of main.py with its resolved configuration')
    parser.add_argument('--delta', type=int, default=1, help='Frame separation for RPE (default 1)')
    parser.add_argument('--frames', type=int, help='Evaluate the first N exported trajectory rows')
    parser.add_argument('--poses-only', action='store_true', help='Skip point-cloud registration')
    args = parser.parse_args()
    with (args.run / 'config.yaml').open() as f:
        bounds = np.array(yaml.safe_load(f)['bound'])
    scale = (bounds[:, 1] - bounds[:, 0]).max() / 2
    path = args.run / 'csv_data'
    reference = load_poses(path / 'gt_c2w.csv')
    estimated = load_poses(path / 'estimate_c2w.csv')
    if reference.shape != estimated.shape:
        parser.error('Ground-truth and estimated trajectories must have the same number of rows.')
    if args.frames is not None:
        if not 1 <= args.frames <= len(reference):
            parser.error('--frames must fall within the exported trajectory.')
        reference, estimated = reference[:args.frames], estimated[:args.frames]
    if args.delta < 1:
        parser.error('--delta must be positive.')
    cm, deg = pose_rmse(reference, estimated, scale)
    print(f'ATE ({len(reference)} frames): {cm:.6g} cm, {deg:.6g} deg RMSE')
    d = args.delta
    if d < len(reference):
        gt_steps = np.linalg.inv(reference[:-d]) @ reference[d:]
        est_steps = np.linalg.inv(estimated[:-d]) @ estimated[d:]
        cm, deg = pose_rmse(gt_steps, est_steps, scale)
        print(f'RPE (delta {d}, {len(gt_steps)} pairs): {cm:.6g} cm, {deg:.6g} deg RMSE')
    else:
        print(f'RPE unavailable for {len(reference)} frames at separation {d}.')
    if not args.poses_only:
        import open3d as o3d

        gt = o3d.io.read_point_cloud(str(args.run / 'gt.ply'))
        pred = o3d.io.read_point_cloud(str(args.run / 'mapped_scene.ply'))
        cm, cm2 = chamfer(gt, pred, scale)
        print(f'Symmetric Chamfer distance: {cm:.6g} cm, squared {cm2:.6g} cm^2')


if __name__ == '__main__':
    main()
