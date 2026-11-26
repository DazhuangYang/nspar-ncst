"""Optional projective depth odometry and geometric verification of an RGB tracking proposal."""
import csv
import math
from pathlib import Path

import torch


def surface(depth, directions):
    points = depth[..., None] * directions
    du = torch.roll(points, -2, 1) - torch.roll(points, 2, 1)
    dv = torch.roll(points, -2, 0) - torch.roll(points, 2, 0)
    normals = torch.cross(du, dv, dim=2)
    length = normals.norm(dim=2)
    valid = (depth > 0.001) & (du[..., 2].abs() < 0.06) & (dv[..., 2].abs() < 0.06) & (length > 1e-7)
    return points, normals / length[..., None].clamp_min(1e-8), valid


def increment(update):
    shift, omega = update[:3], update[3:]
    angle = omega.norm()
    axis = omega / (angle + 1e-12)
    cross = torch.zeros(3, 3)
    cross[0, 1], cross[0, 2], cross[1, 2] = -axis[2], axis[1], -axis[0]
    cross = cross - cross.T
    transform = torch.eye(4)
    transform[:3, :3] = torch.eye(3) + angle.sin() * cross + (1 - angle.cos()) * (cross @ cross)
    transform[:3, 3] = shift
    return transform


def correspondences(points, normals, transform, target, camera, distance):
    vertices, target_normals, valid = target
    height, width = valid.shape
    fx, fy, cx, cy = camera
    rotation = transform[:3, :3]
    p = points @ rotation.T + transform[:3, 3]
    u = (p[:, 0] / p[:, 2] * fx + cx).round().long()
    v = (p[:, 1] / p[:, 2] * fy + cy).round().long()
    inside = (p[:, 2] > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    x, y = u.clamp(0, width - 1), v.clamp(0, height - 1)
    n = target_normals[y, x]
    diff = p - vertices[y, x]
    good = inside & valid[y, x] & (diff.norm(dim=-1) < distance) & ((normals @ rotation.T * n).sum(-1) > 0.65)
    return p[good], n[good], (diff[good] * n[good]).sum(-1)


def subsample(source, stride):
    points, normals, valid = source
    mask = valid[::stride, ::stride]
    return points[::stride, ::stride][mask], normals[::stride, ::stride][mask]


def align(source, target, initial, camera):
    proposal = initial.clone()
    for stride, distance in ((8, 0.15), (4, 0.08), (2, 0.035)):
        points, normals = subsample(source, stride)
        for _ in range(10):
            p, n, residual = correspondences(points, normals, proposal, target, camera, distance)
            if len(p) < 6:
                return None
            a = torch.cat((n, torch.cross(p, n, dim=-1)), 1)
            weight = torch.clamp(0.012 / residual.abs().clamp_min(1e-8), max=1.0)
            wa = a * weight[:, None]
            hessian = wa.T @ a
            if torch.linalg.matrix_rank(hessian) < 6:
                return None
            update = torch.linalg.solve(hessian + torch.eye(6) * 1e-5, wa.T @ -residual)
            if not torch.isfinite(update).all():
                return None
            proposal = increment(update) @ proposal
            if update.norm().item() < 1e-5:
                break
    return proposal


def score(points, normals, transform, target, camera):
    if transform is None or len(points) < 6 or not torch.isfinite(transform).all():
        return math.inf, 0.0
    distance = 0.035
    _, _, residual = correspondences(points, normals, transform, target, camera, distance)
    coverage = len(residual) / len(points)
    # Penalize unmatched points, so a tiny set of exact matches cannot win.
    cost = (residual.abs().sum().item() + (len(points) - len(residual)) * distance) / len(points)
    return cost, coverage


class DepthTracking:
    def __init__(self, height, width, camera, meters_per_unit, output):
        self.camera = camera
        self.meters_per_unit = meters_per_unit
        self.output = Path(output) / "csv_data" / "depth_tracking.csv"
        fx, fy, cx, cy = camera
        with torch.device("cpu"):
            y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
            self.directions = torch.stack(((x - cx) / fx, (y - cy) / fy, torch.ones_like(x)), -1)

    def record(
        self,
        frame,
        source,
        rgb_score=None,
        depth_score=None,
        rgb_overlap=None,
        depth_overlap=None,
        change_cm=None,
        change_deg=None,
    ):
        with self.output.open("w" if frame == 0 else "a", newline="") as f:
            writer = csv.writer(f)
            if frame == 0:
                writer.writerow(
                    (
                        "frame",
                        "selected",
                        "rgb_cost",
                        "icp_cost",
                        "rgb_coverage",
                        "icp_coverage",
                        "change_cm",
                        "change_deg",
                    )
                )
            writer.writerow(
                (frame, source, rgb_score, depth_score, rgb_overlap, depth_overlap, change_cm, change_deg)
            )

    def initialize(self, depth, initial_pose):
        # initial_pose establishes the same world coordinate system as the rest of the pipeline.
        self.previous = surface(depth.detach().cpu(), self.directions)
        self.geometry_pose = initial_pose.detach().cpu().clone()
        self.prior = torch.eye(4, device="cpu")
        self.record(0, "initial")

    @torch.no_grad()
    def select(self, frame, depth, rgb):
        with torch.device("cpu"):
            current = surface(depth.detach().cpu(), self.directions)
            rgb = rgb.detach().cpu() if rgb is not None and torch.isfinite(rgb).all() else None
            rgb_step = torch.linalg.solve(self.geometry_pose, rgb) if rgb is not None else None
            icp_step = align(current, self.previous, self.prior, self.camera)
            points, normals = subsample(current, 2)
            rgb_cost, rgb_coverage = score(points, normals, rgb_step, self.previous, self.camera)
            icp_cost, icp_coverage = score(points, normals, icp_step, self.previous, self.camera)
            # Six degrees of freedom require a full-rank fit. A quarter of foreground points must also agree.
            reliable = icp_step is not None and icp_coverage >= 0.25 and math.isfinite(icp_cost)
            change_cm = change_deg = None
            if reliable:
                self.geometry_pose = self.geometry_pose @ icp_step
                self.prior = icp_step
                if rgb is not None:
                    difference = torch.linalg.solve(rgb, self.geometry_pose)
                    change_cm = difference[:3, 3].norm().item() * self.meters_per_unit * 100
                    cosine = (difference[:3, :3].trace().item() - 1) / 2
                    change_deg = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
                accepted = self.geometry_pose if rgb is None or icp_cost < rgb_cost else rgb
                label = "icp" if accepted is self.geometry_pose else "rgb"
            elif rgb is not None:
                # Re-anchor after a missing geometric link, so the next pair starts at a known finite pose.
                self.geometry_pose = rgb.clone()
                self.prior = rgb_step
                accepted, label = rgb, "rgb_fallback"
            else:
                self.record(frame, "failed", rgb_cost, icp_cost, rgb_coverage, icp_coverage)
                raise RuntimeError(f"No finite RGB proposal or reliable depth alignment for frame {frame}.")
            self.previous = current
            self.record(frame, label, rgb_cost, icp_cost, rgb_coverage, icp_coverage, change_cm, change_deg)
            return accepted
