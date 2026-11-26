# Modified for the NSPAR-NCST RGB-D pipeline. See THIRD_PARTY_NOTICES.md for NICE-SLAM attribution.
import os
import time
import random

import torch
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from colorama import Fore, Style
import open3d as o3d

from src.common import get_samples, make_encoder

from src.evaluate import chamfer
from src.utils.SVisualizer import SVisualizer

from src.cuda.rendering import MAX_SAMPLES
from src.cuda.rendering import render as render_cu


class SMapper(object):
    def __init__(self, cfg, slam):
        self.cfg = cfg
        self.scale = slam.scale
        self.output = slam.output
        self.device = slam.device
        self.idx = slam.idx

        self.shared_decoder = slam.shared_decoder
        self.est_c2w_list = slam.est_c2w_list
        self.logger = slam.logger
        self.map_idx = slam.map_idx
        self.kf_add = slam.kf_add

        self.encoder = make_encoder(cfg['model'])
        self.freq = cfg['mapping']['vis_freq']
        self.inside_freq = cfg['mapping']['vis_inside_freq']
        self.ckpt_freq = cfg['mapping']['ckpt_freq']
        self.w_color_loss = cfg['mapping']['w_color_loss']
        self.every_frame = cfg['mapping']['every_frame']
        self.keyframe_every = cfg['mapping']['keyframe_every']
        self.win_size = cfg['mapping']['win_size']
        self.mapping_pixels = cfg['mapping']['pixels']
        self.lr_factor = cfg['mapping']['lr_factor']
        self.lr_factor1 = cfg['mapping']['lr_factor1']
        self.iters = cfg['mapping']['iters']
        self.iters1 = cfg['mapping']['iters1']
        self.update_interval = cfg['mapping']['update_interval']

        self.vis_dir = os.path.join(self.output, 'mapping_vis')

        self.vis_able = cfg['mapping']['visualize_iterations']
        self.select_KF = {}
        self.KF_dict = []
        self.KF_list = []
        self.idata = slam.idata
        self.n_img = slam.n_img

        self.visualizer = SVisualizer(freq=self.freq, inside_freq=self.inside_freq, vis_dir=self.vis_dir, device=self.device, scale=self.scale)

        self.H, self.W, self.fx, self.fy, self.cx, self.cy = slam.H, slam.W, slam.fx, slam.fy, slam.cx, slam.cy
        self.K = slam.K
        self.init_para = [self.H, self.W, self.fx, self.fy, self.cx, self.cy]

        self.gt_camera = cfg['mapping']['use_gt_pose']
        self.mir_T = torch.ones(4,4, device=self.device)
        self.mir_T[0,1] = self.mir_T[0,2] = self.mir_T[0,3] = self.mir_T[2,0] = -1.0

    def KF_overlap(self, gt_color, gt_depth, c2w, KF_dict, num, N_samples=16, pixels=100):
        gt_color = gt_color.to(self.device)
        gt_depth = gt_depth.to(self.device)
        c2w = c2w.to(self.device)
        rays_o, rays_d, gt_depth, gt_color = get_samples(0, self.H, 0, self.W, pixels, self.fx, self.fy, self.cx, self.cy, c2w, gt_depth, gt_color, self.device)
        gt_depth = gt_depth.reshape(-1, 1).repeat(1, N_samples)
        t_vals = torch.linspace(0., 1., steps=N_samples).to(self.device)
        near = gt_depth * 0.8
        far = gt_depth + 0.5
        z_vals = near * (1. - t_vals) + far * (t_vals)
        pts = rays_o[..., None, :] + rays_d[..., None, :] * z_vals[..., :, None]
        vertices = pts.reshape(-1, 3).cpu().numpy()
        list_KF = []
        for KF_id, KF in enumerate(KF_dict):
            c2w = KF['est_c2w'].cpu().numpy()
            w2c = np.linalg.inv(c2w)
            homo_vertices = np.concatenate([vertices, np.ones_like(vertices[:, 0]).reshape(-1, 1)], axis = 1).reshape(-1, 4, 1)
            cam_cord_homo = w2c @ homo_vertices
            cam_cord = cam_cord_homo[:, :3]
            cam_cord[:, 0] *= -1
            uv = self.K @ cam_cord
            z = uv[:, -1:] + 1e-5
            uv = uv[:, :2] / z
            uv = uv.astype(np.float32)
            edge = 20
            mask = (uv[:, 0] < self.W - edge) * (uv[:,0] > edge) * (uv[:, 1] < self.H - edge) * (uv[:, 1] > edge)

            mask = mask.reshape(-1)
            percent_inside = mask.sum() / uv.shape[0]
            list_KF.append({'id': KF_id,
                            'percent_inside': percent_inside})

        list_KF = sorted(list_KF, key = lambda i: i['percent_inside'], reverse=True)
        select_KF_list = [dic['id'] for dic in list_KF if dic['percent_inside'] > 0.00]
        select_KF_list = list(np.random.permutation(np.array(select_KF_list))[:num])
        return select_KF_list

    def optimize_map(self, num_joint_iters, lr_factor, idx, cur_gt_color, cur_gt_depth, cur_gt_ft, KF_dict, KF_list, cur_c2w, writer, mir_flag = False):
        if len(KF_dict) == 0:
            optimize_frame = []
        else:
            num = self.win_size - 2
            optimize_frame = self.KF_overlap(cur_gt_color, cur_gt_depth, cur_c2w, KF_dict[:-1], num)

        if len(KF_list) > 0:
            optimize_frame = optimize_frame + [len(KF_list) - 1]
        optimize_frame.insert(0, -1)

        decoder_para = list(self.shared_decoder.parameters())
        optimizer = torch.optim.Adam([{'params': decoder_para, 'lr': 0}])

        if len(optimize_frame) == 1:
            frame = -1
            KF_ft = cur_gt_ft.to(self.device)
            KF_c2w = cur_c2w.unsqueeze(0).to(self.device)
        else:
            frame = random.choice(optimize_frame[1:])
            KF_ft = KF_dict[frame]['gt_ft'].to(self.device)
            KF_c2w = KF_dict[frame]['est_c2w'].unsqueeze(0).to(self.device)
        if mir_flag:
            KF_ft = KF_ft.flip(-1)
            KF_c2w = self.mir_T.unsqueeze(0) * KF_c2w
            cur_c2w = self.mir_T * cur_c2w

        for joint_iter in range(num_joint_iters + 1):
            inv_flag = True

            optimizer.param_groups[0]['lr'] = self.cfg['mapping']['decoder_lr'] * lr_factor

            optimizer.zero_grad()
            batch_rays_d_list = []
            batch_rays_o_list = []
            batch_gt_depth_list = []
            batch_gt_color_list = []

            # The current frame accompanies two randomly drawn previous-or-current frames.
            random_n = 2
            random_frame = [random.randint(0, idx) for _ in range(random_n)]
            random_frame.append(idx.item())
            pixels_per_img = self.mapping_pixels // (random_n + 1)
            for frame in random_frame:
                _, gt_color, gt_depth, gt_c2w, gt_mask = self.idata[frame]
                gt_depth = gt_depth.to(self.device)
                gt_color = gt_color.to(self.device)

                if self.idata.uv_mask2 is not None:
                    gt_mask = gt_mask & ~self.idata.uv_mask2[frame]
                if self.gt_camera:
                    c2w = gt_c2w.to(self.device)
                else:
                    c2w = self.est_c2w_list[frame].to(self.device)
                if mir_flag:
                    gt_color = gt_color.flip(-2)
                    gt_depth = gt_depth.flip(-1)
                    gt_mask = gt_mask.flip(-1)
                    c2w = self.mir_T * c2w

                batch_rays_o, batch_rays_d, batch_gt_depth, batch_gt_color = get_samples(0, self.H, 0, self.W, pixels_per_img, self.fx, self.fy, self.cx, self.cy, c2w, gt_depth, gt_color, self.device, inv_flag=inv_flag, gt_mask = gt_mask)
                batch_rays_d_list.append(batch_rays_d.float())
                batch_rays_o_list.append(batch_rays_o.float())
                batch_gt_depth_list.append(batch_gt_depth.float())
                batch_gt_color_list.append(batch_gt_color.float())

            batch_rays_d = torch.cat(batch_rays_d_list)
            batch_rays_o = torch.cat(batch_rays_o_list)
            batch_gt_depth = torch.cat(batch_gt_depth_list)
            batch_gt_color = torch.cat(batch_gt_color_list)

            if joint_iter % self.update_interval == 0:
                self.shared_decoder.update_density_grid(0.01*MAX_SAMPLES/3**0.5, KF_ft, KF_c2w, init = False, warmup = joint_iter < num_joint_iters / 2)
            results = render_cu(self.shared_decoder, batch_rays_o, batch_rays_d, KF_ft, KF_c2w)
            depth = results['depth']
            color = results['rgb']

            depth_loss = torch.abs(depth - batch_gt_depth).mean()
            color_loss = torch.abs(color - batch_gt_color).mean()

            loss = self.w_color_loss * color_loss + depth_loss

            if not loss.requires_grad:
                grid = self.shared_decoder.density_grid
                bits = self.shared_decoder.density_bitfield
                raise RuntimeError(
                    f"Mapping frame {idx}, iteration {joint_iter}: the ray marcher returned "
                    f"{results['rm_samples'].item()} samples for {len(batch_rays_o)} rays. "
                    f"Nonzero occupancy bytes: {bits.count_nonzero().item()}/{bits.numel()}. "
                    f"Density cells with NaN: {grid.isnan().sum().item()}, with infinity: {grid.isinf().sum().item()}."
                )
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            if self.vis_able and not mir_flag:
                self.visualizer.vis(idx, joint_iter, self.oji_n, cur_gt_depth, cur_gt_color, cur_c2w, KF_ft, KF_c2w, self.shared_decoder, self.init_para)

        self.logger.lprint(f'rendering loss:{loss:.4f}, color_loss:{color_loss:.4f},depth_loss:{depth_loss:.4f}', Fore.GREEN)

    def run(self):
        idx = torch.tensor(0)
        _, gt_color, gt_depth, gt_c2w, _ = self.idata[idx]
        self.est_c2w_list[0] = gt_c2w.cpu()
        self.init = True
        pre_idx = -1
        last_mapping_frame = self.n_img - (1 if self.cfg['mapping'].get('full_sequence', False) else 2 * self.every_frame)
        writer = SummaryWriter(os.path.join(self.output, 'log', 'm'))
        volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=0.001,
            sdf_trunc=0.002,
            color_type= o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
        while True:
            while True:
                idx = self.idx[0].clone()
                if idx == self.n_img - 1:
                    break
                if idx % self.every_frame == 0 and idx != pre_idx:
                    break
                time.sleep(0.1)
            pre_idx = idx

            self.logger.lprint(f'Mapping frame: {idx.item()}', Fore.GREEN)

            _,  gt_color, gt_depth, gt_c2w, gt_mask = self.idata[idx]

            gt_ft = self.encoder(gt_color.permute(2, 0, 1).unsqueeze(0).float())
            if self.gt_camera:
                cur_c2w = gt_c2w.to(self.device)
            else:
                cur_c2w = self.est_c2w_list[idx].to(self.device)

            if self.init:
                outer_joint_iters = 1
                lr_factor = self.lr_factor1
                num_joint_iters = self.iters1
                self.shared_decoder.mark_invisible_cells(gt_c2w.unsqueeze(0).to(self.device), uv_mask = gt_mask.unsqueeze(0).to(self.device))

            else:
                lr_factor = self.lr_factor
                num_joint_iters = self.iters
                if idx == self.n_img - 1:
                    outer_joint_iters = 5
                    num_joint_iters *= 5
                    self.win_size *= 2
                else:
                    outer_joint_iters = 2

            num_joint_iters = num_joint_iters // outer_joint_iters

            start_time = time.time()

            for self.oji_n in range(outer_joint_iters):
                self.optimize_map(num_joint_iters, lr_factor, idx,
                                    gt_color.detach(), gt_depth.detach(), gt_ft.detach(),
                                    self.KF_dict, self.KF_list, cur_c2w.detach(), writer)

            end_time = time.time()
            print(Fore.GREEN, f"Mapping time: {end_time - start_time:.4f}s", Style.RESET_ALL)
            self.logger.lprint(f'Mapping time: {end_time - start_time:.4f}s')

            if self.init:
                torch.save(self.shared_decoder.state_dict(), os.path.join(self.output, 'scene_first.pkl'))
                KF_ft, KF_c2w = gt_ft.to(self.device), cur_c2w.unsqueeze(0).to(self.device)
                vis_depth, vis_color = self.visualizer.vis_now2(idx, gt_depth, gt_color, cur_c2w, KF_ft, KF_c2w, self.shared_decoder, self.init_para)
                self.init = False
            else:
                KF_ft, KF_c2w = gt_ft.to(self.device), cur_c2w.unsqueeze(0).to(self.device)
                # The recovered evaluation renders frame 1, then fuses at the current mapping pose.
                _, gt_color_, gt_depth_, gt_c2w_, _ = self.idata[1]
                vis_depth, vis_color = self.visualizer.vis_now2(idx, gt_depth_.to(self.device), gt_color_.to(self.device), gt_c2w_.to(self.device), KF_ft, KF_c2w, self.shared_decoder, self.init_para)
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.asarray(vis_color * 255, order="C",  dtype=np.uint8)), o3d.geometry.Image(vis_depth), depth_scale=1, depth_trunc=2, convert_rgb_to_intensity=False)

            volume.integrate(rgbd, o3d.camera.PinholeCameraIntrinsic(self.W, self.H, self.fx, self.fy, self.cx, self.cy), np.linalg.inv(cur_c2w.cpu().numpy()))

            if (idx % self.keyframe_every == 0 or idx == self.n_img - 2):
                self.KF_list.append(idx)
                self.KF_dict.append({'idx': idx,
                                    'gt_color': gt_color.clone().cpu(),
                                    'gt_depth': gt_depth.clone().cpu(),
                                    'gt_ft': gt_ft.clone().cpu(),
                                    'est_c2w': cur_c2w.clone().cpu()})
                self.kf_add[0] = 1
            else:
                self.kf_add[0] = 0

            torch.cuda.empty_cache()

            if ((not idx == 0) and idx % self.ckpt_freq == 0) or idx == self.n_img - 1:
                self.logger.log(idx, self.KF_list, self.select_KF)

            self.map_idx[0] = idx

            if idx >= last_mapping_frame:
                torch.save(self.shared_decoder.state_dict(), self.output + '/scene_end.pkl')
                print("end of mapping")
                pcd = volume.extract_point_cloud()
                if pcd.is_empty() or not o3d.io.write_point_cloud(f'{self.output}/mapped_scene.ply', pcd):
                    raise ValueError('The mapper produced an empty cloud or could not write mapped_scene.ply.')
                gt_pcd = o3d.io.read_point_cloud(str(self.idata.reference_cloud))
                cm, cm2 = chamfer(gt_pcd, pcd, self.scale)
                print(f'Chamfer distance: {cm:.6g} cm, squared {cm2:.6g} cm^2')
                break
        writer.close()
