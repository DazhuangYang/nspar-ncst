# Modified for the NSPAR-NCST RGB-D pipeline. See THIRD_PARTY_NOTICES.md for NICE-SLAM attribution.
import os
import time
import copy
from colorama import Fore
import torch.nn.functional as F

from src.utils.depth_tracking import DepthTracking

import pandas as pd
import torch
from torch.autograd import Variable
from torch.optim.lr_scheduler import StepLR
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt

from src.common import T2qt, qt2T, creat3d_vec, sample_uv, make_encoder, SE32se3


class STracker(object):
    def __init__(self, cfg, slam):
        self.device = slam.device
        self.idx = slam.idx
        self.output = slam.output
        self.gt_c2w_list = slam.gt_c2w_list
        self.map_idx = slam.map_idx
        self.kf_add = slam.kf_add
        self.est_c2w_list = slam.est_c2w_list

        self.shared_decoder = slam.shared_decoder
        self.decoder = copy.deepcopy(self.shared_decoder).to(self.device)

        self.cam_lr = cfg['tracking']['lr']
        self.iters = cfg['tracking']['iters']

        self.ig_edge_W = cfg['tracking']['ig_edge_W']
        self.ig_edge_H = cfg['tracking']['ig_edge_H']
        self.tracking_pixels = cfg['tracking']['pixels']

        self.full_sequence = cfg['mapping'].get('full_sequence', False)
        self.every_frame = cfg['mapping']['every_frame']

        self.idata = slam.idata
        self.n_img = slam.n_img

        self.H, self.W, self.fx, self.fy, self.cx, self.cy = slam.H, slam.W, slam.fx, slam.fy, slam.cx, slam.cy

        self.depth_tracking = None
        if cfg['tracking'].get('depth_assisted', False):
            self.depth_tracking = DepthTracking(self.H, self.W, (self.fx, self.fy, self.cx, self.cy),
                                                2 * float(slam.scale), self.output)

        self.logger = slam.logger
        self.encoder = make_encoder(cfg['model'])

        fig = plt.figure(1)
        self.ax = fig.add_subplot(projection='3d')

    def optimize_cam_in_batch(self, iter, cam_qt, sample_gt_depth, sample_gt_color,sample_dir, KF_map, KF_track, batch_size, optimizer, loss_method, scheduler):
        optimizer.zero_grad()

        c2w = qt2T(cam_qt)
        batch_gt_depth = sample_gt_depth[iter * batch_size: (iter + 1) * batch_size]
        batch_gt_color = sample_gt_color[iter * batch_size: (iter + 1) * batch_size]
        batch_dir = sample_dir[iter * batch_size: (iter + 1) * batch_size]
        batch_rays_d = torch.sum(batch_dir * c2w[:3, :3], -1)
        batch_rays_o = c2w[:3, -1].expand(batch_rays_d.shape)

        KF_c2w = KF_track[0] if KF_track != [] else KF_map[0]
        KF_color = KF_track[1] if KF_track != [] else KF_map[1]

        surf_point = batch_rays_o + batch_rays_d * batch_gt_depth[...,None]

        ref_p = KF_c2w[:, :3, 3]
        ref_R = KF_c2w[:, :3, :3]
        ref_R_inv = ref_R.transpose(2, 1)
        ref_x = surf_point - ref_p.unsqueeze(1)
        ref_x = torch.einsum("kij,kbj->kbi", ref_R_inv, ref_x)
        u = (ref_x[..., 0]/ref_x[..., 2]*self.fx+self.cx)/self.W*2-1
        v = (ref_x[..., 1]/ref_x[..., 2]*self.fy+self.cy)/self.H*2-1

        color_proj = F.grid_sample(KF_color, torch.stack([u, v], dim=-1).unsqueeze(1), mode='bilinear', padding_mode='zeros').squeeze(2)
        color_proj = color_proj.permute(0, 2, 1)
        direct_loss = loss_method(color_proj, batch_gt_color.expand_as(color_proj))
        loss = direct_loss

        # The first 50 iterations use direct photometry alone.
        if iter < 50:
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            return loss.item(), 0, 0, 0

        KF_select_id = torch.randint(0, len(KF_map[0]), (1,))
        _, color = self.decoder(KF_map[-1][KF_select_id], KF_map[0][KF_select_id], surf_point, batch_rays_d, out_one = False)

        color_loss = loss_method(color.float(), batch_gt_color)

        loss += 0.5 * color_loss

        loss.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        return loss.item(), color_loss.item(), direct_loss.item(), loss.item()

    def plot_traj(self, idx):
        plot_color = 'r' if idx % self.every_frame == 1 else 'g'
        pd_mode = 'w' if idx == 0 else 'a+'
        vector_end = (self.est_c2w_list[:idx+1,:-1,-1] + 0.02 * self.est_c2w_list[:idx+1,:-1,-2]).reshape(-1,3).cpu().numpy()
        vector_start = self.est_c2w_list[:idx+1,:-1,-1].cpu().numpy()
        creat3d_vec(vector_start, vector_end, self.ax, self.n_img, idx, self.output, 0, plot_color, 0, -90)

        pd.DataFrame(vector_start[idx:]).to_csv(f'{self.output}/csv_data/estimate_p_start.csv',header=0,index=0,mode=pd_mode)
        pd.DataFrame(vector_end[idx:]).to_csv(f'{self.output}/csv_data/estimate_p_end.csv',header=0,index=0,mode=pd_mode)
        pd.DataFrame(self.est_c2w_list[idx,:-1,:].reshape(1,-1).numpy()).to_csv(f'{self.output}/csv_data/estimate_c2w.csv',header=0,index=0,mode=pd_mode)

        vector_end = (self.gt_c2w_list[:idx+1,:-1,-1] + 0.02 * self.gt_c2w_list[:idx+1,:-1,-2]).reshape(-1,3).cpu().numpy()
        vector_start = self.gt_c2w_list[:idx+1,:-1,-1].cpu().numpy()
        creat3d_vec(vector_start, vector_end, self.ax, self.n_img, idx, self.output, 1, 'b', 0, -90)

        pd.DataFrame(vector_start[idx:]).to_csv(f'{self.output}/csv_data/gt_p_start.csv',header=0,index=0,mode=pd_mode)
        pd.DataFrame(vector_end[idx:]).to_csv(f'{self.output}/csv_data/gt_p_end.csv',header=0,index=0,mode=pd_mode)
        pd.DataFrame(self.gt_c2w_list[idx,:-1,:].reshape(1,-1).numpy()).to_csv(f'{self.output}/csv_data/gt_c2w.csv',header=0,index=0,mode=pd_mode)

    def run(self):
        writer = SummaryWriter(os.path.join(self.output, 'log', 't'))

        # Each reference uses the image and pose produced on the preceding iteration.
        KFm_ft = KFm_c2w = KFm_color = KFm_depth = None
        KFt_c2w = KFt_color = KFt_depth = None
        gt_ft = c2w = gt_c2w = gt_color = gt_depth = None
        for idx in range(self.n_img):
            if idx % self.every_frame == 1:
                while self.map_idx[0] != idx -1:
                    time.sleep(0.1)
                self.decoder = copy.copy(self.shared_decoder).to(self.device)
                print('Tracking: updated decoder from mapping')
                if self.kf_add:
                    KFm_ft = torch.cat([KFm_ft, gt_ft], dim = 0) if idx != 1 else gt_ft
                    KFm_c2w = torch.cat([KFm_c2w, c2w.unsqueeze(0)], dim = 0) if idx != 1 else gt_c2w.unsqueeze(0)
                    KFm_color = torch.cat([KFm_color, gt_color.permute(2,0,1).unsqueeze(0)], dim = 0) if idx != 1 else gt_color.permute(2,0,1).unsqueeze(0)
                    KFm_depth = torch.cat([KFm_depth, gt_depth.unsqueeze(0).unsqueeze(0)], dim = 0) if idx != 1 else gt_depth.unsqueeze(0).unsqueeze(0)
                    self.kf_add[0] = 0
                pre_c2w = self.est_c2w_list[idx - 1].to(self.device)

            _,  gt_color, gt_depth, gt_c2w, _ = self.idata[idx]
            if self.depth_tracking is not None:
                observed_depth = gt_depth
                if self.idata.uv_mask2 is not None:
                    observed_depth = gt_depth.masked_fill(self.idata.uv_mask2[idx], 0)
            with torch.no_grad():
                gt_ft = self.encoder(gt_color.permute(2, 0, 1).unsqueeze(0).float())
            gt_depth = gt_depth.to(self.device)
            gt_color = gt_color.to(self.device)
            gt_c2w = gt_c2w.to(self.device)
            gt_ft = gt_ft.to(self.device)
            gt_mask = (gt_depth.cpu() > 1e-3)
            if self.idata.uv_mask2 is not None:
                gt_mask = gt_mask & ~self.idata.uv_mask2[idx]

            self.logger.lprint(f'Tracking frame: {idx}', Fore.BLUE)

            if idx == 0:
                c2w = gt_c2w
                if self.depth_tracking is not None:
                    self.depth_tracking.initialize(observed_depth, c2w)
                pd.DataFrame().to_csv(f'{self.output}/csv_data/track_loss.csv',header=0,index=0,mode='w')
            else:
                KF_track = [KFt_c2w, KFt_color, KFt_depth] if idx != 1 else []
                KF_map = [KFm_c2w, KFm_color, KFm_depth, KFm_ft]
                gt_cam_qt = T2qt(gt_c2w)
                if idx >= 2:
                    pre_c2w = pre_c2w.float()
                    est_c2w_n = pre_c2w @ self.est_c2w_list[idx - 2].to(self.device).float().inverse() @ pre_c2w
                else:
                    est_c2w_n = pre_c2w

                cam_qt = T2qt(est_c2w_n.detach(), QaT=False)
                cam_qt = Variable(cam_qt.to(self.device), requires_grad=True)
                optimizer = torch.optim.Adam([{'params': [cam_qt], 'lr': self.cam_lr}])
                optimizer.zero_grad()
                scheduler = StepLR(optimizer, step_size=50, gamma=0.8)
                loss_method = torch.nn.L1Loss()

                current_min_loss = 1e10
                candidate_cam_qt = None
                _, _, sample_gt_depth, sample_gt_color, sample_dir = sample_uv(self.ig_edge_H, self.H - self.ig_edge_H, self.ig_edge_W, self.W - self.ig_edge_W, self.iters * self.tracking_pixels, self.fx, self.fy, self.cx, self.cy, gt_depth, gt_color, self.device, gt_mask = gt_mask)

                start_time = time.perf_counter()
                for iter in range(self.iters):
                    loss, depth_loss, color_loss, direct_loss = self.optimize_cam_in_batch(iter, cam_qt, sample_gt_depth, sample_gt_color, sample_dir, KF_map, KF_track, self.tracking_pixels, optimizer, loss_method, scheduler)

                    if self.depth_tracking is not None and not torch.isfinite(cam_qt).all():
                        break
                    loss_cam_qt = torch.norm(SE32se3(torch.inverse(qt2T(cam_qt, SE3Flag=True)) @ qt2T(gt_cam_qt.to(self.device), SE3Flag=True))).item()

                    writer.add_scalar('track_loss', loss_cam_qt, iter + self.iters * (idx - 1))
                    writer.add_scalar('track_loss_sum', loss, iter + self.iters * (idx - 1))
                    writer.add_scalar('track_loss_depth', depth_loss, iter + self.iters * (idx - 1))
                    writer.add_scalar('track_loss_color', color_loss, iter + self.iters * (idx - 1))
                    writer.add_scalar('track_loss_direct', direct_loss, iter + self.iters * (idx - 1))

                    if loss < current_min_loss and iter > 80:
                        current_min_loss = loss
                        candidate_cam_qt = cam_qt.clone().detach()

                end_time = time.perf_counter()
                print(f'camera optimization frequency: {(iter + 1)/(end_time-start_time):.4f} Hz')

                if candidate_cam_qt is None and self.depth_tracking is None:
                    raise RuntimeError(f"No finite candidate pose was selected for frame {idx} after iteration 80.")
                c2w = None
                if candidate_cam_qt is not None:
                    bottom = torch.tensor([0, 0, 0, 1], dtype=torch.float32).unsqueeze(0).to(self.device)
                    c2w = torch.cat([qt2T(candidate_cam_qt.clone().detach()), bottom], dim=0)
                if self.depth_tracking is not None:
                    c2w = self.depth_tracking.select(idx, observed_depth, c2w).to(self.device)

                KFt_c2w = torch.cat([KFt_c2w, c2w.unsqueeze(0)], dim = 0) if idx != 1 else c2w.unsqueeze(0)
                KFt_color = torch.cat([KFt_color, gt_color.permute(2,0,1).unsqueeze(0)], dim = 0) if idx != 1 else gt_color.permute(2,0,1).unsqueeze(0)
                KFt_depth = torch.cat([KFt_depth, gt_depth.unsqueeze(0).unsqueeze(0)], dim = 0) if idx != 1 else gt_depth.unsqueeze(0).unsqueeze(0)
                if KFt_c2w.shape[0] > 5:
                    KFt_c2w = KFt_c2w[1:]
                    KFt_color = KFt_color[1:]
                    KFt_depth = KFt_depth[1:]

            self.est_c2w_list[idx] = c2w.clone().cpu()
            self.gt_c2w_list[idx] = gt_c2w.clone().cpu()
            pre_c2w = c2w.clone()
            self.idx[0] = idx

            self.plot_traj(idx)

            torch.cuda.empty_cache()

            if not self.full_sequence and idx >= self.n_img - self.every_frame:
                break
        writer.close()
