# Modified for the NSPAR-NCST RGB-D pipeline. See THIRD_PARTY_NOTICES.md for NICE-SLAM attribution.
import os
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from src.common import qt2T
from src.common import get_rays
from src.cuda.rendering import render as render_cu

from skimage.metrics import mean_squared_error as compare_mse
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim


class SVisualizer(object):
    def __init__(self, freq, inside_freq, vis_dir, device, scale):
        self.freq = freq
        self.inside_freq = inside_freq
        self.vis_dir = vis_dir
        self.device = device
        self.scale = scale
        os.makedirs(f'{vis_dir}', exist_ok = True)

    def vis(self, idx, iter, oji_n, gt_depth, gt_color, cam_cw_qt, ref_ft, ref_c2w, decoder, init_para):
        with torch.no_grad():
            if (idx % self.freq == 0) and (iter % self.inside_freq == 0):
                gt_color_np = gt_color.cpu().numpy()
                gt_depth_np = gt_depth.cpu().numpy()

                if len(cam_cw_qt.shape) == 1:
                    bottom = torch.tensor([[0, 0, 0, 1]], dtype=torch.float32).to(self.device)
                    c2w = qt2T(cam_cw_qt.clone().detach())
                    c2w = torch.cat([c2w, bottom], dim=0)
                else:
                    c2w = cam_cw_qt

                H, W, fx, fy, cx, cy = init_para
                rays_o, rays_d = get_rays(H, W, fx, fy, cx, cy, c2w, self.device)
                rays_o = rays_o.reshape(-1, 3)
                rays_d = rays_d.reshape(-1, 3)
                depth_list = []
                color_list = []
                ray_batch_size = int(2e3)
                for i in range(0, rays_d.shape[0], ray_batch_size):
                    rays_d_batch = rays_d[i: i+ray_batch_size]
                    rays_o_batch = rays_o[i: i+ray_batch_size]
                    results = render_cu(decoder, rays_o_batch, rays_d_batch, ref_ft, ref_c2w)
                    depth_list.append(results['depth'])
                    color_list.append(results['rgb'])
                depth = torch.cat(depth_list, dim=0).reshape(H,W)
                color = torch.cat(color_list, dim=0).reshape(H, W, 3)

                depth_np = depth.cpu().numpy()
                color_np = color.cpu().numpy()
                depth_res = np.abs(depth_np - gt_depth_np)
                color_res = np.abs(color_np - gt_color_np)

                fig, axis = plt.subplots(2, 3)
                max_depth = np.max(gt_depth_np)
                axis[0, 0].imshow(gt_depth_np, cmap='plasma', vmin=0, vmax=max_depth)
                axis[0, 0].set_title('input depth')
                axis[0, 0].axis('off')
                axis[0, 1].imshow(depth_np, cmap='plasma', vmin=0, vmax=max_depth)
                axis[0, 1].set_title('output depth')
                axis[0, 1].axis('off')
                axis[0, 2].imshow(depth_res, cmap='plasma', vmin=0, vmax=max_depth)
                axis[0, 2].set_title('depth residual')
                axis[0, 2].axis('off')

                gt_color_np = np.clip(gt_color_np, 0, 1)
                color_np = np.clip(color_np, 0, 1)
                color_res = np.clip(color_res, 0, 1)
                axis[1, 0].imshow(gt_color_np, cmap='plasma')
                axis[1, 0].set_title('input color')
                axis[1, 0].axis('off')
                axis[1, 1].imshow(color_np, cmap='plasma')
                axis[1, 1].set_title('output color')
                axis[1, 1].axis('off')
                axis[1, 2].imshow(color_res, cmap='plasma')
                axis[1, 2].set_title('color residual')
                axis[1, 2].axis('off')

                plt.subplots_adjust(wspace=0, hspace=0)
                plt.savefig(f'{self.vis_dir}/{idx}_{oji_n}_{iter}.jpg', bbox_inches='tight', pad_inches=0.2, dpi=300)

                plt.imsave(f'{self.vis_dir}/{idx}_{oji_n}_{iter}_color.png', color_np)
                plt.imsave(f'{self.vis_dir}/{idx}_{oji_n}_{iter}_depth.png', depth_np, cmap='plasma', vmin=0, vmax=max_depth)

                plt.close(fig)
                print(f'Saved rendering Visualization of image at {self.vis_dir}/{idx}_{oji_n}_{iter}.jpg')

    @ torch.no_grad()
    def vis_now2(self, idx, gt_depth, gt_color, cam_cw_qt, ref_ft, ref_c2w, decoder, init_para, save_flag=True, save_dir=False):
        gt_color_np = gt_color.cpu().numpy()
        gt_depth_np = gt_depth.cpu().numpy()
        if len(cam_cw_qt.shape) == 1:
            bottom = torch.tensor([[0, 0, 0, 1]], dtype=torch.float32).to(self.device)
            c2w = qt2T(cam_cw_qt.clone().detach())
            c2w = torch.cat([c2w, bottom], dim=0)
        else:
            c2w = cam_cw_qt

        H, W, fx, fy, cx, cy = init_para
        scale = 2 * self.scale.item() * 1000
        rays_o, rays_d = get_rays(H, W, fx, fy, cx, cy, c2w, self.device)
        rays_o = rays_o.reshape(-1, 3)
        rays_d = rays_d.reshape(-1, 3)
        depth_list = []
        color_list = []
        ray_batch_size = int(2e3)
        for i in range(0, rays_d.shape[0], ray_batch_size):
            rays_d_batch = rays_d[i: i+ray_batch_size]
            rays_o_batch = rays_o[i: i+ray_batch_size]
            results = render_cu(decoder, rays_o_batch, rays_d_batch, ref_ft, ref_c2w)
            depth_list.append(results['depth'])
            color_list.append(results['rgb'])
        depth = torch.cat(depth_list, dim=0).reshape(H,W)
        color = torch.cat(color_list, dim=0).reshape(H, W, 3)

        depth_np = depth.detach().cpu().numpy()
        color_np = color.detach().cpu().numpy()
        if not save_flag:
            return depth_np, color_np

        max_depth = np.max(gt_depth_np)

        depth_res = np.abs(depth_np - gt_depth_np)
        color_res = np.abs(color_np - gt_color_np)

        img_color = cv2.cvtColor(gt_color_np * 255, cv2.COLOR_BGR2RGB)
        cv2.imwrite(f'{self.vis_dir}/gt_color.png', img_color)
        img_color1 = cv2.cvtColor(color_np * 255, cv2.COLOR_BGR2RGB)
        cv2.imwrite(f'{self.vis_dir}/color.png', img_color1)
        img_color2 = cv2.cvtColor(color_res * 255, cv2.COLOR_BGR2RGB)
        cv2.imwrite(f'{self.vis_dir}/color_res.png', img_color2)

        psnr = compare_psnr(np.uint8(gt_color_np*255), np.uint8(color_np*255))
        mse = compare_mse(gt_color_np * 255, color_np * 255)
        ssim = compare_ssim(np.uint8(gt_color_np*255), np.uint8(color_np*255), channel_axis = 2)
        print(f'color PSNR: {psnr:.4f}, MSE: {mse:.4f}, SSIM: {ssim:.4f}')

        psnr = compare_psnr((scale * gt_depth_np), (scale * depth_np), data_range = scale * max_depth)
        mse = compare_mse((scale * gt_depth_np), (scale * depth_np))
        ssim = compare_ssim((scale * gt_depth_np), (scale * depth_np), multichannel=False, data_range = scale * max_depth)
        print(f'depth PSNR: {psnr:.4f}, MSE: {mse:.4f}, SSIM: {ssim:.4f}')

        fig, axis = plt.subplots()
        axis.axis('off')
        axis.imshow(gt_depth_np, cmap='gray', vmin=0, vmax=max_depth)
        plt.savefig(f'{self.vis_dir}/gt_depth.png',bbox_inches='tight',pad_inches=0.0)
        axis.imshow(depth_np, cmap='gray', vmin=0, vmax=max_depth)
        plt.savefig(f'{self.vis_dir}/depth.png',bbox_inches='tight',pad_inches=0.0)
        axis.imshow(depth_res, cmap='gray', vmin=0, vmax=max_depth)
        plt.savefig(f'{self.vis_dir}/depth_res.png',bbox_inches='tight',pad_inches=0.0)

        plt.close(fig)
        print(f'Saved rendering at {self.vis_dir}/color.png')
        return depth_np, color_np
