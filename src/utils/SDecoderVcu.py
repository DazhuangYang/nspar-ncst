import tinycudann as tcnn
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import numpy as np
from kornia.utils.grid import create_meshgrid3d
from src.cuda.common_cu import ydz_vren
from einops import rearrange

from src.common import TruncExp


class NGP(nn.Module):
    # Bound the temporary 512-channel projection without changing the ray or grid samples.
    _point_chunk = 128 * 1024

    def __init__(self,slam):
        super().__init__()
        self.fx, self.fy, self.cx, self.cy = slam.fx, slam.fy, slam.cx, slam.cy

        self.device = slam.device
        self.K = torch.from_numpy(slam.K).to(self.device)
        self.H, self.W = slam.H, slam.W

        L, F, log2_T, N_min = 16, 2, 22, 16
        rgb_act = 'Sigmoid'

        self.grid_size = 128

        # Half-width of the normalized radiance field.
        self.scale = 0.4
        self.register_buffer('xyz_min', -torch.ones(1, 3)*self.scale)
        self.register_buffer('xyz_max', torch.ones(1, 3)*self.scale)

        self.register_buffer('center', (self.xyz_max+self.xyz_min)/2)
        self.register_buffer('half_size', (self.xyz_max-self.xyz_min)/2)

        self.cascades = max(1+int(np.ceil(np.log2(2*self.scale))), 1)
        self.register_buffer('density_bitfield', torch.zeros(self.cascades*self.grid_size**3//8, dtype=torch.uint8))
        self.register_buffer('density_grid',torch.zeros(self.cascades, self.grid_size**3))
        self.register_buffer('grid_coords',
            create_meshgrid3d(self.grid_size, self.grid_size, self.grid_size, False, dtype=torch.int32).reshape(-1, 3))

        b = np.exp(np.log(8192*self.scale/N_min)/(L-1))
        print(f'GridEncoding: Nmin={N_min} b={b:.5f} F={F} T=2^{log2_T} L={L}')

        net_width = 64
        self.ft_flag = slam.cfg['model']['feature_projection']

        self.xyz_encoder = tcnn.NetworkWithInputEncoding(
                n_input_dims=3, n_output_dims=net_width,
                encoding_config={
                    "otype": "Grid",
                    "type": "Hash",
                    "n_levels": L,
                    "n_features_per_level": F,
                    "log2_hashmap_size": log2_T,
                    "base_resolution": N_min,
                    "per_level_scale": b,
                    "interpolation": "Linear"
                },
                network_config={
                    "otype": "CutlassMLP",
                    "activation": "ReLU",
                    "output_activation": "None",
                    "n_neurons": 64,
                    "n_hidden_layers": 1,
                }
            )

        self.dir_encoder = tcnn.Encoding(
                n_input_dims=3,
                encoding_config={
                    "otype": "SphericalHarmonics",
                    "degree": 1,
                },
            )

        self.ft_encoder = nn.Sequential(
                nn.Linear(slam.feature_channels, net_width),
                nn.ReLU(),

            )

        self.sigmas_net = tcnn.Network(
                n_input_dims=net_width, n_output_dims=16,
                network_config={
                    "otype": "CutlassMLP",
                    "activation": "ReLU",
                    "output_activation": "ReLU",
                    "n_neurons": net_width,
                    "n_hidden_layers": 2,
                }
            )

        self.rgb_net = tcnn.Network(
                n_input_dims=17, n_output_dims=3,
                network_config={
                    "otype": "FullyFusedMLP",
                    "activation": "ReLU",
                    "output_activation": rgb_act,
                    "n_neurons": 16,
                    "n_hidden_layers": 1,
                }
            )

    def density(self, x, f_proj):
        x = (x-self.xyz_min)/(self.xyz_max-self.xyz_min)
        h = self.xyz_encoder(x)
        if self.ft_flag:
            h = h + f_proj
        return h

    def _project_features(self, ref_ft, ref_c2w, x):
        # A reference camera projects each world point onto its feature map.
        ref_p = ref_c2w[:, :3, 3]
        ref_R = ref_c2w[:, :3, :3]
        ref_R_inv = ref_R.transpose(2, 1)
        ref_x = x - ref_p
        ref_x = torch.einsum("kij,bj->kbi", ref_R_inv, ref_x).float()
        u = (ref_x[..., 0]/ref_x[..., 2]*self.fx+self.cx)/self.W*2-1
        v = (ref_x[..., 1]/ref_x[..., 2]*self.fy+self.cy)/self.H*2-1
        f_proj = F.grid_sample(ref_ft, torch.stack([u, v], dim = -1).unsqueeze(0), padding_mode='border', mode='bilinear', align_corners=True)
        # Mapping and tracking select one reference. A singleton mean only copies the tensor.
        f_proj = f_proj[0] if f_proj.shape[0] == 1 else f_proj.mean(dim=0)
        return self.ft_encoder(f_proj.squeeze(1).T)

    def forward(self, ref_ft, ref_c2w, x, d, **kwargs):
        x = x.float()
        d = d.float()
        if x.shape[0] <= self._point_chunk:
            f_proj = self._project_features(ref_ft, ref_c2w, x)
        else:
            projected = []
            for points in x.split(self._point_chunk):
                if torch.is_grad_enabled():
                    # Recreate the wide input to the linear layer on backward, one block at a time.
                    part = checkpoint(self._project_features, ref_ft, ref_c2w, points,
                                      use_reentrant=False, preserve_rng_state=False)
                else:
                    part = self._project_features(ref_ft, ref_c2w, points)
                projected.append(part)
            f_proj = torch.cat(projected)
        x_encode = self.density(x, f_proj)

        h = self.sigmas_net(x_encode)

        sigmas = TruncExp.apply(h[:, 0])

        d = self.dir_encoder(d)
        rgbs = self.rgb_net(torch.cat([d, h], dim=1))

        if kwargs.get('out_one', True):
            return torch.cat([rgbs,sigmas.unsqueeze(-1)],dim=1).squeeze(0)
        else:
            return sigmas, rgbs

    @torch.no_grad()
    def get_all_cell(self):
        indices = ydz_vren.morton3D(self.grid_coords).long()
        cells = [(indices, self.grid_coords)] * self.cascades
        return cells

    @torch.no_grad()
    def sample_uniform_cells(self, M, density_threshold):
        cells = []
        for c in range(self.cascades):
            # uniform cells
            coords1 = torch.randint(self.grid_size, (M, 3), dtype=torch.int32,
                                    device=self.density_grid.device)
            indices1 = ydz_vren.morton3D(coords1).long()
            # occupied cells
            indices2 = torch.nonzero(self.density_grid[c]>density_threshold)[:, 0]
            if len(indices2)>0:
                rand_idx = torch.randint(len(indices2), (M,),
                                         device=self.density_grid.device)
                indices2 = indices2[rand_idx]
            coords2 = ydz_vren.morton3D_invert(indices2.int())

            cells += [(torch.cat([indices1, indices2]), torch.cat([coords1, coords2]))]

        return cells

    @torch.no_grad()
    def mark_invisible_cells(self, poses, chunk=64**3, density_threshold=0, uv_mask=None):
        """
        mark the cells that aren't covered by the cameras with density -1
        only executed once before training starts

        Inputs:
            poses: (N, 3, 4) camera to world poses
            uv_mask: (N, H, W) mask of valid pixels
            chunk: the chunk size to split the cells (to avoid OOM)
        """

        NEAR_DISTANCE = 0.01
        N_cams = poses.shape[0]
        self.count_grid = torch.zeros_like(self.density_grid)
        w2c_R = rearrange(poses[:, :3, :3], 'n a b -> n b a') # (N_cams, 3, 3)
        w2c_T = -w2c_R@poses[:, :3, 3:] # (N_cams, 3, 1)
        cells = self.get_all_cell()
        for c in range(self.cascades):
            indices, coords = cells[c]
            for i in range(0, len(indices), chunk):
                xyzs = coords[i:i+chunk]/(self.grid_size-1)*2-1
                s = min(2**(c-1), self.scale)
                half_grid_size = s/self.grid_size
                xyzs_w = (xyzs*(s-half_grid_size)).T # (3, chunk)
                xyzs_c = w2c_R @ xyzs_w + w2c_T # (N_cams, 3, chunk)
                uvd = self.K @ xyzs_c # (N_cams, 3, chunk)
                uv = uvd[:, :2]/(uvd[:, 2:]) # (N_cams, 2, chunk)
                in_image = (uvd[:, 2]>=0)& \
                           (uv[:, 0]>=0)&(uv[:, 0]<self.W)& \
                           (uv[:, 1]>=0)&(uv[:, 1]<self.H)
                if uv_mask is not None:
                    uv_mask = uv_mask.to(self.device)
                    uv[:, 0] = torch.clamp(uv[:, 0], 0, self.W-1)
                    uv[:, 1] = torch.clamp(uv[:, 1], 0, self.H-1)
                    in_mask = uv_mask[torch.arange(N_cams)[:, None], uv[:, 1].long(), uv[:, 0].long()] # (N_cams, chunk)
                    in_image = in_image & in_mask
                    imask = in_mask.all(dim=0)
                covered_by_cam = (uvd[:, 2]>=NEAR_DISTANCE)&in_image # (N_cams, chunk)

                self.count_grid[c, indices[i:i+chunk]] = \
                    count = covered_by_cam.sum(0)/N_cams

                too_near_to_cam = (uvd[:, 2]<NEAR_DISTANCE)&in_image

                too_near_to_any_cam = too_near_to_cam.any(0)

                valid_mask = (count>0)&(~too_near_to_any_cam)
                if uv_mask is not None:
                    valid_mask = imask & valid_mask
                self.density_grid[c, indices[i:i+chunk]] = \
                    torch.where(valid_mask, self.density_grid[c, indices[i:i+chunk]], -1.)

        mean_desity = self.density_grid[self.density_grid>0].mean().item()
        ydz_vren.packbits(self.density_grid, min(mean_desity, density_threshold), self.density_bitfield)
        print('mark invisible cells:', self.density_grid.max())

    @torch.no_grad()
    def update_density_grid(self, density_threshold, ref_ft, ref_c2w, init, warmup=False, decay=0.85, erode=True):
        density_grid_tmp = torch.zeros_like(self.density_grid)
        if warmup:
            cells = self.get_all_cell()
        else:
            cells = self.sample_uniform_cells(self.grid_size**3//4, density_threshold)

        for c in range(self.cascades):
            indices, coords = cells[c]
            s = min(2**(c-1), self.scale)
            half_grid_size = s/self.grid_size
            xyzs_w = (coords/(self.grid_size-1)*2-1)*(s-half_grid_size)

            xyzs_w += (torch.rand_like(xyzs_w)*2-1) * half_grid_size

            densities = []
            for points in xyzs_w.float().split(self._point_chunk):
                f_proj = self._project_features(ref_ft, ref_c2w, points)
                h = self.sigmas_net(self.density(points, f_proj))
                densities.append(TruncExp.apply(h[:, 0].float()))
            # The sampled indices can repeat. Keep the original single indexed assignment.
            density_grid_tmp[c, indices] = torch.cat(densities)

        if init:
            # aikui add. decay more the cells that are visible to few cameras
            decay = torch.clamp(decay**(1/self.count_grid), 0.1, 0.95)
        self.density_grid = \
            torch.where(self.density_grid<0,
                        self.density_grid,

                        torch.maximum(self.density_grid*decay, density_grid_tmp))

        mean_density = self.density_grid[self.density_grid>0].mean().item()

        ydz_vren.packbits(self.density_grid, min(mean_density, density_threshold), self.density_bitfield)

        if self.density_grid.max().isnan():
            print('Warning: the density grid contains NaN values.')
        else:
            print('update density grid:', self.density_grid.max())
