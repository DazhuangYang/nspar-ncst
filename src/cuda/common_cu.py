import torch
import ydz_vren
import os

# Preserve the research default while allowing an explicit launcher override.
os.environ.setdefault('CUDA_LAUNCH_BLOCKING', '1')

class feature_match_cu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, cam_in, est_c2w, point):
        u_pos, v_pos = ydz_vren.feature_match_fw_c(cam_in, est_c2w.contiguous(), point)

        ctx.save_for_backward(cam_in, est_c2w, point)

        return u_pos, v_pos
    
    @staticmethod
    def backward(ctx, dL_du_pos, dL_dv_pos):
        cam_in, est_c2w, point = ctx.saved_tensors
        dL_dpoint = ydz_vren.feature_match_bw_c(cam_in, est_c2w, point, dL_du_pos.contiguous(), dL_dv_pos.contiguous())

        return None, None, dL_dpoint
    
class feature_sample_cu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gt_ft, u_pos, v_pos):
        f_proj = ydz_vren.feature_sample_fw_c(gt_ft.contiguous(), u_pos, v_pos)

        ctx.save_for_backward(gt_ft.contiguous(), u_pos, v_pos)

        return f_proj
    
    @staticmethod
    def backward(ctx, dL_df_proj):
        gt_ft, u_pos, v_pos = ctx.saved_tensors
        dL_du, dL_dv = ydz_vren.feature_sample_bw_c(gt_ft, u_pos, v_pos, dL_df_proj.contiguous())

        return None, dL_du, dL_dv
    

class deep_mask_cu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, est_c2w, point):
        deep_m = ydz_vren.deep_mask_fw_c(est_c2w, point)

        ctx.save_for_backward(est_c2w, point)

        return deep_m
    
    @staticmethod
    def backward(ctx, dL_ddeep_m):
        est_c2w, point = ctx.saved_tensors
        dL_dpoint = ydz_vren.deep_mask_bw_c(est_c2w, point, dL_ddeep_m.contiguous())

        return None, dL_dpoint

