#include "utils.h"
#include <thrust/execution_policy.h>
#include <thrust/scan.h>

template <typename scalar_t>
__global__ void feature_match_fw_kernel(
    const torch::PackedTensorAccessor<scalar_t, 1, torch::RestrictPtrTraits, size_t> cam_in,
    const torch::PackedTensorAccessor<scalar_t, 3, torch::RestrictPtrTraits, size_t> est_c2w,
    const torch::PackedTensorAccessor<scalar_t, 2, torch::RestrictPtrTraits, size_t> point,
    torch::PackedTensorAccessor<scalar_t, 2, torch::RestrictPtrTraits, size_t> u_pos,
    torch::PackedTensorAccessor<scalar_t, 2, torch::RestrictPtrTraits, size_t> v_pos
){
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = blockIdx.y * blockDim.y + threadIdx.y;

    const int K = point.size(0);
    const int N = est_c2w.size(0);

    if (k >= K || n >= N) return;


    float ref_w2c[3][3], ref_pos[3], ref_point[3], ref_point_c[3];

    int i, j;
    for (i = 0; i<3; i++)
    {
        for (j = 0; j<3; j++)
            ref_w2c[i][j] = est_c2w[n][j][i];

        ref_pos[i] = est_c2w[n][i][3];
        ref_point[i] = point[k][i] - ref_pos[i];
    }
    for (i = 0; i<3; i++)
    {
        ref_point_c[i] = 0;
        for (j = 0; j<3; j++)
            ref_point_c[i] += ref_w2c[i][j] * ref_point[j];
    }

    u_pos[n][k] = cam_in[0] * ref_point_c[0] / abs(ref_point_c[2]) + cam_in[2];
    v_pos[n][k] = cam_in[1] * ref_point_c[1] / abs(ref_point_c[2]) + cam_in[3];

}

std::vector<torch::Tensor> feature_match_fw_cu(
    torch::Tensor cam_in,
    torch::Tensor est_c2w,
    torch::Tensor point
){
    const int K = point.size(0);
    const int N = est_c2w.size(0);

    torch::Tensor u_pos = torch::zeros({N, K}, est_c2w.options());
    torch::Tensor v_pos = torch::zeros({N, K}, est_c2w.options());

    const dim3 threads(256, 4);
    const dim3 blocks((K + threads.x - 1) / threads.x, (N + threads.y - 1) / threads.y);

    AT_DISPATCH_FLOATING_TYPES(est_c2w.type(), "feature_match_fw_kernel", ([&] {
        feature_match_fw_kernel<scalar_t><<<blocks, threads>>>(
            cam_in.packed_accessor<scalar_t, 1, torch::RestrictPtrTraits, size_t>(),
            est_c2w.packed_accessor<scalar_t, 3, torch::RestrictPtrTraits, size_t>(),
            point.packed_accessor<scalar_t, 2, torch::RestrictPtrTraits, size_t>(),
            u_pos.packed_accessor<scalar_t, 2, torch::RestrictPtrTraits, size_t>(),
            v_pos.packed_accessor<scalar_t, 2, torch::RestrictPtrTraits, size_t>()
        );
    }));

    return {u_pos, v_pos};
}

template <typename scalar_t>
__global__ void feature_match_bw_kernel(
    const torch::PackedTensorAccessor<scalar_t, 1, torch::RestrictPtrTraits, size_t> cam_in,
    const torch::PackedTensorAccessor<scalar_t, 3, torch::RestrictPtrTraits, size_t> est_c2w,
    const torch::PackedTensorAccessor<scalar_t, 2, torch::RestrictPtrTraits, size_t> point,
    const torch::PackedTensorAccessor<scalar_t, 2, torch::RestrictPtrTraits, size_t> dL_du_pos,
    const torch::PackedTensorAccessor<scalar_t, 2, torch::RestrictPtrTraits, size_t> dL_dv_pos,
    torch::PackedTensorAccessor<scalar_t, 3, torch::RestrictPtrTraits, size_t> dL_dpoint
){
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = blockIdx.y * blockDim.y + threadIdx.y;

    const int K = point.size(0);
    const int N = est_c2w.size(0);

    if (k >= K || n >= N) return;

    const float kx = cam_in[0] / cam_in[2];
    const float ky = cam_in[1] / cam_in[3];

    float ref_w2c[3][3], ref_pos[3], ref_point[3], ref_point_c[3];

    int i, j;
    for (i = 0; i<3; i++)
    {
        for (j = 0; j<3; j++)
            ref_w2c[i][j] = est_c2w[n][j][i];

        ref_pos[i] = est_c2w[n][i][3];
        ref_point[i] = point[k][i] - ref_pos[i];
    }
    for (i = 0; i<3; i++)
    {
        ref_point_c[i] = 0;
        for (j = 0; j<3; j++)
            ref_point_c[i] += ref_w2c[i][j] * ref_point[j];
    }

    dL_dpoint[n][k][0] = (kx * (ref_w2c[0][0] * abs(ref_point_c[2]) - ref_w2c[2][0] * ref_point_c[0]) / pow(ref_point_c[2], 2)) * dL_du_pos[n][k];
    dL_dpoint[n][k][1] = (kx * (ref_w2c[0][1] * abs(ref_point_c[2]) - ref_w2c[2][1] * ref_point_c[0]) / pow(ref_point_c[2], 2)) * dL_du_pos[n][k];
    dL_dpoint[n][k][2] = (kx * (ref_w2c[0][2] * abs(ref_point_c[2]) - ref_w2c[2][2] * ref_point_c[0]) / pow(ref_point_c[2], 2)) * dL_du_pos[n][k];
    dL_dpoint[n][k][0] += (ky * (ref_w2c[1][0] * abs(ref_point_c[2]) - ref_w2c[2][0] * ref_point_c[1]) / pow(ref_point_c[2], 2)) * dL_dv_pos[n][k];
    dL_dpoint[n][k][1] += (ky * (ref_w2c[1][1] * abs(ref_point_c[2]) - ref_w2c[2][1] * ref_point_c[1]) / pow(ref_point_c[2], 2)) * dL_dv_pos[n][k];
    dL_dpoint[n][k][2] += (ky * (ref_w2c[1][2] * abs(ref_point_c[2]) - ref_w2c[2][2] * ref_point_c[1]) / pow(ref_point_c[2], 2)) * dL_dv_pos[n][k];

    dL_dpoint[n][k][2] *= (ref_point_c[2] > 0) - (ref_point_c[2] < 0);

}

torch::Tensor feature_match_bw_cu(
    torch::Tensor cam_in,
    torch::Tensor est_c2w,
    torch::Tensor point,
    torch::Tensor dL_du_pos,
    torch::Tensor dL_dv_pos
){
    const int K = point.size(0);
    const int N = est_c2w.size(0);
    torch::Tensor dL_dpoint = torch::zeros({N, K, 3}, point.options());

    const dim3 threads(256, 4);
    const dim3 blocks((K + threads.x - 1) / threads.x, (N + threads.y - 1) / threads.y);

    AT_DISPATCH_FLOATING_TYPES(est_c2w.type(), "feature_match_bw_kernel", ([&] {
        feature_match_bw_kernel<scalar_t><<<blocks, threads>>>(
            cam_in.packed_accessor<scalar_t, 1, torch::RestrictPtrTraits, size_t>(),
            est_c2w.packed_accessor<scalar_t, 3, torch::RestrictPtrTraits, size_t>(),
            point.packed_accessor<scalar_t, 2, torch::RestrictPtrTraits, size_t>(),
            dL_du_pos.packed_accessor<scalar_t, 2, torch::RestrictPtrTraits, size_t>(),
            dL_dv_pos.packed_accessor<scalar_t, 2, torch::RestrictPtrTraits, size_t>(),
            dL_dpoint.packed_accessor<scalar_t, 3, torch::RestrictPtrTraits, size_t>()
        );
    }));

    return dL_dpoint;
}



template <typename scalar_t>
__global__ void deep_mask_fw_kernel(
    const torch::PackedTensorAccessor<scalar_t, 3, torch::RestrictPtrTraits, size_t> est_c2w,
    const torch::PackedTensorAccessor<scalar_t, 2, torch::RestrictPtrTraits, size_t> point,
    torch::PackedTensorAccessor<scalar_t, 2, torch::RestrictPtrTraits, size_t> deep
){
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = blockIdx.y * blockDim.y + threadIdx.y;

    const int K = point.size(0);
    const int N = est_c2w.size(0);

    if (k >= K || n >= N) return;

    int i;
    deep[n][k] = 0;
    for (i = 0; i<3; i++)
    {
        deep[n][k] += est_c2w[n][i][2] * (point[k][i] - est_c2w[n][i][3]);
    }
}


torch::Tensor deep_mask_fw_cu(
    torch::Tensor est_c2w,
    torch::Tensor point
){
    const int K = point.size(0);
    const int N = est_c2w.size(0);

    torch::Tensor deep = torch::zeros({N, K}, est_c2w.options());

    const dim3 threads(16, 16);
    const dim3 blocks((K + threads.x - 1) / threads.x, (N + threads.y - 1) / threads.y);

    AT_DISPATCH_FLOATING_TYPES(est_c2w.type(), "deep_mask_fw_kernel", ([&] {
        deep_mask_fw_kernel<scalar_t><<<blocks, threads>>>(
            est_c2w.packed_accessor<scalar_t, 3, torch::RestrictPtrTraits, size_t>(),
            point.packed_accessor<scalar_t, 2, torch::RestrictPtrTraits, size_t>(),
            deep.packed_accessor<scalar_t, 2, torch::RestrictPtrTraits, size_t>()
        );
    }));

    return deep;
}


template <typename scalar_t>
__global__ void deep_mask_bw_kernel(
    const torch::PackedTensorAccessor<scalar_t, 3, torch::RestrictPtrTraits, size_t> est_c2w,
    const torch::PackedTensorAccessor<scalar_t, 2, torch::RestrictPtrTraits, size_t> point,
    const torch::PackedTensorAccessor<scalar_t, 2, torch::RestrictPtrTraits, size_t> dL_ddeep,
    torch::PackedTensorAccessor<scalar_t, 3, torch::RestrictPtrTraits, size_t> dL_dpoint
){
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = blockIdx.y * blockDim.y + threadIdx.y;

    const int K = point.size(0);
    const int N = est_c2w.size(0);

    if (k >= K || n >= N) return;

    dL_dpoint[n][k][0] = est_c2w[n][0][2]* dL_ddeep[n][k];
    dL_dpoint[n][k][1] = est_c2w[n][1][2]* dL_ddeep[n][k];
    dL_dpoint[n][k][2] = est_c2w[n][2][2]* dL_ddeep[n][k];
}


torch::Tensor deep_mask_bw_cu(
    torch::Tensor est_c2w,
    torch::Tensor point,
    torch::Tensor dL_ddeep
){
    const int K = point.size(0);
    const int N = est_c2w.size(0);
    torch::Tensor dL_dpoint = torch::zeros({N, K, 3}, point.options());

    const dim3 threads(16, 16);
    const dim3 blocks((K + threads.x - 1) / threads.x, (N + threads.y - 1) / threads.y);

    AT_DISPATCH_FLOATING_TYPES(est_c2w.type(), "deep_mask_bw_kernel", ([&] {
        deep_mask_bw_kernel<scalar_t><<<blocks, threads>>>(
            est_c2w.packed_accessor<scalar_t, 3, torch::RestrictPtrTraits, size_t>(),
            point.packed_accessor<scalar_t, 2, torch::RestrictPtrTraits, size_t>(),
            dL_ddeep.packed_accessor<scalar_t, 2, torch::RestrictPtrTraits, size_t>(),
            dL_dpoint.packed_accessor<scalar_t, 3, torch::RestrictPtrTraits, size_t>()
        );
    }));

    return dL_dpoint;
}



template <typename scalar_t>
__global__ void feature_sample_fw_kernel(
    const torch::PackedTensorAccessor<scalar_t, 4, torch::RestrictPtrTraits, size_t> gt_ft,
    const torch::PackedTensorAccessor<scalar_t, 2, torch::RestrictPtrTraits, size_t> u_pos,
    const torch::PackedTensorAccessor<scalar_t, 2, torch::RestrictPtrTraits, size_t> v_pos,
    torch::PackedTensorAccessor<scalar_t, 3, torch::RestrictPtrTraits, size_t> f_proj
){
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = blockIdx.y * blockDim.y + threadIdx.y;
    if (k >= u_pos.size(1) || n >= gt_ft.size(0))
        return;

    const int C = gt_ft.size(1);
    const int H = gt_ft.size(2);
    const int W = gt_ft.size(3);

    scalar_t u = ( u_pos[n][k] + 1) * 0.5 * (W - 1);
    scalar_t v = ( v_pos[n][k] + 1) * 0.5 * (H - 1);

    // Clamp u and v to valid range
    u = min(max(u, static_cast<scalar_t>(0)), static_cast<scalar_t>(W - 1));
    v = min(max(v, static_cast<scalar_t>(0)), static_cast<scalar_t>(H - 1));

    int u1 = static_cast<int>(u);
    int v1 = static_cast<int>(v);
    int u2 = min(u1 + 1, W - 1);
    int v2 = min(v1 + 1, H - 1);

    scalar_t du = u - u1;
    scalar_t dv = v - v1;

    for (int c = 0; c < C; ++c){
        scalar_t val = du * dv * gt_ft[n][c][v2][u2];
        val += (1 - du) * dv * gt_ft[n][c][v2][u1];
        val += du * (1 - dv) * gt_ft[n][c][v1][u2];
        val += (1 - du) * (1 - dv) * gt_ft[n][c][v1][u1];
        f_proj[n][c][k] = val;
    }
}

torch::Tensor feature_sample_fw_cu(
    torch::Tensor gt_ft,
    torch::Tensor u_pos,
    torch::Tensor v_pos
){
    const int K = u_pos.size(1);
    const int N = gt_ft.size(0);
    const int C = gt_ft.size(1);

    torch::Tensor f_proj = torch::zeros({N, C, K}, gt_ft.options());

    const dim3 threads(32, 8);

    const dim3 blocks((K + threads.x - 1) / threads.x, (N + threads.y - 1) / threads.y);

    AT_DISPATCH_FLOATING_TYPES(gt_ft.type(), "feature_sample_fw_kernel", ([&] {
        feature_sample_fw_kernel<scalar_t><<<blocks, threads>>>(
            gt_ft.packed_accessor<scalar_t, 4, torch::RestrictPtrTraits, size_t>(),
            u_pos.packed_accessor<scalar_t, 2, torch::RestrictPtrTraits, size_t>(),
            v_pos.packed_accessor<scalar_t, 2, torch::RestrictPtrTraits, size_t>(),
            f_proj.packed_accessor<scalar_t, 3, torch::RestrictPtrTraits, size_t>()
        );
    }));

    return f_proj;
}


template <typename scalar_t>
__global__ void feature_sample_bw_kernel(
    const torch::PackedTensorAccessor<scalar_t, 4, torch::RestrictPtrTraits, size_t> gt_ft,
    const torch::PackedTensorAccessor<scalar_t, 2, torch::RestrictPtrTraits, size_t> u_pos,
    const torch::PackedTensorAccessor<scalar_t, 2, torch::RestrictPtrTraits, size_t> v_pos,
    const torch::PackedTensorAccessor<scalar_t, 3, torch::RestrictPtrTraits, size_t> dL_df_proj,
    torch::PackedTensorAccessor<scalar_t, 3, torch::RestrictPtrTraits, size_t> dL_du,
    torch::PackedTensorAccessor<scalar_t, 3, torch::RestrictPtrTraits, size_t> dL_dv
){
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = blockIdx.y * blockDim.y + threadIdx.y;

    if (k >= u_pos.size(1) || n >= gt_ft.size(0))
        return;

    const int C = gt_ft.size(1);
    const int H = gt_ft.size(2);
    const int W = gt_ft.size(3);

    if (u_pos[n][k] > 1.0f || u_pos[n][k] < -1.0f || v_pos[n][k] > 1.0f || v_pos[n][k] < -1.0f)
    {
        for (int c = 0; c < C; ++c){
            dL_du[c][n][k] = 0;
            dL_dv[c][n][k] = 0;
        }
    }
    else
    {
        scalar_t u = ( u_pos[n][k] + 1) * 0.5 * (W - 1);
        scalar_t v = ( v_pos[n][k] + 1) * 0.5 * (H - 1);

        int u1 = static_cast<int>(u);
        int v1 = static_cast<int>(v);
        int u2 = min(u1 + 1, W - 1);
        int v2 = min(v1 + 1, H - 1);

        scalar_t du = u - u1;
        scalar_t dv = v - v1;

        for (int c = 0; c < C; ++c) {
            scalar_t dL = dL_df_proj[n][c][k];

            scalar_t grad_u = (dv * (gt_ft[n][c][v2][u2] - gt_ft[n][c][v2][u1]))
                            + ((1 - dv) * (gt_ft[n][c][v1][u2] - gt_ft[n][c][v1][u1]));
            grad_u *= dL * 0.5f * (W - 1);
            dL_du[c][n][k] = grad_u;

            scalar_t grad_v = (du * (gt_ft[n][c][v2][u2] - gt_ft[n][c][v1][u2]))
                            + ((1 - du) * (gt_ft[n][c][v2][u1] - gt_ft[n][c][v1][u1]));
            grad_v *= dL * 0.5f * (H - 1);
            dL_dv[c][n][k] = grad_v;
        }

    }

}

std::vector<torch::Tensor> feature_sample_bw_cu(
    torch::Tensor gt_ft,
    torch::Tensor u_pos,
    torch::Tensor v_pos,
    torch::Tensor dL_df_proj
){
    const int K = v_pos.size(1);
    const int N = gt_ft.size(0);
    const int C = gt_ft.size(1);

    torch::Tensor dL_du = torch::zeros({C, N, K}, gt_ft.options());
    torch::Tensor dL_dv = torch::zeros({C, N, K}, gt_ft.options());

    const dim3 threads(32, 8);
    const dim3 blocks((K + threads.x - 1) / threads.x, (N + threads.y - 1) / threads.y);

    AT_DISPATCH_FLOATING_TYPES(gt_ft.type(), "feature_sample_bw_kernel", ([&] {
        feature_sample_bw_kernel<scalar_t><<<blocks, threads>>>(
            gt_ft.packed_accessor<scalar_t, 4, torch::RestrictPtrTraits, size_t>(),
            u_pos.packed_accessor<scalar_t, 2, torch::RestrictPtrTraits, size_t>(),
            v_pos.packed_accessor<scalar_t, 2, torch::RestrictPtrTraits, size_t>(),
            dL_df_proj.packed_accessor<scalar_t, 3, torch::RestrictPtrTraits, size_t>(),
            dL_du.packed_accessor<scalar_t, 3, torch::RestrictPtrTraits, size_t>(),
            dL_dv.packed_accessor<scalar_t, 3, torch::RestrictPtrTraits, size_t>()
        );
    }));

    return {dL_du, dL_dv};
}
