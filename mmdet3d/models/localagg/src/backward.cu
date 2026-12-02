#include "backward.h"
#include "auxiliary.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

// Perform initial steps for each Gaussian prior to rasterization.
__global__ void preprocessCUDA(
	const int N,
	const int* points_xyz,
	const dim3 grid,
	int* voxel2pts)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= N)
		return;

	// int voxel_idx = points_xyz[3 * idx] * grid.y * grid.z + points_xyz[3 * idx + 1] * grid.z + points_xyz[3 * idx + 2];
	int voxel_idx = points_xyz[3 * idx] * 200 * 16 + points_xyz[3 * idx + 1] * 16 + points_xyz[3 * idx + 2];
	voxel2pts[voxel_idx] = idx;
}


template <uint32_t CHANNELS>
__global__ void renderCUDA(
	const int P,
	const int B,
	const uint32_t* per_bucket_tile_offset,
	const uint32_t* bucket_to_tile,
	const uint32_t* __restrict__ offsets,
	const uint32_t* __restrict__ point_list_keys_unsorted,
	const int* __restrict__ voxel2pts,
	const float* __restrict__ pts,
	const float* __restrict__ means3D,
	const float* __restrict__ cov3D,
	const float* __restrict__ opacity,
	const float* __restrict__ semantic,
	const float* __restrict__ out_grad,
	float* __restrict__ means3D_grad,
	float* __restrict__ opacity_grad,
	float* __restrict__ semantics_grad,
	float* __restrict__ cov3D_grad)
{
    auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
	    return;

	uint32_t start = (idx == 0) ? 0 : offsets[idx - 1];
	uint32_t end = offsets[idx];
	
	const float3 means = {means3D[3 * idx], means3D[3 * idx + 1], means3D[3 * idx + 2]};
	const float3 cov1 = {cov3D[6 * idx], cov3D[6 * idx + 1], cov3D[6 * idx + 2]};
	const float3 cov2 = {cov3D[6 * idx + 3], cov3D[6 * idx + 4], cov3D[6 * idx + 5]};
	const float opa = opacity[idx];
	float sem[CHANNELS] = {0};
	for (int ch = 0; ch < CHANNELS; ch++)
	{
		sem[ch] = semantic[idx * CHANNELS + ch];
	}

	float means_grad[3] = {0};
	float opa_grad = 0;
	float semantic_grad[CHANNELS] = {0};
	float cov_grad[6] = {0};

	for (int i = start; i < end; i++)
	{
		int voxel_idx = point_list_keys_unsorted[i];
		int pts_idx = voxel2pts[voxel_idx];
		if (pts_idx >= 0)
		{
			float3 d = {means.x - pts[pts_idx * 3], means.y - pts[pts_idx * 3 + 1], means.z - pts[pts_idx * 3 + 2]};
			float power = cov1.x * d.x * d.x + cov1.y * d.y * d.y + cov1.z * d.z * d.z;
			power = -0.5f * power - (cov2.x * d.x * d.y + cov2.y * d.y * d.z + cov2.z * d.x * d.z);
			power = exp(power);
			for (int ch = 0; ch < CHANNELS; ch++)
			{
				float curr_out_grad = power * out_grad[pts_idx * CHANNELS + ch];
				opa_grad += sem[ch] * curr_out_grad;
				semantic_grad[ch] += opa * curr_out_grad;
				float cov_grad_coeff = opa * sem[ch] * curr_out_grad;
				cov_grad[0] += -0.5f * cov_grad_coeff * d.x * d.x;
				cov_grad[1] += -0.5f * cov_grad_coeff * d.y * d.y;
				cov_grad[2] += -0.5f * cov_grad_coeff * d.z * d.z;
				cov_grad[3] += -1.0f * cov_grad_coeff * d.x * d.y;
				cov_grad[4] += -1.0f * cov_grad_coeff * d.y * d.z;
				cov_grad[5] += -1.0f * cov_grad_coeff * d.x * d.z;
				means_grad[0] += -1.0f * cov_grad_coeff * (cov1.x * d.x + cov2.x * d.y + cov2.z * d.z);
				means_grad[1] += -1.0f * cov_grad_coeff * (cov1.y * d.y + cov2.x * d.x + cov2.y * d.z);
				means_grad[2] += -1.0f * cov_grad_coeff * (cov1.z * d.z + cov2.y * d.y + cov2.z * d.x);
			}
		}
	}

	means3D_grad[idx * 3] = means_grad[0];
	means3D_grad[idx * 3 + 1] = means_grad[1];
	means3D_grad[idx * 3 + 2] = means_grad[2];
	opacity_grad[idx] = opa_grad;
	for (int ch = 0; ch < CHANNELS; ch++)
	{
		semantics_grad[idx * CHANNELS + ch] = semantic_grad[ch];
	}
	for (int ch = 0; ch < 6; ch++)
	{
		cov3D_grad[idx * 6 + ch] = cov_grad[ch];
	}
}

template <uint32_t CHANNELS>
__global__ void PerGaussianRenderCUDA(
	const uint2* ranges,
	const uint32_t* point_list,
	const int W, const int H, const int D,
	const int B,
	const uint32_t* per_bucket_tile_offset,
	const uint32_t* bucket_to_tile,
	const float* __restrict__ pts,
	const float* __restrict__ means3D,
	const float* __restrict__ cov3D,
	const float* __restrict__ opacity,
	const float* __restrict__ semantic,
	const float* __restrict__ out_grad,
	float* __restrict__ means3D_grad,
	float* __restrict__ opacity_grad,
	float* __restrict__ semantics_grad,
	float* __restrict__ cov3D_grad)
{	
	auto block = cg::this_thread_block();
	auto my_warp = cg::tiled_partition<32>(block);
    uint32_t global_bucket_idx = block.group_index().x * my_warp.meta_group_size() + my_warp.meta_group_rank();
	bool valid_bucket = global_bucket_idx < (uint32_t) B;
	if (!valid_bucket) return;

	bool valid_splat = false;

	uint32_t tile_id, bbm;
	uint2 range;
	int num_splats_in_tile, bucket_idx_in_tile;
	int splat_idx_in_tile, splat_idx_global;

	tile_id = bucket_to_tile[global_bucket_idx];
	range = ranges[tile_id];
	num_splats_in_tile = range.y - range.x;
	// What is the number of buckets before me? what is my offset?
	bbm = tile_id == 0 ? 0 : per_bucket_tile_offset[tile_id - 1];
	bucket_idx_in_tile = global_bucket_idx - bbm;
	splat_idx_in_tile = bucket_idx_in_tile * 32 + my_warp.thread_rank();
	splat_idx_global = range.x + splat_idx_in_tile;
	valid_splat = (splat_idx_in_tile < num_splats_in_tile);

	// Load Gaussian properties into registers
	int gaussian_idx = 0;
	float3 xyz = {0.0f, 0.0f, 0.0f};
	float3 cov_diag = {0.0f, 0.0f, 0.0f};
	float3 cov_offdiag = {0.0f, 0.0f, 0.0f};
	float opa = 0.0f;
	float sem[CHANNELS] = {0.0f};

	if (valid_splat) {
		gaussian_idx = point_list[splat_idx_global];
		xyz = make_float3(means3D[3 * gaussian_idx], means3D[3 * gaussian_idx + 1], means3D[3 * gaussian_idx + 2]);
		cov_diag = make_float3(cov3D[6 * gaussian_idx], cov3D[6 * gaussian_idx + 1], cov3D[6 * gaussian_idx + 2]);
		cov_offdiag = make_float3(cov3D[6 * gaussian_idx + 3], cov3D[6 * gaussian_idx + 4], cov3D[6 * gaussian_idx + 5]);
		opa = opacity[gaussian_idx];
		for (int ch = 0; ch < CHANNELS; ch++)
		{
			sem[ch] = semantic[gaussian_idx * CHANNELS + ch];
		}
	}

	float means_grad[3] = {0};
	float opa_grad = 0;
	float semantic_grad[CHANNELS] = {0};
	float cov_grad[6] = {0};

	// tile metadata
	// const uint32_t x_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	const uint32_t y_blocks = (H + BLOCK_Y - 1) / BLOCK_Y;
	const uint32_t z_blocks = (D + BLOCK_Z - 1) / BLOCK_Z;
	const uint3 tile = {
		tile_id / (y_blocks * z_blocks),
		(tile_id / z_blocks) % y_blocks,
		tile_id % z_blocks
	};
	const uint3 vox_min = {
		tile.x * BLOCK_X,
		tile.y * BLOCK_Y,
		tile.z * BLOCK_Z
	};

	__shared__ float Shared_outgrad[32 * CHANNELS];
	__shared__ float3 Shared_vox[32];

	#pragma unroll
	for (int i = 0; i < BLOCK_SIZE; i++) {
		if (i % 32 == 0) {
			int local_idx = i + my_warp.thread_rank();
			const uint3 vox_load = {
				vox_min.x + (local_idx / (BLOCK_Y * BLOCK_Z)),
				vox_min.y + ((local_idx / BLOCK_Z) % BLOCK_Y),
				vox_min.z + (local_idx % BLOCK_Z)
			};
			const uint32_t vox_load_id = vox_load.x * H * D + vox_load.y * D + vox_load.z;
			// const float3 voxf = {
			// 	(float)(vox.x),
			// 	(float)(vox.y),
			// 	(float)(vox.z)
			// };	
			// float3 voxf = { pts[vox_id * 3], pts[vox_id * 3 + 1], pts[vox_id * 3 + 2] };
			// printf("voxel (%u,%u,%u), voxf (%f,%f,%f)\n",
			// 		vox.x, vox.y, vox.z,
			// 		voxf.x, voxf.y, voxf.z);

			bool valid_vox = (vox_load.x < W) && (vox_load.y < H) && (vox_load.z < D);

			for (int ch = 0; ch < CHANNELS; ch++) {
				Shared_outgrad[my_warp.thread_rank() * CHANNELS + ch] = valid_vox ? out_grad[vox_load_id * CHANNELS + ch] : 0.0f;
				// Shared_outgrad[my_warp.thread_rank() * CHANNELS + ch] = out_grad[vox_id * CHANNELS + ch];
			}
			if (valid_vox) {
				Shared_vox[my_warp.thread_rank()] = make_float3(
					pts[vox_load_id * 3],
					pts[vox_load_id * 3 + 1],
					pts[vox_load_id * 3 + 2]);
			} else {
				Shared_vox[my_warp.thread_rank()] = make_float3(0.0f, 0.0f, 0.0f);
			}
			block.sync();
		}

		const uint3 vox = {
			vox_min.x + (i / (BLOCK_Y * BLOCK_Z)),
			vox_min.y + ((i / BLOCK_Z) % BLOCK_Y),
			vox_min.z + (i % BLOCK_Z)
		};
		const uint32_t vox_id = vox.x * H * D + vox.y * D + vox.z;
		// const float3 voxf = {
		// 	(float)(vox.x),
		// 	(float)(vox.y),
		// 	(float)(vox.z)
		// };
		// float3 voxf = { pts[vox_id * 3], pts[vox_id * 3 + 1], pts[vox_id * 3 + 2] };
		float3 voxf = Shared_vox[i % 32];
		bool valid_vox = (vox.x < W) && (vox.y < H) && (vox.z < D);
		
		if (valid_splat && valid_vox) {
			float3 d = {xyz.x - voxf.x, xyz.y - voxf.y, xyz.z - voxf.z};
			float power = cov_diag.x * d.x * d.x + cov_diag.y * d.y * d.y + cov_diag.z * d.z * d.z;
			power = -0.5f * power - (cov_offdiag.x * d.x * d.y + cov_offdiag.y * d.y * d.z + cov_offdiag.z * d.x * d.z);
			power = exp(power);
			for (int ch = 0; ch < CHANNELS; ch++)
			{
				// float curr_out_grad = power * Shared_outgrad[my_warp.thread_rank() * CHANNELS + ch];
				float curr_out_grad = power * Shared_outgrad[(i % 32) * CHANNELS + ch];
				opa_grad += sem[ch] * curr_out_grad;
				semantic_grad[ch] += opa * curr_out_grad;
				float cov_grad_coeff = opa * sem[ch] * curr_out_grad;
				cov_grad[0] += -0.5f * cov_grad_coeff * d.x * d.x;
				cov_grad[1] += -0.5f * cov_grad_coeff * d.y * d.y;
				cov_grad[2] += -0.5f * cov_grad_coeff * d.z * d.z;
				cov_grad[3] += -1.0f * cov_grad_coeff * d.x * d.y;
				cov_grad[4] += -1.0f * cov_grad_coeff * d.y * d.z;
				cov_grad[5] += -1.0f * cov_grad_coeff * d.x * d.z;
				means_grad[0] += -1.0f * cov_grad_coeff * (cov_diag.x * d.x + cov_offdiag.x * d.y + cov_offdiag.z * d.z);
				means_grad[1] += -1.0f * cov_grad_coeff * (cov_diag.y * d.y + cov_offdiag.x * d.x + cov_offdiag.y * d.z);
				means_grad[2] += -1.0f * cov_grad_coeff * (cov_diag.z * d.z + cov_offdiag.y * d.y + cov_offdiag.z * d.x);
			}
		}

	}

	if (valid_splat) {
		atomicAdd(&means3D_grad[gaussian_idx * 3], means_grad[0]);
		atomicAdd(&means3D_grad[gaussian_idx * 3 + 1], means_grad[1]);
		atomicAdd(&means3D_grad[gaussian_idx * 3 + 2], means_grad[2]);
		atomicAdd(&opacity_grad[gaussian_idx], opa_grad);
		for (int ch = 0; ch < CHANNELS; ch++)
		{
			atomicAdd(&semantics_grad[gaussian_idx * CHANNELS + ch], semantic_grad[ch]);
		}
		for (int ch = 0; ch < 6; ch++)
		{
			atomicAdd(&cov3D_grad[gaussian_idx * 6 + ch], cov_grad[ch]);
		}
	}
}


void BACKWARD::render(
	const uint2* ranges,
	const uint32_t* point_list,
	const int W, const int H, const int D,
	const int B,
	const uint32_t* per_bucket_tile_offset,
	const uint32_t* bucket_to_tile,
	const float* pts,
	const float* means3D,
	const float* cov3D,
	const float* opacity,
	const float* semantic,
	const float* out_grad,
	float* means3D_grad,
	float* opacity_grad,
	float* semantics_grad,
	float* cov3D_grad)
{
	
	const int THREADS = 32;
	PerGaussianRenderCUDA<NUM_CHANNELS> << <((B*32) + THREADS - 1) / THREADS,THREADS>> > (
		ranges,
		point_list,
		W, H, D,
		B,
		per_bucket_tile_offset,
		bucket_to_tile,
		pts,
		means3D,
		cov3D,
		opacity,
		semantic,
		out_grad,
		means3D_grad,
		opacity_grad,
		semantics_grad,
		cov3D_grad);
}

void BACKWARD::preprocess(
	const int N,
	const int* points_xyz,
	const dim3 grid,
	int* voxel2pts)
{
	preprocessCUDA << <(N + 255) / 256, 256 >> > (
		N,
		points_xyz,
		grid,
		voxel2pts
	);
}