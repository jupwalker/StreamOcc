#include "forward.h"
#include "auxiliary.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;


// Perform initial steps for each Gaussian prior to rasterization.
// __global__ void preprocessCUDA(
// 	const int P,
// 	const int* points_xyz,
// 	const int* radii,
// 	const dim3 grid,
// 	uint32_t* tiles_touched)
// {
// 	auto idx = cg::this_grid().thread_rank();
// 	if (idx >= P)
// 		return;

// 	tiles_touched[idx] = 0;

// 	uint3 rect_min, rect_max;
// 	getRect(points_xyz + 3 * idx, radii[idx], rect_min, rect_max, grid);
// 	if ((rect_max.x - rect_min.x) * (rect_max.y - rect_min.y) * (rect_max.z - rect_min.z) == 0)
// 		return;

// 	tiles_touched[idx] = (rect_max.z - rect_min.z) * (rect_max.y - rect_min.y) * (rect_max.x - rect_min.x);
// 	printf("Gaussian %u touches %u tiles\n, rect_max:%u, %u, %u, rect_min:%u, %u, %u, resx:%u, resy:%u, resz:%u", idx, (rect_max.z - rect_min.z) * (rect_max.y - rect_min.y) * (rect_max.x - rect_min.x), rect_max.x, rect_max.y, rect_max.z, rect_min.x, rect_min.y, rect_min.z, rect_max.x - rect_min.x, rect_max.y - rect_min.y, rect_max.z - rect_min.z);
// }

__global__ void preprocessCUDA(
	const int P,
	const int* points_xyz,
	const int* radii,
	const dim3 grid,
	uint32_t* tiles_touched)
{
	auto idx = cg::this_grid().thread_rank();
    if (idx >= P) return;

	tiles_touched[idx] = 0;

	uint3 rect_min, rect_max;
	getRect(points_xyz + 3 * idx, radii[idx], rect_min, rect_max, grid);

    int resx = int(rect_max.x) - int(rect_min.x);
    int resy = int(rect_max.y) - int(rect_min.y);
    int resz = int(rect_max.z) - int(rect_min.z);

    if (resx <= 0 || resy <= 0 || resz <= 0)
		return;

    tiles_touched[idx] = resx * resy * resz;
}



// Main rasterization method. Collaboratively works on one tile per
// block, each thread treats one pixel. Alternates between fetching 
// and rasterizing data.
// template <uint32_t CHANNELS>
// __global__ void renderCUDA(
// 	const int N,
// 	const float* __restrict__ pts,
// 	const int* __restrict__ points_int,
// 	const dim3 grid,
// 	const uint2* __restrict__ ranges,
// 	const uint32_t* __restrict__ point_list,
// 	const float* __restrict__ means3D,
// 	const float* __restrict__ cov3D,
// 	const float* __restrict__ opacity,
// 	const float* __restrict__ semantic,
// 	float* __restrict__ out)
// {
//     auto idx = cg::this_grid().thread_rank();
// 	if (idx >= N)
// 	    return;

// 	const int* point_int = points_int + idx * 3;
// 	const int voxel_idx = point_int[0] * grid.y * grid.z + point_int[1] * grid.z + point_int[2];

// 	const float3 point = {pts[3 * idx], pts[3 * idx + 1], pts[3 * idx + 2]};

// 	// Load start/end range of IDs to process in bit sorted list.
// 	uint2 range = ranges[voxel_idx];

// 	// Initialize helper variables
// 	float C[CHANNELS] = { 0 };

// 	for (int i = range.x; i < range.y; i++)
// 	{
// 		int gs_idx = point_list[i];
// 		float3 d = { means3D[gs_idx * 3] - point.x, means3D[gs_idx * 3 + 1] - point.y, means3D[gs_idx * 3 + 2] - point.z };
// 		float power = cov3D[gs_idx * 6] * d.x * d.x + cov3D[gs_idx * 6 + 1] * d.y * d.y + cov3D[gs_idx * 6 + 2] * d.z * d.z;
// 		power = -0.5f * power - (cov3D[gs_idx * 6 + 3] * d.x * d.y + cov3D[gs_idx * 6 + 4] * d.y * d.z + cov3D[gs_idx * 6 + 5] * d.x * d.z);
// 		power = opacity[gs_idx] * exp(power);

// 		for (int ch = 0; ch < CHANNELS; ch++)
// 		{
// 			C[ch] += semantic[CHANNELS * gs_idx + ch] * power;
// 		}
// 	}

// 	// Iterate over batches until all done or range is complete
// 	// All threads that treat valid pixel write out their final
// 	// rendering data to the frame and auxiliary buffers.
// 	for (int ch = 0; ch < CHANNELS; ch++)
// 		out[idx * CHANNELS + ch] = C[ch];
// }

template <uint32_t CHANNELS>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y * BLOCK_Z) renderCUDA(
	int W, int H, int D,
	const float* __restrict__ pts,
	const int* __restrict__ points_int,
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	const uint32_t* __restrict__ per_tile_bucket_offset, uint32_t* __restrict__ bucket_to_tile,
	const float* __restrict__ means3D,
	const float* __restrict__ cov3D,
	const float* __restrict__ opacity,
	const float* __restrict__ semantic,
	float* __restrict__ out)
{
	auto block = cg::this_thread_block();
	uint32_t x_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	uint32_t y_blocks = (H + BLOCK_Y - 1) / BLOCK_Y;
	uint32_t z_blocks = (D + BLOCK_Z - 1) / BLOCK_Z;
	
	uint3 vox_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y, block.group_index().z * BLOCK_Z };
	uint3 vox_max = { min(vox_min.x + BLOCK_X, W), min(vox_min.y + BLOCK_Y, H), min(vox_min.z + BLOCK_Z, D) };
	uint3 vox = { vox_min.x + block.thread_index().x, vox_min.y + block.thread_index().y, vox_min.z + block.thread_index().z };
	uint32_t vox_id = vox.x * H * D + vox.y * D + vox.z;

	// float3 voxf = { (float)(vox.x), (float)(vox.y), (float)(vox.z) };
	float3 voxf = { pts[vox_id * 3], pts[vox_id * 3 + 1], pts[vox_id * 3 + 2] };
	// printf("voxel (%u,%u,%u), vox_id %u, pts: (%f,%f,%f)\n", vox.x, vox.y, vox.z, vox_id, pts[vox_id * 3], pts[vox_id * 3 + 1], pts[vox_id * 3 + 2]);

	bool inside = vox.x < W && vox.y < H && vox.z < D;
	bool done = !inside;

	uint32_t tile_id = block.group_index().x * y_blocks * z_blocks + block.group_index().y * z_blocks + block.group_index().z;
	uint2 range = ranges[tile_id];
	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1)  / BLOCK_SIZE);
	int toDo = range.y - range.x;

	// what is the number of buckets before me? what is my offset?
	uint32_t bbm = tile_id == 0 ? 0 : per_tile_bucket_offset[tile_id - 1];
	// let's first quickly also write the bucket-to-tile mapping
	int num_buckets = (toDo + 31) / 32;
	for (int i = 0; i < (num_buckets + BLOCK_SIZE - 1) / BLOCK_SIZE; ++i) {
		int bucket_idx = i * BLOCK_SIZE + block.thread_rank();
		if (bucket_idx < num_buckets) {
			bucket_to_tile[bbm + bucket_idx] = tile_id;
		}
	}

	__shared__ int gs_id[BLOCK_SIZE];
	__shared__ float3 gs_xyz[BLOCK_SIZE];
	__shared__ float3 gs_cov_diag[BLOCK_SIZE];
	__shared__ float3 gs_cov_offdiag[BLOCK_SIZE];
	__shared__ float gs_opacity[BLOCK_SIZE];

	float C[CHANNELS] = { 0 };

	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		int num_done = __syncthreads_count(done);
		if (num_done == BLOCK_SIZE)
			break;

		// Load batch of data into shared memory
		int progress = i * BLOCK_SIZE + block.thread_rank();
		if (progress < range.y - range.x)
	{
			int gs_idx = point_list[range.x + progress];
			gs_id[block.thread_rank()] = gs_idx;
			gs_xyz[block.thread_rank()] = make_float3(
				means3D[gs_idx * 3],
				means3D[gs_idx * 3 + 1],
				means3D[gs_idx * 3 + 2]);
			gs_cov_diag[block.thread_rank()] = make_float3(
				cov3D[gs_idx * 6],
				cov3D[gs_idx * 6 + 1],
				cov3D[gs_idx * 6 + 2]);
			gs_cov_offdiag[block.thread_rank()] = make_float3(
				cov3D[gs_idx * 6 + 3],
				cov3D[gs_idx * 6 + 4],
				cov3D[gs_idx * 6 + 5]);
			gs_opacity[block.thread_rank()] = opacity[gs_idx];
		}
		block.sync();

		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			float3 xyz = gs_xyz[j];
			float3 d = { xyz.x - voxf.x, xyz.y - voxf.y, xyz.z - voxf.z };
			// printf("voxel (%u,%u,%u), xyz (%f,%f,%f), voxf (%f,%f,%f)\n",
			// 		vox.x, vox.y, vox.z,
			// 		xyz.x, xyz.y, xyz.z,
			// 		voxf.x, voxf.y, voxf.z);
			float power = gs_cov_diag[j].x * d.x * d.x + gs_cov_diag[j].y * d.y * d.y + gs_cov_diag[j].z * d.z * d.z;
			power = -0.5f * power - (gs_cov_offdiag[j].x * d.x * d.y + gs_cov_offdiag[j].y * d.y * d.z + gs_cov_offdiag[j].z * d.x * d.z);
			power = gs_opacity[j] * exp(power);

			if (power <= 0.0f)
			    continue;

			for (int ch = 0; ch < CHANNELS; ch++)
			{
					C[ch] += semantic[gs_id[j] * CHANNELS + ch] * power;
					// printf("power: %f\n", power);
			}
		}
	}
	if (inside)
	{
	for (int ch = 0; ch < CHANNELS; ch++)
			out[vox_id * CHANNELS + ch] = C[ch];
	}
}

void FORWARD::render(
	const int W,
	const int H,
	const int D,
	const float* pts,
	const int* points_int,
	const dim3 grid,
	const dim3 block,
	const uint2* ranges,
	const uint32_t* point_list,
	const uint32_t* per_tile_bucket_offset, uint32_t* bucket_to_tile,
	const float* means3D,
	const float* cov3D,
	const float* opacity,
	const float* semantic,
	float* out)
{
	renderCUDA<NUM_CHANNELS> << <grid, block >> > (
		W, H, D, 
		pts,
		points_int,
		ranges,
		point_list,
		per_tile_bucket_offset, bucket_to_tile,
		means3D,
		cov3D,
		opacity,
		semantic,
		out);
}


void FORWARD::preprocess(
	const int P,
	const int* points_xyz,
	const int* radii,
	const dim3 grid,
	uint32_t* tiles_touched)
{
	preprocessCUDA << <(P + 255) / 256, 256 >> > (
		P,
		points_xyz,
		radii,
		grid,
		tiles_touched
	);
}