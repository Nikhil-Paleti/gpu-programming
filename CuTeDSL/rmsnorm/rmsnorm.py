import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import from_dlpack
from cutlass.memory.smem import SmemAllocator

@cute.kernel
def rmsnorm_kernel(
    x_tiled: cute.Tensor,
    w_tiled: cute.Tensor,
    y_tiled: cute.Tensor,
    tcoord: cute.Tensor,
    tiled_copy: cute.TiledCopy,
    eps: cutlass.Float32,
    shape: cute.Shape,
) -> None:
    tx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()

    # Block slices
    x_block = x_tiled[((None, None), (bx, 0))]
    w_block = w_tiled[((None, None), (0, 0))]
    y_block = y_tiled[((None, None), (bx, 0))]
    coord_block = tcoord[((None, None), (bx, 0))]

    # Thread views
    thr_copy = tiled_copy.get_slice(tx)
    x_thread = thr_copy.partition_S(x_block)
    w_thread = thr_copy.partition_S(w_block)
    y_thread = thr_copy.partition_D(y_block)
    coord_thread = thr_copy.partition_S(coord_block)
    # Shape is ((elements_per_inst, num_inst), repeat_m, repeat_n); pick element 0 of each inst
    coord_pred = coord_thread[((0, None), None, None)]

    # Register allocations
    x_rmem = cute.make_rmem_tensor_like(x_thread)
    w_rmem = cute.make_rmem_tensor_like(w_thread)
    y_rmem = cute.make_rmem_tensor_like(y_thread)
    pred = cute.make_rmem_tensor_like(coord_pred, cutlass.Boolean)

    # Predicate fill
    for i in cutlass.range_constexpr(cute.size(pred)):
        pred[i] = cute.elem_less(coord_pred[i], shape)

    # Load x and w into registers (zero out-of-bounds x slots before squaring)
    x_rmem.fill(0.0)
    cute.copy(tiled_copy, x_thread, x_rmem, pred=pred)
    cute.copy(tiled_copy, w_thread, w_rmem, pred=pred)

    # Thread-level sum of squares
    x_val = x_rmem.load()
    x_sq = x_val * x_val
    thread_sum = x_sq.reduce(cute.ReductionOp.ADD, 0.0, reduction_profile=0)

    # Warp-level reduction
    warp_sum = cute.arch.warp_reduction_sum(thread_sum)

    # Block-level reduction across 8 warps in shared memory
    smem = SmemAllocator()
    warp_sums = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8), byte_alignment=16)
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    if lane == 0:
        warp_sums[warp] = warp_sum
    cute.arch.sync_threads()
    row_sum = warp_sums.load().reduce(cute.ReductionOp.ADD, 0.0, reduction_profile=0)

    # Normalize and store
    inv_rms = cute.math.rsqrt(row_sum / cutlass.Float32(shape[1]) + eps)
    y_rmem.store(x_val * inv_rms * w_rmem.load())
    cute.copy(tiled_copy, y_rmem, y_thread, pred=pred)

@cute.jit
def rmsnorm(
    x: cute.Tensor,
    w: cute.Tensor,
    y: cute.Tensor,
    eps: cutlass.Float32,
) -> None:
    thr_layout = cute.make_layout(shape=(1, 256), stride=(256, 1))
    val_layout = cute.make_layout(shape=(1, 4), stride=(4, 1))
    tiler_mn, layout_tv = cute.make_layout_tv(thr_layout, val_layout)

    copy_op = cute.nvgpu.CopyUniversalOp()
    copy_atom = cute.make_copy_atom(copy_op, copy_internal_type=x.element_type)
    tiled_copy = cute.make_tiled_copy_tv(copy_atom, thr_layout, val_layout)

    x_tiled = cute.zipped_divide(x, tiler_mn)
    y_tiled = cute.zipped_divide(y, tiler_mn)
    w_2d = cute.make_tensor(w.iterator, cute.make_layout(x.shape, stride=(0, 1)))
    w_tiled = cute.zipped_divide(w_2d, tiler_mn)
    id_x = cute.make_identity_tensor(x.shape)
    tcoord = cute.zipped_divide(id_x, tiler_mn)

    rmsnorm_kernel(x_tiled, w_tiled, y_tiled, tcoord, tiled_copy, eps, x.shape).launch(
        grid=(x_tiled.shape[1][0], 1, 1),
        block=(cute.size(thr_layout), 1, 1),
    )

def main() -> None:
    eps = 1e-6
    for M, N in [(1024, 1024), (129, 896), (37, 513), (1, 1)]:
        x = torch.randn((M, N), dtype=torch.float32, device="cuda")
        w = torch.randn((N,), dtype=torch.float32, device="cuda")
        y = torch.full_like(x, float("nan"))
        rmsnorm(from_dlpack(x), from_dlpack(w), from_dlpack(y), eps)
        torch.cuda.synchronize()
        ref = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * x * w
        torch.testing.assert_close(y, ref)
        print(f"Passed ({M}, {N})")


if __name__ == "__main__":
    main()
