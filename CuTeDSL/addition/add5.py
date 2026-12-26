import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import from_dlpack

@cute.kernel
def add_kernel(
    ta: cute.Tensor,
    tb: cute.Tensor,
    tc: cute.Tensor,
    tcoord: cute.Tensor,
    tiled_copy: cute.TiledCopy,
    shape: cute.Shape,
) -> None:
    tx, _, _ = cute.arch.thread_idx()
    bx, by, _, = cute.arch.block_idx()

    # Block slices
    a_block = ta[((None, None), (bx, by))]
    b_block = tb[((None, None), (bx, by))]
    c_block = tc[((None, None), (bx, by))]
    coord_block = tcoord[((None, None), (bx, by))]

    # Thread views
    thr_copy = tiled_copy.get_slice(tx)
    a_thread = thr_copy.partition_S(a_block)
    b_thread = thr_copy.partition_S(b_block)
    c_thread = thr_copy.partition_D(c_block)
    coord_thread = thr_copy.partition_S(coord_block)
    # Shape is ((elements_per_inst, num_inst), repeat_m, repeat_n); pick element 0 of each inst
    coord_pred = coord_thread[((0, None), None, None)]

    # Register allocations
    a_rmem = cute.make_rmem_tensor_like(a_thread)
    b_rmem = cute.make_rmem_tensor_like(b_thread)
    c_rmem = cute.make_rmem_tensor_like(c_thread)
    pred = cute.make_rmem_tensor_like(coord_pred, cutlass.Boolean)

    # Predicate fill
    for i in cutlass.range_constexpr(cute.size(pred)):
        pred[i] = cute.elem_less(coord_pred[i], shape)

    # Load, add, and store
    cute.copy(tiled_copy, a_thread, a_rmem, pred=pred)
    cute.copy(tiled_copy, b_thread, b_rmem, pred=pred)

    c_rmem.store(a_rmem.load() + b_rmem.load())

    cute.copy(tiled_copy, c_rmem, c_thread, pred=pred)

@cute.jit
def add(a: cute.Tensor, b: cute.Tensor, c: cute.Tensor) -> None:
    thr_layout = cute.make_layout(shape=(4, 64), stride=(64, 1))
    val_layout = cute.make_layout(shape=(1, 4), stride=(4, 1))
    tiler_mn, tv_layout = cute.make_layout_tv(
        thr_layout,
        val_layout
    )

    copy_op = cute.nvgpu.CopyUniversalOp()
    copy_atom = cute.make_copy_atom(copy_op, a.element_type)
    tiled_copy= cute.make_tiled_copy_tv(copy_atom, thr_layout, val_layout)

    ta = cute.zipped_divide(a, tiler_mn)
    tb = cute.zipped_divide(b, tiler_mn)
    tc = cute.zipped_divide(c, tiler_mn)
    id_c = cute.make_identity_tensor(c.shape)
    tcoord = cute.zipped_divide(id_c, tiler_mn)

    add_kernel(ta, tb, tc, tcoord, tiled_copy, c.shape).launch(
        grid=(ta.shape[1][0], ta.shape[1][1], 1),
        block=(cute.size(thr_layout), 1, 1)
    )

def main() -> None:
    M, N = 1024, 1024
    a = torch.rand([M, N], dtype=torch.float32, device="cuda")
    b = torch.rand([M, N], dtype=torch.float32, device="cuda")
    c = torch.zeros_like(a)
    add(from_dlpack(a), from_dlpack(b), from_dlpack(c))
    torch.cuda.synchronize()
    torch.testing.assert_close(c, a + b)


if __name__ == "__main__":
    main()
    
