"""Run the three draft projections in one Cube grid with original weight layouts."""
import pypto.language as pl


@pl.jit.inline
def project_panel_m16(x: pl.Tensor, weight: pl.Tensor, output: pl.Tensor,
                      col: pl.Scalar[pl.INDEX]):
    acc = pl.create_tensor([16, 128], dtype=pl.FP32)
    for k in pl.pipeline(0, 10, stage=2):
        rows = pl.slice(x, [16, 512], [0, k * 512])
        panel = pl.slice(weight, [128, 512], [col, k * 512])
        acc = pl.matmul_acc(acc, rows, panel, b_trans=True, init_cond=k == 0)
    output[:16, col:col + 128] = pl.cast(acc, pl.BF16, mode="rint")


@pl.jit.inline
def project_panel_m256(x: pl.Tensor, weight: pl.Tensor, output: pl.Tensor,
                       col: pl.Scalar[pl.INDEX]):
    low = pl.tile.create([128, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
    high = pl.tile.create([128, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
    for k in pl.pipeline(0, 20, stage=2):
        coef = pl.load(weight, [col, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
        panel = pl.tile.transpose_view(coef)
        top = pl.load(x, [0, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
        low = pl.tile.matmul_acc(low, top, panel, init_cond=k == 0)
        bottom = pl.load(x, [128, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
        high = pl.tile.matmul_acc(high, bottom, panel, init_cond=k == 0)
    pl.store(high, [128, col], output)
    pl.store(low, [0, col], output)


def make_draft_qkv(rows):
    project_panel = {16: project_panel_m16, 256: project_panel_m256}[rows]

    @pl.jit.inline(auto_scope=False)
    def project_qkv(x: pl.Tensor, qw: pl.Tensor, kw: pl.Tensor, vw: pl.Tensor,
                    q: pl.Tensor, k: pl.Tensor, v: pl.Tensor):
        # Q, K and V have 48, 4 and 4 panels on each TP rank.
        # Schedule them together, so the two four-panel projections do not
        # occupy their own underfilled device dispatches.
        blocks = pl.min(56, pl.system.available_cluster_count())
        for worker in pl.spmd(blocks, name_hint="orth_full_qkv_shared_grid"):
            for panel in pl.range(worker, 56, blocks):
                if panel < 48:
                    project_panel(x, qw, q, panel * 128)
                elif panel < 52:
                    project_panel(x, kw, k, (panel - 48) * 128)
                else:
                    project_panel(x, vw, v, (panel - 52) * 128)

    return project_qkv
