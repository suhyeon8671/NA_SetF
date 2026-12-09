"""F13 Crank–Nicolson versus backward Euler on rough data.

IC-2, n = 40, r = 10 (Δt = r h^2 / alpha = 0.00625).
단면 u(x, 1/2, t) 를 t = Δt, 2Δt, 5Δt 에서 BE, CN, CN + Rannacher 로 그린다.
기준(reference): 반이산 정확해 (사인 모드 전개) — 시간 오차가 없는 해.
g(z) 연결: z = -r λ_max ≈ -8r = -80 에서 g_BE = 1/(1 - z), g_CN = (1 + z/2)/(1 - z/2).
"""
import numpy as np
import matplotlib.pyplot as plt

from heat.problem import grid, ic2, semidiscrete_solution, checkerboard, mode_coefficient, eigenvalues
from heat.steppers import be_step, cn_step, rannacher_start
from experiments.output import save_figure, save_text

METHODS = ["BE", "CN", "CN+Rannacher"]
TITLES = {"BE": "Backward Euler", "CN": "Crank–Nicolson", "CN+Rannacher": "CN + Rannacher start-up"}


def run(method, u0, r, tol, num_steps):
    # 각 스텝 뒤의 해를 모두 저장
    u = u0.copy()
    sols = [u.copy()]
    for m in range(1, num_steps + 1):
        if method == "BE":
            u, _ = be_step(u, r, tol)
        elif method == "CN+Rannacher" and m == 1:
            u, _ = rannacher_start(u, r, tol)
        else:
            u, _ = cn_step(u, r, tol)
        sols.append(u.copy())
    return sols


def main(n=40, alpha=1.0, r=10.0, tol=1e-10, save_steps=(1, 2, 5)):
    h = 1 / n
    dt = r * h**2 / alpha
    num_steps = max(save_steps)
    mid = n // 2                                   # y = 1/2 인 행 (u[행=y, 열=x])
    x = grid(n)
    u0 = ic2(n)
    v_cb = checkerboard(n)

    sols = {mth: run(mth, u0, r, tol, num_steps) for mth in METHODS}
    ref = [semidiscrete_solution(u0, alpha, m * dt) for m in range(num_steps + 1)]

    # ── 표: 이론 증폭인자 vs 측정 (체커보드 모드 계수의 스텝 간 비율) ──
    z = -r * eigenvalues(n).max()
    g_be = 1 / (1 - z)
    g_cn = (1 + z / 2) / (1 - z / 2)
    s_ran = (1 / (1 - z / 2)) ** 2                # BE(Δt/2) 두 번

    coef = {mth: [mode_coefficient(s, v_cb) for s in sols[mth]] for mth in METHODS}
    lines = [f"F13: IC-2, n = {n}, r = {r:g}, dt = {dt:g}, CG tol = {tol:g}",
             f"z = -r*lambda_max = {z:.3f}  (≈ -8r = {-8 * r:g})",
             f"theory: g_BE = {g_be:.5f},  g_CN = {g_cn:.5f},  Rannacher start-up (BE(dt/2) twice) = {s_ran:.3e}",
             "",
             f"checkerboard-mode coefficient c_m  (c_0 = {coef['BE'][0]:.3e})",
             "  step " + "".join(f"{mth:>16s}" for mth in METHODS)]
    for m in range(num_steps + 1):
        lines.append(f"  {m:4d} " + "".join(f"{coef[mth][m]:16.3e}" for mth in METHODS))
    lines.append(f"  measured ratio c_m / c_(m-1) for m = 2..{num_steps} (theory BE {g_be:.4f}, CN {g_cn:.4f}):")
    for mth in METHODS:
        c = coef[mth]
        lines.append(f"    {mth:13s} " + ", ".join(f"{c[m] / c[m - 1]:.4f}" for m in range(2, num_steps + 1)))
    lines.append(f"    CN+Rannacher first step: c_1 / c_0 = "
                 f"{coef['CN+Rannacher'][1] / coef['CN+Rannacher'][0]:.3e} (theory {s_ran:.3e})")
    lines.append("")
    lines.append("max-norm distance from the semi-discrete exact solution, and min/max of U (exact: 0 <= u <= 1)")
    lines.append("  method          step   max|U - U_semi|     min U       max U")
    for mth in METHODS:
        for m in save_steps:
            u = sols[mth][m]
            lines.append(f"  {mth:13s}  {m:4d}   {np.max(np.abs(u - ref[m])):.3e}     "
                         f"{u.min():+.3e}  {u.max():.4f}")
    save_text("f13_rough_data", "\n".join(lines))

    # ── 그림 1: 단면 u(x, 1/2, t) ───────────────────────────────
    colors = {1: "tab:blue", 2: "tab:orange", 5: "tab:green"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, mth in zip(axes, METHODS):
        ax.plot(x, u0[mid, :], color="gray", lw=1, ls=":", label="t = 0 (IC-2)")
        for m in save_steps:
            ax.plot(x, sols[mth][m][mid, :], "-", ms=2.5, lw=1.2, color=colors.get(m),
                    label=f"t = {m}Δt = {m * dt:.5f}")
            ax.plot(x, ref[m][mid, :], "--", lw=0.9, color="k", alpha=0.6,
                    label="semi-discrete exact" if m == save_steps[0] else None)
        ax.set_title(TITLES[mth])
        ax.set_xlabel("x")
    axes[0].set_ylabel("u(x, 1/2, t) (dimensionless)")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"F13: IC-2, n = {n}, r = {r:g} (Δt = {dt:g}), cross-section y = 1/2")
    fig.tight_layout()
    save_figure(fig, "f13_cross_section")

    # ── 그림 2: 같은 색 범위의 2D 스냅숏 ────────────────────────
    vmin = min(sols[mth][m].min() for mth in METHODS for m in save_steps)
    vmax = max(sols[mth][m].max() for mth in METHODS for m in save_steps)
    fig, axes = plt.subplots(len(METHODS), len(save_steps), figsize=(10, 9.5), constrained_layout=True)
    for i, mth in enumerate(METHODS):
        for j, m in enumerate(save_steps):
            ax = axes[i, j]
            mesh = ax.pcolormesh(x, x, sols[mth][m], shading="nearest", cmap="viridis", vmin=vmin, vmax=vmax)
            ax.set_aspect("equal")
            ax.set_title(f"{TITLES[mth]}, t = {m}Δt", fontsize=9)
            ax.set_xlabel("x", fontsize=8)
            ax.set_ylabel("y", fontsize=8)
    fig.colorbar(mesh, ax=axes, shrink=0.6, label="u (dimensionless)")
    save_figure(fig, "f13_snapshots")


if __name__ == "__main__":
    main()
