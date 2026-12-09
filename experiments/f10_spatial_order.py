"""F10 Spatial order.

IC-1, Crank–Nicolson with Δt = h (시간 오차도 O(h^2)), n = 10, 20, 40, 80, 160.
T = 0.1 에서 PDE 정확해 대비 최대노름 오차(합산 오차 = 공간 + 시간)를 log–log 로 그린다 → 기울기 2.
Δt = h 이면 CN의 시간 오차가 공간 오차보다 훨씬 커서 (n = 40에서 약 39배), 합산 오차의 기울기는
대부분 시간 오차의 기울기다. 그래서 순수 공간 오차 |반이산 정확해 - PDE 정확해| (시간 오차 0)도 같이 그린다.
가장 거친 격자 n = 10은 점근 영역 밖이라 기울기 적합에서 빼고, 그림에서는 속이 빈 표식으로 표시한다.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from heat.problem import exact_pde, exact_semidiscrete
from heat.run import run_and_measure, crank_nicolson
from experiments.output import save_figure, save_text, save_csv


def main(alpha=1.0, T=0.1, tol=1e-10, n_list=(10, 20, 40, 80, 160)):
    rows = []
    for n in n_list:
        h = 1 / n
        dt = h                                   # Δt = h  → T/Δt = 0.1 n 스텝
        res = run_and_measure(crank_nicolson, n, dt, T, alpha, use_cg=True, tol=tol)
        # 순수 공간 오차: 반이산 정확해(시간 오차 0)와 PDE 정확해의 차이
        spatial = float(np.max(np.abs(exact_semidiscrete(n, alpha, T) - exact_pde(n, alpha, T))))
        rows.append((n, h, dt, alpha * dt / h**2, res["error_pde"], res["error_semi"], res["cg_iterations"], spatial))

    h_arr = np.array([row[1] for row in rows])
    err = np.array([row[4] for row in rows])
    sp = np.array([row[7] for row in rows])
    local_order = np.log(err[:-1] / err[1:]) / np.log(h_arr[:-1] / h_arr[1:])
    local_order_sp = np.log(sp[:-1] / sp[1:]) / np.log(h_arr[:-1] / h_arr[1:])
    # 가장 거친 격자(n = 10)는 점근 영역 밖이라 두 적합 모두에서 제외
    slope_fit = np.polyfit(np.log(h_arr[1:]), np.log(err[1:]), 1)[0]
    slope_sp = np.polyfit(np.log(h_arr[1:]), np.log(sp[1:]), 1)[0]

    lines = [f"F10: CN, IC-1, dt = h, T = {T}, tol = {tol:g}  (max-norm errors)",
             "  err_PDE     = |CN - exact PDE|            (combined: space + time)",
             "  err_semi    = |CN - semi-discrete exact|  (time part only)",
             "  err_spatial = |semi-discrete exact - exact PDE|  (space part only, no time stepping)",
             "     n        h       dt        r    err_PDE    order   err_semi    err_spatial  order   CG_iters"]
    for i, (n, h, dt, r, ep, es, it, spi) in enumerate(rows):
        order = f"{local_order[i - 1]:6.3f}" if i > 0 else "     -"
        order_sp = f"{local_order_sp[i - 1]:6.3f}" if i > 0 else "     -"
        lines.append(f"  {n:4d}  {h:.5f}  {dt:.5f}  {r:6.1f}  {ep:.3e}  {order}   {es:.3e}   {spi:.3e}  {order_sp}   {it:5d}")
    lines.append(f"least-squares slope (n = {n_list[1]}..{n_list[-1]}): combined {slope_fit:.3f}, spatial only {slope_sp:.3f}   (theory: 2)")
    i40 = list(n_list).index(40) if 40 in n_list else 2
    lines.append(f"n = {n_list[i40]}: combined / spatial = {err[i40]:.3e} / {sp[i40]:.3e} = {err[i40] / sp[i40]:.1f}"
                 f"  → with dt = h the combined error is mostly CN time error")
    save_text("f10_spatial_order", "\n".join(lines))
    save_csv("f10_spatial_order", ["n", "h", "dt", "r", "error_pde", "error_semi", "cg_iterations", "error_spatial"], rows)

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    # 선은 모든 점을 잇고, 표식은 적합에 쓴 점(n >= 20)은 채우고 n = 10은 속을 비운다
    c_all, c_sp = "C0", "C1"
    ax.loglog(h_arr, err, "-", color=c_all, zorder=3)
    ax.loglog(h_arr[1:], err[1:], "o", color=c_all, zorder=4)
    ax.loglog(h_arr[:1], err[:1], "o", mfc="none", mew=1.5, color=c_all, zorder=4)
    ax.loglog(h_arr, sp, "-", color=c_sp, zorder=3)
    ax.loglog(h_arr[1:], sp[1:], "s", color=c_sp, zorder=4)
    ax.loglog(h_arr[:1], sp[:1], "s", mfc="none", mew=1.5, color=c_sp, zorder=4)
    ax.loglog(h_arr, err[2] * (h_arr / h_arr[2]) ** 2, "k--", lw=1, zorder=2)
    for k, (hh, ee, n) in enumerate(zip(h_arr, err, n_list)):
        if k == 0:     # 가장 오른쪽 점은 이름을 왼쪽에 둔다 (그림 테두리에 잘리지 않게)
            ax.annotate(f"n={n}", (hh, ee), textcoords="offset points", xytext=(-8, 0), ha="right", va="center", fontsize=8)
        else:
            ax.annotate(f"n={n}", (hh, ee), textcoords="offset points", xytext=(5, -10), fontsize=8)
    handles = [
        Line2D([], [], color=c_all, marker="o", label=f"CN, Δt = h: combined error vs exact PDE (order {slope_fit:.2f})"),
        Line2D([], [], color=c_sp, marker="s", label=f"spatial error only, |semi-discrete − PDE| (order {slope_sp:.2f})"),
        Line2D([], [], color="k", ls="--", lw=1, label="slope 2 reference"),
        Line2D([], [], color="gray", marker="o", mfc="none", mew=1.5, ls="none", label="hollow: n = 10, not used in the fit"),
    ]
    ax.legend(handles=handles, fontsize=8, loc="lower right")
    ax.set_xlabel("grid spacing h (dimensionless)")
    ax.set_ylabel("max-norm error at T = 0.1 (dimensionless)")
    ax.set_title(f"F10: error vs h, CN with Δt = h\ncombined order {slope_fit:.2f}, spatial only {slope_sp:.2f}")
    fig.tight_layout()
    save_figure(fig, "f10_spatial_order")


if __name__ == "__main__":
    main()
