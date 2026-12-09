"""F11 Temporal order, cleanly.

IC-1, n = 40 고정, T = 0.1.
(a) 반이산 정확해 (4) 대비 오차: Δt = 1e-2, 5e-3, ... (FTCS는 안정 한계 안에서만) → 기울기 1, 1, 2
(b) 같은 계산을 PDE 정확해 대비로 다시 재서 공간 오차 바닥(error floor)을 보인다.
그림은 (a), (b)를 따로 저장한다: f11a_temporal_order.png, f11b_error_floor.png
"""
import numpy as np
import matplotlib.pyplot as plt

from heat.run import run_and_measure, METHODS
from experiments.output import save_figure, save_text, save_csv

NAMES = {"FTCS": "FTCS", "BE": "Backward Euler", "CN": "Crank–Nicolson"}


def main(n=40, alpha=1.0, T=0.1, tol=1e-12, num_dt=11):
    h = 1 / n
    # 1e-2, 5e-3, ..., 9.765625e-6 (11개). FTCS는 안정 한계 h²/4 = 1.5625e-4 이하인 5개만 계산된다
    dt_list = [1e-2 / 2**k for k in range(num_dt)]
    dt_ftcs_max = h**2 / (4 * alpha)                    # FTCS 안정 한계

    data, csv_rows = {}, []
    for key, (solver, use_cg) in METHODS.items():
        pts = []
        for dt in dt_list:
            if key == "FTCS" and dt > dt_ftcs_max * (1 + 1e-12):
                continue
            kwargs = {"tol": tol} if use_cg else {}
            res = run_and_measure(solver, n, dt, T, alpha, use_cg=use_cg, **kwargs)
            pts.append((dt, res["error_semi"], res["error_pde"]))
            csv_rows.append((key, dt, alpha * dt / h**2, res["error_semi"], res["error_pde"]))
        data[key] = np.array(pts)

    # 공간 오차 = |반이산 정확해 - PDE 정확해| (최대노름). PDE 대비 오차의 바닥이 여기에 생긴다.
    lam11 = 4 - 4 * np.cos(np.pi * h)
    spatial_err = abs(np.exp(-alpha * lam11 * T / h**2) - np.exp(-2 * np.pi**2 * alpha * T))

    lines = [f"F11: IC-1, n = {n}, T = {T}, CG tol = {tol:g}, max-norm errors",
             f"spatial error |semi-discrete - PDE| = {spatial_err:.3e}   (FTCS only for dt <= {dt_ftcs_max:.4e})"]
    slopes = {}
    for key, arr in data.items():
        dt, es, ep = arr[:, 0], arr[:, 1], arr[:, 2]
        slopes[key] = np.polyfit(np.log(dt), np.log(es), 1)[0]
        lines.append(f"\n{NAMES[key]}: fitted slope vs semi-discrete = {slopes[key]:.3f}")
        lines.append("        dt     r     err_semi   order   err_PDE")
        for i in range(len(dt)):
            order = f"{np.log(es[i - 1] / es[i]) / np.log(dt[i - 1] / dt[i]):6.3f}" if i > 0 else "     -"
            lines.append(f"  {dt[i]:.4e}  {alpha * dt[i] / h**2:5.2f}  {es[i]:.3e}  {order}  {ep[i]:.3e}")
    save_text("f11_temporal_order", "\n".join(lines))
    save_csv("f11_temporal_order", ["scheme", "dt", "r", "error_semi", "error_pde"], csv_rows)

    # ── 그림 ─────────────────────────────────────────────────────
    # 두 그림 모두 같은 표식을 쓴다. FTCS(파랑)는 맨 위에 그린다 (zorder):
    # FTCS와 BE의 1차 시간 오차는 크기가 같고 부호만 반대라서 (a)에서 점과 선이 겹친다.
    # BE는 큰 네모, FTCS는 그 안의 작은 동그라미로 그려 두 점이 모두 보이게 한다.
    style = {"FTCS": dict(marker="o", ms=4.5, lw=1.2, color="C0", zorder=4),
             "BE": dict(marker="s", ms=6.5, lw=1.2, color="C1", zorder=2),
             "CN": dict(marker="^", ms=6, lw=1.2, color="C2", zorder=3)}
    short = {"FTCS": "FTCS", "BE": "BE", "CN": "CN"}
    dts = np.array(dt_list)

    # (a) 반이산 정확해 대비: 기울기 1, 1, 2
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    for key in ("BE", "CN", "FTCS"):                    # 범례 순서는 아래에서 FTCS, BE, CN으로 맞춘다
        arr = data[key]
        ax.loglog(arr[:, 0], arr[:, 1], "-", label=f"{short[key]} (slope {slopes[key]:.2f})", **style[key])
    ax.loglog(dts, 0.5 * data["BE"][0, 1] * dts / dts[0], "k--", lw=1, zorder=1, label="slope 1")
    ax.loglog(dts, 0.5 * data["CN"][0, 1] * (dts / dts[0]) ** 2, "k:", lw=1, zorder=1, label="slope 2")
    handles, labels = ax.get_legend_handles_labels()
    order = [2, 0, 1, 3, 4]                            # FTCS, BE, CN, slope 1, slope 2
    ax.legend([handles[k] for k in order], [labels[k] for k in order], fontsize=8, loc="lower right")
    ax.set_title(f"F11(a): temporal order vs semi-discrete exact solution, n = {n}")
    ax.set_xlabel("time step Δt")
    ax.set_ylabel("max norm error vs semi-discrete exact solution")
    fig.tight_layout()
    save_figure(fig, "f11a_temporal_order")

    # (b) PDE 정확해 대비: Δt를 줄여도 공간 오차 바닥 아래로는 내려가지 않는다
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    for key in ("BE", "CN", "FTCS"):
        arr = data[key]
        ax.loglog(arr[:, 0], arr[:, 2], "-", label=short[key], **style[key])
    ax.axhline(spatial_err, color="gray", ls="--", lw=1.2, zorder=1,
               label=f"spatial error floor {spatial_err:.2e}")
    handles, labels = ax.get_legend_handles_labels()
    order = [2, 0, 1, 3]                               # FTCS, BE, CN, spatial error floor
    ax.legend([handles[k] for k in order], [labels[k] for k in order], fontsize=8, loc="upper left")
    ax.set_title(f"F11(b): error floor at the spatial error, n = {n}")
    ax.set_xlabel("time step Δt")
    ax.set_ylabel("max norm error vs exact PDE solution")
    fig.tight_layout()
    save_figure(fig, "f11b_error_floor")


if __name__ == "__main__":
    main()
