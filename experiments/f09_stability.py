"""F9 Breaking the stability limit.

n = 40, IC-2, FTCS, r ∈ {0.20, 0.25, 0.26, 0.30}, T = 0.05.
max|U^m| 를 t에 대해 semilog 로 그리고, r = 0.26 의 마지막 해(체커보드)를 보인다.
식 (8)로 어떤 고유벡터가 얼마의 속도로 커지는지, 왜 처음엔 안 보이는지 확인한다.

r을 정확히 지키면 T/Δt 가 정수가 아닐 수 있다 (r = 0.26 → 307.7 스텝).
그래서 r은 그대로 두고 t_m <= T 인 마지막 스텝까지 계산한다 (마지막 시각을 표에 적음).
"""
import numpy as np
import matplotlib.pyplot as plt

from heat.problem import grid, ic2, checkerboard, mode_coefficient
from heat.steppers import ftcs_step
from experiments.output import save_figure, save_text, save_csv


def main(n=40, alpha=1.0, T=0.05, r_list=(0.20, 0.25, 0.26, 0.30)):
    h = 1 / n
    lam_max = 4 + 4 * np.cos(np.pi * h)            # 체커보드 모드 v_{n-1,n-1}의 고유값
    v_cb = checkerboard(n)
    c0 = mode_coefficient(ic2(n), v_cb)             # IC-2 안의 체커보드 모드 계수

    history, final, rows = {}, {}, []
    for r in r_list:
        dt = r * h**2 / alpha
        num_steps = int(np.floor(T / dt + 1e-9))
        u = ic2(n)
        t_list, max_list, cb_list = [0.0], [np.max(np.abs(u))], [c0]
        for m in range(1, num_steps + 1):
            u = ftcs_step(u, r)
            t_list.append(m * dt)
            max_list.append(np.max(np.abs(u)))
            cb_list.append(mode_coefficient(u, v_cb))
        cb = np.array(cb_list)
        history[r] = (np.array(t_list), np.array(max_list), cb)
        final[r] = u

        g_theory = 1 - r * lam_max                              # 식 (8), 체커보드 모드
        # 체커보드 계수의 한 스텝 배율: 처음 20스텝의 기하평균
        # (마지막 스텝끼리 나누면 모드가 반올림 수준까지 줄어든 경우 잡음만 남는다)
        g_measured = np.sign(cb[1] / cb[0]) * abs(cb[20] / cb[0]) ** (1 / 20)
        # 마지막 해가 체커보드 모드와 얼마나 같은 모양인지 (1이면 완전히 같음)
        shape_match = abs(np.sum(u * v_cb)) / (np.linalg.norm(u) * np.linalg.norm(v_cb))
        rows.append((r, dt, num_steps, num_steps * dt, max_list[-1], g_theory, g_measured, shape_match))

    # ── 표 ─────────────────────────────────────────────────────
    lines = [f"F9: FTCS, IC-2, n = {n}, T = {T}  (lambda_max = {lam_max:.5f}, "
             f"exact limit r <= {2 / lam_max:.5f})",
             f"checkerboard coefficient in IC-2: c0 = {c0:.3e}",
             "     r        dt   steps   t_end    max|U|_end   g_theory(cb)  g_measured(cb)  shape_match"]
    for r, dt, N, t_end, mx, gt, gm, sm in rows:
        lines.append(f"  {r:.2f}  {dt:.3e}  {N:5d}  {t_end:.5f}  {mx:11.3e}  {gt:12.5f}  {gm:14.5f}  {sm:11.4f}")
    lines.append("")
    lines.append("when does the checkerboard become visible?  (|c_m| * max|v| > 0.5 * max|U^m|)")
    for r in r_list:
        t, mx, cb = history[r]
        visible = np.nonzero(np.abs(cb) * np.max(np.abs(v_cb)) > 0.5 * mx)[0]
        if len(visible) and r > 2 / lam_max:
            lines.append(f"  r = {r:.2f}: step {visible[0]}, t = {t[visible[0]]:.4f}, "
                         f"|c| grew from {abs(cb[0]):.1e} to {abs(cb[visible[0]]):.1e}")
        else:
            lines.append(f"  r = {r:.2f}: never (|g| <= 1, the mode decays)")
    save_text("f09_stability", "\n".join(lines))
    save_csv("f09_stability",
             ["r", "dt", "steps", "t_end", "max_abs_U_end", "g_theory", "g_measured", "shape_match"], rows)

    # ── 그림 1: max|U^m| vs t (semilog) ────────────────────────
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for r in r_list:
        t, mx, _ = history[r]
        # r = 0.20 과 0.25 는 max|U| 가 거의 같아서 겹친다 → 0.20 을 맨 위에 굵은 점선으로 그림
        style = dict(ls="--", lw=2.2, zorder=3) if r == min(r_list) else dict(ls="-", lw=1.5)
        line, = ax.semilogy(t, mx, label=f"r = {r:.2f}", **style)
        if r > 2 / lam_max:
            # 식 (8)의 예측: 체커보드 성분 크기 = |c0| * |g|^m * max|v|
            g = abs(1 - r * lam_max)
            dt = r * h**2 / alpha
            ax.semilogy(t, abs(c0) * g ** (t / dt) * np.max(np.abs(v_cb)), ":",
                        color=line.get_color(), lw=1.2, label=f"prediction $|c_0||g|^m$, r = {r:.2f}")
    ax.set_xlabel("time t (dimensionless)")
    ax.set_ylabel(r"$\max_{ij} |U^m_{ij}|$ (dimensionless)")
    ax.set_title(f"FTCS on IC-2, n = {n}: breaking the limit r ≤ 1/4")
    ax.legend()
    fig.tight_layout()
    save_figure(fig, "f09_max_semilog")

    # ── 그림 2: r = 0.26 마지막 해 (체커보드) + 단면 ───────────
    r = 0.26
    u = final[r]
    t_end = history[r][0][-1]
    x = grid(n)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    vmax = np.max(np.abs(u))
    mesh = ax1.pcolormesh(x, x, u, shading="nearest", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax1.set(xlabel="x", ylabel="y", title=f"FTCS, r = {r}, t = {t_end:.4f}")
    ax1.set_aspect("equal")
    fig.colorbar(mesh, ax=ax1, label="u (dimensionless)")
    ax2.plot(x, u[n // 2, :], "o-", ms=3)
    ax2.set(xlabel="x", ylabel="u(x, 1/2, t) (dimensionless)", title="cross-section y = 1/2")
    save_figure(fig, "f09_checkerboard_r026")


if __name__ == "__main__":
    main()
