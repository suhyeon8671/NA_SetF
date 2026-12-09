"""F14 The iterative solver inside (backward Euler, n = 80).

(a) 한 스텝당 CG 반복 수 vs r  (큰 r 에서 √r 처럼 늘어나는지). 처음 5스텝 평균과 T = 0.1 까지 전체 평균을 함께 잰다.
(a-2) warm start 가 왜 더 많이 반복하는지: 앞 스텝을 정확히(직접 풀이) 푼 해에서 시작할 때와
      CG로 이어 푼 해에서 시작할 때를 비교한다. 앞 스텝의 CG 오차가 warm start 잔차 −rAUᵐ 에서 rλ배로 커진다.
(b) CG tol (1e-4, 1e-6, 1e-8, 1e-10)이 최종 오차에 주는 영향 → 더 줄여도 나아지지 않는 tol 찾기

IC-1은 A의 고유벡터라서 CG가 한 스텝에 1~2회로 끝난다. 그래서 반복 수는 모든 주파수가 섞인 IC-2로 재고,
tol 효과는 IC-1(F7 harness)과 IC-2 둘 다 잰다. IC-2의 기준해는 사인 모드 전개로 계산한
(i) 반이산 정확해, (ii) 선형시스템을 정확히 푼 BE 해 (reference).
"""
import numpy as np
import matplotlib.pyplot as plt

from heat.problem import ic2, semidiscrete_solution, be_exact_solution
from heat.steppers import be_step
from heat.run import run_implicit, run_and_measure, backward_euler
from heat.cholesky import band_cholesky, band_solve
from experiments.output import save_figure, save_text, save_csv


def main(n=80, alpha=1.0, T=0.1, r_list=(0.25, 0.5, 1, 2, 5, 10, 20, 50, 100), tol_a=1e-8, steps_a=5,
         tol_list=(1e-4, 1e-6, 1e-8, 1e-10), dt_list=(1e-2, 1e-3, 1e-4)):
    h = 1 / n
    lam_min, lam_max = 4 - 4 * np.cos(np.pi * h), 4 + 4 * np.cos(np.pi * h)
    lines = [f"F14: backward Euler, n = {n}, max-norm errors"]

    # ── (a) CG 반복 수 vs r ─────────────────────────────────────
    rows_a = []
    for r in r_list:
        dt = r * h**2 / alpha
        steps_full = int(np.floor(T / dt + 1e-9))                # t <= T 인 마지막 스텝까지
        per = {}
        for warm in [False, True]:
            u, its = ic2(n), []
            for _ in range(steps_full):
                u, it = be_step(u, r, tol_a, warm=warm)
                its.append(it)
            per[warm] = its
        kappa = (1 + r * lam_max) / (1 + r * lam_min)          # I + rA 의 실제 조건수 (<= 1 + 8r)
        rows_a.append((r, per[False][0], np.mean(per[False][:steps_a]), np.mean(per[True][:steps_a]), np.sqrt(kappa),
                       steps_full, np.mean(per[False]), np.mean(per[True])))

    r_arr = np.array([row[0] for row in rows_a], dtype=float)
    zero_first = np.array([row[1] for row in rows_a], dtype=float)
    slope_mid = np.polyfit(np.log(r_arr[r_arr <= 10]), np.log(zero_first[r_arr <= 10]), 1)[0]
    slope_big = np.polyfit(np.log(r_arr[r_arr >= 10]), np.log(zero_first[r_arr >= 10]), 1)[0]

    lines.append(f"\n(a) CG iterations per step, IC-2, tol = {tol_a:g}: mean over the first {steps_a} steps and over all steps to t <= {T}")
    lines.append("      r   zero start (step 1)   zero (first 5)   warm (first 5)   sqrt(kappa(I+rA))   steps   zero (all)   warm (all)")
    for r, z1, zm, wm, sk, ns, za, wa in rows_a:
        lines.append(f"  {r:6.2f}   {z1:18d}   {zm:14.1f}   {wm:14.1f}   {sk:16.2f}   {ns:6d}   {za:10.2f}   {wa:10.2f}")
    lines.append(f"  fitted slope of log(iterations) vs log(r), zero start, step 1: "
                 f"{slope_mid:.3f} for r <= 10, {slope_big:.3f} for r >= 10   (sqrt(r) growth → 0.5)")
    lines.append("  r = 10, zero start, step 1, IC-2: iterations for different tol and n")
    for nn in [40, 80]:
        counts = [f"tol {tt:.0e}: {be_step(ic2(nn), 10.0, tt, warm=False)[1]}" for tt in [1e-4, 1e-6, 1e-8]]
        lines.append(f"    n = {nn}: " + ", ".join(counts))
    save_csv("f14_cg_iterations", ["r", "zero_start_step1", "zero_start_mean", "warm_start_mean", "sqrt_kappa",
                                   "steps_full", "zero_start_mean_all", "warm_start_mean_all"], rows_a)

    # ── (a-2) warm start 진단: 앞 스텝 해가 정확할 때 vs CG로 이어 풀었을 때 ─────────
    r_d, steps_d, show = 10.0, int(round(T / (10.0 * h**2 / alpha))), (1, 5, 10, 20, 40)
    Linv = band_cholesky(n, r_d)
    exact = [ic2(n)]
    for _ in range(steps_d):
        exact.append(band_solve(Linv, r_d, exact[-1]))           # 직접 풀이로 구한 BE 해 (비교 기준)
    lines.append(f"\n(a-2) why warm start needs more iterations, r = {r_d:g}, tol = {tol_a:g}: iterations at step m")
    lines.append("      m   zero start from exact U^m   warm start from exact U^m   warm start along the CG run")
    u_cg = ic2(n)
    for m in range(1, max(show) + 1):
        u_next, it_cg = be_step(u_cg, r_d, tol_a, warm=True)
        if m in show:
            iz = be_step(exact[m - 1], r_d, tol_a, warm=False)[1]
            iw = be_step(exact[m - 1], r_d, tol_a, warm=True)[1]
            lines.append(f"  {m:5d}   {iz:25d}   {iw:25d}   {it_cg:27d}")
        u_cg = u_next
    lines.append("  → 앞 스텝을 정확히 풀면 warm start와 zero start가 비슷하다. CG로 이어 풀 때만 warm start가 늘어난다:")
    lines.append("    앞 스텝의 CG 오차(고주파 쪽)가 warm start 잔차 b − B·Uᵐ = −rA·Uᵐ 에서 rλ배(최대 8r)로 커져 다시 풀어야 한다.")

    # ── (b-1) IC-1: F7 harness로 tol 효과 ─────────────────────────
    rows_b1 = []
    lines.append("\n(b-1) IC-1 via harness (exact solutions in closed form)")
    lines.append("       dt      r      tol     err_semi      err_PDE   CG total")
    for dt in dt_list:
        for tol in tol_list:
            res = run_and_measure(backward_euler, n, dt, T, alpha, use_cg=True, tol=tol)
            rows_b1.append((dt, alpha * dt / h**2, tol, res["error_semi"], res["error_pde"], res["cg_iterations"]))
            lines.append(f"  {dt:.0e}  {alpha * dt / h**2:5.2f}  {tol:.0e}   {res['error_semi']:.4e}   "
                         f"{res['error_pde']:.4e}   {res['cg_iterations']:7d}")

    # ── (b-2) IC-2: tol 효과 ──────────────────────────────────────
    u0 = ic2(n)
    ref_semi = semidiscrete_solution(u0, alpha, T)
    rows_b = []
    for dt in dt_list:
        r = alpha * dt / h**2
        ref_be = be_exact_solution(u0, r, int(round(T / dt)))
        for tol in tol_list:
            u, iters = run_implicit("BE", u0, alpha, dt, T, tol)
            rows_b.append((dt, r, tol, np.max(np.abs(u - ref_semi)), np.max(np.abs(u - ref_be)), iters))
    lines.append("\n(b-2) IC-2: error vs semi-discrete exact (time + solver error) and vs exact-solve BE (solver only)")
    lines.append("       dt      r      tol   err_vs_semi   err_vs_exactBE   CG total")
    for dt, r, tol, es, eb, it in rows_b:
        lines.append(f"  {dt:.0e}  {r:5.2f}  {tol:.0e}   {es:.4e}     {eb:.3e}     {it:7d}")
    save_csv("f14_tolerance",
             ["data", "dt", "r", "tol", "error_vs_semidiscrete", "error_vs_PDE_or_exactBE", "cg_total"],
             [("IC-1", *row) for row in rows_b1] + [("IC-2", *row) for row in rows_b])

    lines.append("\ntolerance below which nothing improves (largest tol whose error vs semi-discrete exact")
    lines.append("is within 1% of the tol = 1e-10 error; the remaining error is the time-stepping error):")
    for label, rows in [("IC-1", rows_b1), ("IC-2", rows_b)]:
        for dt in dt_list:
            sub = [row for row in rows if row[0] == dt]
            best = sub[-1][3]
            enough = max(row[2] for row in sub if abs(row[3] - best) <= 0.01 * best)
            lines.append(f"  {label}, dt = {dt:.0e} (r = {alpha * dt / h**2:5.2f}): tol = {enough:.0e} is enough, "
                         f"remaining error {best:.3e}")
    save_text("f14_cg_study", "\n".join(lines))

    # ── 그림 ──────────────────────────────────────────────────────
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.6))
    ax1.loglog(r_arr, zero_first, "o-", label="zero start, step 1")
    ax1.loglog(r_arr, [row[2] for row in rows_a], "s--", label=f"zero start, mean of {steps_a} steps")
    ax1.loglog(r_arr, [row[3] for row in rows_a], "^-", label=f"warm start, mean of {steps_a} steps")
    i1 = int(np.argmin(np.abs(r_arr - 1)))                 # r = 1 에 맞춘 √r 기준선
    ax1.loglog(r_arr, 0.8 * zero_first[i1] * np.sqrt(r_arr / r_arr[i1]), "k:", lw=1,
               label=r"$\propto\sqrt{r}$ (reference)")
    ax1.set_xlabel("r = αΔt/h² (dimensionless)")
    ax1.set_ylabel("CG iterations per step")
    ax1.set_title(f"(a) BE, n = {n}, IC-2, tol = {tol_a:g}")
    ax1.legend(fontsize=8)

    for dt in dt_list:
        sub = np.array([row for row in rows_b1 if row[0] == dt])
        ax2.loglog(sub[:, 2], sub[:, 3], "o-", label=f"Δt = {dt:.0e} (r = {alpha * dt / h**2:.2f})")
    ax2.set_ylabel("max-norm error vs semi-discrete exact (dimensionless)")
    ax2.set_title(f"(b) BE, n = {n}, IC-1: effect of tol")
    ax2.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 0.92))   # 두 선 사이 빈 곳

    for dt in dt_list:
        sub = np.array([row for row in rows_b if row[0] == dt])
        line, = ax3.loglog(sub[:, 2], sub[:, 3], "o-", label=f"Δt = {dt:.0e}: vs semi-discrete exact")
        ax3.loglog(sub[:, 2], sub[:, 4], "x--", color=line.get_color(), lw=1, label=f"Δt = {dt:.0e}: solver error only")
    ax3.set_ylabel("max-norm error at T = 0.1 (dimensionless)")
    ax3.set_title(f"(c) BE, n = {n}, IC-2: effect of tol")
    ax3.legend(fontsize=7)
    for ax in (ax2, ax3):
        ax.invert_xaxis()
        ax.set_xlabel("CG tolerance tol (relative residual)")
    fig.tight_layout()
    save_figure(fig, "f14_cg_study")


if __name__ == "__main__":
    main()
