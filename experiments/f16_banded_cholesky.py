"""F16 (챌린지) Factorise once: banded Cholesky of I + rA, 분해는 run 한 번, 매 스텝 재사용.

(1) 검증: n = 10 에서 블록으로 모은 L 이 밴드폭 n−1 안에만 값이 있고 L Lᵀ = M 인지,
    풀이를 numpy.linalg.solve (참조용, n ≤ 20) 와 비교.
(2) CG 버전과 교차검증: 차이가 CG 허용오차 수준인지.
(3) work–precision (F12 그림 + Cholesky 곡선): IC-1, T = 0.1, PDE 정확해 대비, 3회 중앙값.
(4) 언제 분해가 손해인가: 분해 시간 O(n⁴), 한 스텝 풀이 O(n³) 와 CG 한 스텝 시간을 n 별로 재고,
    T = 0.1 까지의 총 시간을 BE 규칙(Δt = h², 스텝 수 0.1n²)과 CN 규칙(Δt = 0.1h, 스텝 수 n)으로 비교.
    CG는 IC-1에서 1~2회로 끝나서(고유벡터) 비현실적으로 싸므로, CG 한 스텝 비용은 IC-2로 잰다.
"""
import time

import numpy as np
import matplotlib.pyplot as plt

from heat.problem import ic1, ic2
from heat.stencil import apply_B
from heat.run import run_and_measure, run_implicit, METHODS
from heat.steppers import be_step, cn_step
from heat.cholesky import band_cholesky, band_solve, run_cholesky
from experiments.output import save_figure, save_text, save_csv


def chol_be(n, dt, T, alpha):
    return run_cholesky("BE", ic1(n), alpha, dt, T)


def chol_cn(n, dt, T, alpha):
    return run_cholesky("CN", ic1(n), alpha, dt, T)


def median_time(fn, repeats=3):
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main(alpha=1.0, T=0.1, tol=1e-10, repeats=3, n_list=(10, 20, 40, 80, 160), C_BE=1.0, C_CN=0.1,
         target=1e-4, cost_n=(20, 40, 80, 160)):
    lines = ["F16: banded Cholesky of I + sA (bandwidth n-1), computed block by block, factorised once per run", ""]

    # ── (1) 검증 ───────────────────────────────────────────────
    n, s = 10, 0.7
    m, N = n - 1, (n - 1) ** 2
    M = np.zeros((N, N))
    for p in range(N):
        e = np.zeros((n + 1, n + 1))
        e[1 + p // m, 1 + p % m] = 1.0
        M[:, p] = apply_B(e, s)[1:-1, 1:-1].ravel()
    Linv, Ldiag = band_cholesky(n, s, keep_L=True)
    L = np.zeros((N, N))
    for j in range(m):
        L[j * m:(j + 1) * m, j * m:(j + 1) * m] = Ldiag[j]
        if j < m - 1:
            L[(j + 1) * m:(j + 2) * m, j * m:(j + 1) * m] = -s * Linv[j].T
    outside = max(abs(L[p, q]) for p in range(N) for q in range(N) if q < p - m or q > p)
    b = np.random.default_rng(0).random((n + 1, n + 1))
    b[[0, -1], :] = 0.0
    b[:, [0, -1]] = 0.0
    x = band_solve(Linv, s, b)
    x_ref = np.linalg.solve(M, b[1:-1, 1:-1].ravel())          # 참조용 (reference), n ≤ 20
    lines += [f"(1) n = {n}, s = {s}: max|L Lᵀ - M| = {np.max(np.abs(L @ L.T - M)):.1e}, "
              f"largest entry outside the band = {outside:.1e}",
              f"    solve: residual max|Mx - b| = {np.max(np.abs(apply_B(x, s) - b)):.1e}, "
              f"difference from numpy.linalg.solve (reference) = {np.max(np.abs(x[1:-1, 1:-1].ravel() - x_ref)):.1e}"]

    # ── (2) CG와 교차검증 ───────────────────────────────────────
    n, dt = 40, 1 / 40**2
    d_be = np.max(np.abs(run_cholesky("BE", ic2(n), alpha, dt, 50 * dt)
                         - run_implicit("BE", ic2(n), alpha, dt, 50 * dt, tol)[0]))
    d_cn = np.max(np.abs(run_cholesky("CN", ic1(n), alpha, C_CN / n, T)
                         - run_implicit("CN", ic1(n), alpha, C_CN / n, T, tol)[0]))
    lines += [f"(2) Cholesky vs CG (tol {tol:g}), n = 40: BE on IC-2, r = 1, 50 steps: {d_be:.1e};  "
              f"CN on IC-1, dt = 0.1h, T = 0.1: {d_cn:.1e}  (CG tolerance level)"]

    # ── (3) work–precision ─────────────────────────────────────
    dt_rules = {"FTCS": lambda h: h**2 / (4 * alpha), "BE": lambda h: C_BE * h**2, "CN": lambda h: C_CN * h,
                "BE-Chol": lambda h: C_BE * h**2, "CN-Chol": lambda h: C_CN * h}
    solvers = dict(METHODS)
    solvers["BE-Chol"] = (chol_be, False)
    solvers["CN-Chol"] = (chol_cn, False)
    data, csv_rows = {}, []
    lines += ["", f"(3) work–precision, IC-1, T = {T}, error vs exact PDE solution, time = median of {repeats} runs"]
    for key, (solver, use_cg) in solvers.items():
        pts = []
        for nn in n_list:
            h = 1 / nn
            dt = dt_rules[key](h)
            kw = {"tol": tol} if use_cg else {}
            res = run_and_measure(solver, nn, dt, T, alpha, use_cg=use_cg, repeats=repeats, **kw)
            pts.append((nn, dt, res["elapsed_time"], res["error_pde"]))
            csv_rows.append((key, nn, dt, res["error_pde"], res["elapsed_time"], res["cg_iterations"]))
            lines.append(f"  {key:8s} n = {nn:4d}  dt = {dt:.3e}  err = {res['error_pde']:.3e}  "
                         f"time = {res['elapsed_time']:.4f} s  CG = {res['cg_iterations']}")
        data[key] = np.array(pts)
    save_csv("f16_work_precision", ["scheme", "n", "dt", "error_pde", "time_median_s", "cg_iterations"], csv_rows)

    # ── (4) 비용 분해와 총 시간 ──────────────────────────────────
    lines += ["", "(4) cost components (median of 3), CG per step measured on IC-2 (first 5 steps, warm start, tol 1e-10)",
              "   rule  n    s     factor (s)   chol solve/step   CG/step (IC-2)   CG it/step   steps   "
              "total chol (s)   total CG (s)   factor share   cheaper"]
    cost = {"BE": [], "CN": []}
    for rule in ("BE", "CN"):
        for nn in cost_n:
            h = 1 / nn
            dt = C_BE * h**2 if rule == "BE" else C_CN * h
            r = alpha * dt / h**2
            s = r if rule == "BE" else 0.5 * r
            steps = int(round(T / dt))
            t_f = median_time(lambda: band_cholesky(nn, s))
            Linv = band_cholesky(nn, s)
            u2 = ic2(nn)
            t_s = median_time(lambda: [band_solve(Linv, s, u2) for _ in range(5)]) / 5
            its = []

            def cg5():
                u = ic2(nn)
                for _ in range(5):
                    u, it = (be_step if rule == "BE" else cn_step)(u, r, tol)
                    its.append(it)

            t_cg = median_time(cg5) / 5
            it_mean = float(np.mean(its))
            tot_ch, tot_cg = t_f + steps * t_s, steps * t_cg
            cost[rule].append((nn, t_f, t_s, t_cg, tot_ch, tot_cg))
            lines.append(f"   {rule:3s} {nn:4d}  {s:5.2f}   {t_f:9.4f}     {t_s * 1e3:8.3f} ms       {t_cg * 1e3:8.3f} ms"
                         f"       {it_mean:6.1f}    {steps:5d}    {tot_ch:9.3f}       {tot_cg:9.3f}      "
                         f"{t_f / tot_ch:6.1%}      {'Cholesky' if tot_ch < tot_cg else 'CG'}")
    for rule in ("BE", "CN"):
        c = np.array(cost[rule])
        sf = np.polyfit(np.log(c[:, 0]), np.log(c[:, 1]), 1)[0]
        ss = np.polyfit(np.log(c[:, 0]), np.log(c[:, 2]), 1)[0]
        lines.append(f"   {rule}: fitted growth  factor ~ n^{sf:.2f} (theory 4),  chol solve/step ~ n^{ss:.2f} (theory 3)")
    lines.append("   Cholesky / CG total-time ratio (< 1 means Cholesky is cheaper), and a rough crossover by extrapolation:")
    for rule in ("BE", "CN"):
        c = np.array(cost[rule])
        ratio = c[:, 4] / c[:, 5]
        k_ch = np.log(c[-1, 4] / c[-2, 4]) / np.log(c[-1, 0] / c[-2, 0])    # 마지막 두 점의 기울기
        k_cg = np.log(c[-1, 5] / c[-2, 5]) / np.log(c[-1, 0] / c[-2, 0])
        msg = ", ".join(f"n={int(nn)}: {q:.2f}" for nn, q in zip(c[:, 0], ratio))
        if ratio[-1] < 1 and k_ch > k_cg:
            n_cross = c[-1, 0] * (1 / ratio[-1]) ** (1 / (k_ch - k_cg))
            msg += f"   → slopes {k_ch:.2f} vs {k_cg:.2f}: CG would overtake near n ≈ {n_cross:.0f} (extrapolated)"
        elif ratio[-1] >= 1:
            msg += "   → CG is already cheaper at the largest n"
        else:
            msg += "   → ratio is not growing: no crossover in sight within the measured range"
        lines.append(f"     {rule} rule: {msg}")
    lines += ["   해석:",
              "   - IC-1(그림 (a))에서는 CG가 한 스텝에 1~2회로 끝나서(초기값이 고유벡터) Cholesky가 진다. 이건 IC-1만의 특수한 상황이다.",
              "   - 일반 데이터의 CG 비용(IC-2)으로 계산하면, 분해 비중은 n이 커질수록 작아져서 분해 자체는 충분히 본전을 뽑는다.",
              "     실제로 손해가 되는 건 한 스텝 풀이(이론 O(n³))가 CG 한 스텝(O(n²) × 반복 수)보다 빠르게 커지는 쪽이다.",
              "   - BE 규칙은 r = 1 로 고정이라 CG 반복 수가 일정하다 → 교차점이 가깝다.",
              "     CN 규칙은 r = 0.1n 이라 CG 반복이 √r 로 늘어난다 → 교차점이 훨씬 멀다.",
              "   ※ 시간에는 파이썬 반복문 오버헤드가 섞여 있어서, 측정 기울기가 이론보다 작게 나올 수 있다 (작은 n에서 특히)."]
    save_text("f16_banded_cholesky", "\n".join(lines))

    # ── 그림 ─────────────────────────────────────────────────────
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
    style = {"FTCS": "s-", "BE": "o-", "CN": "^-", "BE-Chol": "o--", "CN-Chol": "^--"}
    label = {"FTCS": "FTCS, Δt = h²/4α", "BE": f"BE (CG), Δt = {C_BE:g}·h²", "CN": f"CN (CG), Δt = {C_CN:g}·h",
             "BE-Chol": f"BE (Cholesky), Δt = {C_BE:g}·h²", "CN-Chol": f"CN (Cholesky), Δt = {C_CN:g}·h"}
    for key, arr in data.items():
        a1.loglog(arr[:, 2], arr[:, 3], style[key], label=label[key], lw=2.0 if "Chol" in key else 1.3,
                  mfc="none" if "Chol" in key else None)
        for nn, _, t, e in arr:
            a1.annotate(f"{int(nn)}", (t, e), textcoords="offset points", xytext=(4, 4), fontsize=7)
    a1.axhline(target, color="gray", ls=":", lw=1, label=f"target error {target:g}")
    a1.set_xlabel(f"wall-clock time (s, median of {repeats} runs)")
    a1.set_ylabel("max-norm error vs exact PDE, T = 0.1 (dimensionless)")
    a1.set_title("(a) work–precision with Cholesky (IC-1, labels = n)")
    a1.grid(True, which="major", color="0.85", lw=0.8)
    a1.legend(fontsize=7)

    for rule, ls in (("BE", "-"), ("CN", "--")):
        c = np.array(cost[rule])
        a2.loglog(c[:, 0], c[:, 4], "o" + ls, color="tab:purple", label=f"Cholesky total, {rule} rule")
        a2.loglog(c[:, 0], c[:, 5], "s" + ls, color="tab:green", label=f"CG total (IC-2 cost), {rule} rule")
    c = np.array(cost["BE"])
    a2.loglog(c[:, 0], c[:, 1], "x:", color="k", label="factorisation only (s = 1)")
    a2.set_xticks(c[:, 0])
    a2.set_xticklabels([str(int(v)) for v in c[:, 0]])
    a2.minorticks_off()
    a2.set_xlabel("n (grid intervals per side)")
    a2.set_ylabel("time to T = 0.1 (s, from measured costs)")
    a2.set_title("(b) when does factorising once pay?")
    a2.grid(True, which="major", color="0.85", lw=0.8)
    a2.legend(fontsize=7)
    fig.suptitle("F16: factorise once — banded Cholesky vs CG", fontsize=12)
    fig.tight_layout()
    save_figure(fig, "f16_banded_cholesky")


if __name__ == "__main__":
    main()
