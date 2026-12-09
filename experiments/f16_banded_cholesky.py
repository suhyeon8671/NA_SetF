"""F16 (챌린지) Factorise once: banded Cholesky of I + rA, 분해는 run 한 번, 매 스텝 재사용.

(1) 검증: n = 10 에서 블록으로 모은 L 이 밴드폭 n−1 안에만 값이 있고 L Lᵀ = M 인지,
    풀이를 numpy.linalg.solve (참조용, n ≤ 20) 와 비교.
(2) CG 버전과 교차검증: 차이가 CG 허용오차 수준인지.
(3) work–precision (F12 그림 + Cholesky 곡선): IC-1, T = 0.1, PDE 정확해 대비, 3회 중앙값.
(4) 일반 데이터에서 어느 쪽이 싼가: IC-2로 T = 0.1 까지 끝까지 돌린 총 시간을 BE 규칙(Δt = h²)과
    CN 규칙(Δt = 0.1h)으로 비교한다 (추정이 아니라 실측, 3회 중앙값과 최소–최대).
    CG는 IC-1에서 1~2회로 끝나서(고유벡터) 비현실적으로 싸므로 IC-2로 잰다. 처음 몇 스텝으로 전체를 추정하면
    안 된다: warm start CG의 반복 수는 해가 매끄러워지면서 크게 줄어서 (BE, n = 160: 첫 5스텝 약 29회 → 전체 평균 약 5회)
    CG 비용을 2~6배 크게 잡는다. Cholesky의 일(분해 1회 + 스텝마다 대입)은 데이터와 무관해서 (3)의 같은 n, Δt 실행 시간을 쓴다.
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
    data, csv_rows, chol_times = {}, [], {}
    lines += ["", f"(3) work–precision, IC-1, T = {T}, error vs exact PDE solution, time = median of {repeats} runs (min–max)"]
    for key, (solver, use_cg) in solvers.items():
        pts = []
        for nn in n_list:
            h = 1 / nn
            dt = dt_rules[key](h)
            kw = {"tol": tol} if use_cg else {}
            res = run_and_measure(solver, nn, dt, T, alpha, use_cg=use_cg, repeats=repeats, **kw)
            t_min, t_max = min(res["times"]), max(res["times"])
            pts.append((nn, dt, res["elapsed_time"], res["error_pde"]))
            csv_rows.append((key, nn, dt, res["error_pde"], res["elapsed_time"], res["cg_iterations"], t_min, t_max))
            if key in ("BE-Chol", "CN-Chol"):
                chol_times[(key[:2], nn)] = (res["elapsed_time"], t_min, t_max)
            lines.append(f"  {key:8s} n = {nn:4d}  dt = {dt:.3e}  err = {res['error_pde']:.3e}  "
                         f"time = {res['elapsed_time']:.4f} s ({t_min:.4f}–{t_max:.4f})  CG = {res['cg_iterations']}")
        data[key] = np.array(pts)
    save_csv("f16_work_precision", ["scheme", "n", "dt", "error_pde", "time_median_s", "cg_iterations",
                                    "time_min_s", "time_max_s"], csv_rows)

    # ── (4) 일반 데이터(IC-2)에서 T = 0.1 까지 끝까지 돌린 총 시간 ─────────────
    lines += ["", f"(4) full runs to T = {T} on IC-2 (rough data), total time = median of {repeats} runs (min–max)",
              "    Cholesky: factorise once + one solve per step; its work does not depend on the data, so the",
              "    IC-1 runs of (3) with the same n and dt are used. CG: warm start, tol = " + f"{tol:g}" + ", measured on IC-2.",
              "   rule  n     s    steps   factor (s)   Cholesky total (s)        CG total on IC-2 (s)      "
              "CG it/step: all  first 5   Chol/CG   cheaper"]
    cost, cost_rows = {"BE": [], "CN": []}, []
    for rule in ("BE", "CN"):
        for nn in cost_n:
            h = 1 / nn
            dt = C_BE * h**2 if rule == "BE" else C_CN * h
            r = alpha * dt / h**2
            s = r if rule == "BE" else 0.5 * r
            steps = int(round(T / dt))
            t_f = median_time(lambda: band_cholesky(nn, s), repeats)
            if (rule, nn) in chol_times:
                t_ch, ch_min, ch_max = chol_times[(rule, nn)]
            else:                                                    # (3)에 없는 n 이면 직접 잰다
                ts = []
                for _ in range(repeats):
                    t0 = time.perf_counter()
                    run_cholesky(rule, ic2(nn), alpha, dt, T)
                    ts.append(time.perf_counter() - t0)
                t_ch, ch_min, ch_max = float(np.median(ts)), min(ts), max(ts)
            ts, total_it = [], 0
            for _ in range(repeats):
                t0 = time.perf_counter()
                _, total_it = run_implicit(rule, ic2(nn), alpha, dt, T, tol)
                ts.append(time.perf_counter() - t0)
            t_cg, cg_min, cg_max = float(np.median(ts)), min(ts), max(ts)
            u, its5 = ic2(nn), []
            for _ in range(5):                                       # 예전 추정 방식과 비교용 (반복 수만)
                u, it = (be_step if rule == "BE" else cn_step)(u, r, tol)
                its5.append(it)
            it_all, it_5 = total_it / steps, float(np.mean(its5))
            cost[rule].append((nn, t_f, t_ch, t_cg, ch_min, ch_max, cg_min, cg_max))
            cost_rows.append((rule, nn, s, steps, t_f, t_ch, ch_min, ch_max, t_cg, cg_min, cg_max, it_all, it_5))
            lines.append(f"   {rule:3s} {nn:4d}  {s:5.2f}  {steps:5d}   {t_f:9.4f}   "
                         f"{t_ch:8.3f} ({ch_min:.3f}–{ch_max:.3f})   {t_cg:8.3f} ({cg_min:.3f}–{cg_max:.3f})   "
                         f"{it_all:8.1f}  {it_5:7.1f}    {t_ch / t_cg:6.2f}    {'Cholesky' if t_ch < t_cg else 'CG'}")
    save_csv("f16_full_run_cost", ["rule", "n", "s", "steps", "factor_s", "chol_total_s", "chol_min_s", "chol_max_s",
                                   "cg_total_s", "cg_min_s", "cg_max_s", "cg_it_per_step_all", "cg_it_per_step_first5"],
             cost_rows)
    for rule in ("BE", "CN"):
        c = np.array(cost[rule])
        msg = ", ".join(f"n={int(row[0])}: {row[2] / row[3]:.2f}" for row in c)
        cheaper_cg = [int(row[0]) for row in c if row[2] > row[3]]
        lines.append(f"   {rule} rule, Cholesky/CG total-time ratio (< 1: Cholesky cheaper): {msg}"
                     + (f"   → CG cheaper at n = {cheaper_cg}" if cheaper_cg else "   → Cholesky cheaper at every n"))
    lines += ["   해석:",
              "   - IC-1(그림 (a))에서는 CG가 한 스텝에 1~2회로 끝나서(초기값이 고유벡터) CG가 유리하다. IC-1만의 특수한 상황이다.",
              "   - IC-2에서도 warm start CG의 반복 수는 처음 몇 스텝에만 많고(불연속이 남아 있을 때), 해가 매끄러워지면 크게 준다.",
              "     그래서 처음 몇 스텝의 비용으로 전체를 추정하면 CG를 크게 과대평가한다 (위 표의 'all' 과 'first 5' 비교).",
              "   - 분해 한 번의 이득은 한 스텝 대입이 CG 한 스텝보다 싸야 생긴다. 대입은 O(n³)라 n이 커질수록 불리하고,",
              "     CG 반복이 많은 CN 규칙(r = 0.1n)에서 상대적으로 유리하다.",
              "   ※ 시간에는 파이썬 반복문 오버헤드가 섞여 있고 실행마다 달라진다 (괄호 안 최소–최대)."]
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
        a2.loglog(c[:, 0], c[:, 2], "o" + ls, color="tab:purple", label=f"Cholesky total, {rule} rule")
        a2.loglog(c[:, 0], c[:, 3], "s" + ls, color="tab:green", label=f"CG total on IC-2, {rule} rule")
    c = np.array(cost["BE"])
    a2.loglog(c[:, 0], c[:, 1], "x:", color="k", label="factorisation only (s = 1)")
    a2.set_xticks(c[:, 0])
    a2.set_xticklabels([str(int(v)) for v in c[:, 0]])
    a2.minorticks_off()
    a2.set_xlabel("n (grid intervals per side)")
    a2.set_ylabel(f"time to T = 0.1 (s, measured, median of {repeats})")
    a2.set_title("(b) full run on IC-2: Cholesky vs CG")
    a2.grid(True, which="major", color="0.85", lw=0.8)
    a2.legend(fontsize=7)
    fig.suptitle("F16: factorise once — banded Cholesky vs CG", fontsize=12)
    fig.tight_layout()
    save_figure(fig, "f16_banded_cholesky")


if __name__ == "__main__":
    main()
