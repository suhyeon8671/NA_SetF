"""F17 (챌린지) ADI (Peaceman–Rachford)를 work–precision 그림에 추가.

(1) 검증: IC-1은 모드 (1,1) 하나라서 ADI 해가 정확히 g_ADI^m U0 이어야 한다 (반올림 수준).
    삼중대각 풀이기(Thomas)는 작은 dense 행렬 곱으로 잔차를 확인한다.
(2) 시간 차수: IC-1, n = 40, T = 0.1, 반이산 정확해 대비 → 기울기 2.
(3) work–precision: F12와 같은 규칙 (FTCS Δt = h²/4, BE Δt = 1·h², CN·ADI Δt = 0.1·h),
    IC-1, T = 0.1, PDE 정확해 대비 오차 vs 시간 (3회 중앙값).
(4) IC-1은 고유벡터라서 CG가 한 스텝에 1~2번이면 끝난다 (F12 표 참고). 일반 데이터의 비용을 보려고
    IC-2에서 CN(CG)과 ADI의 한 스텝 시간을 n에 따라 잰다.
(5) 거친 데이터: ADI도 L-안정이 아니다. IC-2, r = 10에서 음수가 생기는지 확인.
"""
import time

import numpy as np
import matplotlib.pyplot as plt

from heat.problem import ic1, ic2, exact_semidiscrete, semidiscrete_solution
from heat.run import run_and_measure, run_implicit, METHODS
from heat.steppers import cn_step, be_step
from heat.adi import thomas_factor, thomas_solve, adi_step, run_adi, adi, adi_factor
from experiments.output import save_figure, save_text, save_csv

NAMES = {"FTCS": "FTCS", "BE": "Backward Euler", "CN": "Crank–Nicolson", "ADI": "ADI (Peaceman–Rachford)"}


def per_step_time(step, u0, steps=5, repeats=3):
    # 처음 steps 스텝의 한 스텝 평균 시간 (repeats 번 잰 것의 중앙값)
    times = []
    for _ in range(repeats):
        u = u0.copy()
        t0 = time.perf_counter()
        for _ in range(steps):
            u = step(u)
        times.append((time.perf_counter() - t0) / steps)
    return float(np.median(times))


def main(alpha=1.0, T=0.1, tol=1e-10, repeats=3, n_list=(10, 20, 40, 80, 160), C_BE=1.0, C_CN=0.1,
         target=1e-4, cost_n=(20, 40, 80, 160)):
    lines = ["F17: Peaceman–Rachford ADI", ""]

    # ── (1) 검증 ───────────────────────────────────────────────
    m, c = 7, 3.0
    Tm = 2 * np.eye(m) - np.eye(m, k=1) - np.eye(m, k=-1)
    d = np.random.default_rng(0).random((m, 4))
    res = np.max(np.abs((np.eye(m) + c * Tm) @ thomas_solve(thomas_factor(m, c), d) - d))
    lines.append(f"(1) Thomas solver residual on a 7x7 test (dense product as a check): {res:.1e}")
    n, r = 40, 10.0
    u, fac = ic1(n), thomas_factor(n - 1, 0.5 * r)
    for _ in range(5):
        u = adi_step(u, r, fac)
    lines.append(f"    IC-1, n = 40, r = 10, 5 steps: max |U^5 - g_ADI^5 U^0| = "
                 f"{np.max(np.abs(u - adi_factor(n, r) ** 5 * ic1(n))):.1e}  (g_ADI = {adi_factor(n, r):.6f})")

    # ── (2) 시간 차수 ──────────────────────────────────────────
    lines += ["", f"(2) temporal order, IC-1, n = 40, T = {T}, error vs semi-discrete exact (4), max norm",
              "        dt        ADI error   order     CN error    order"]
    semi = exact_semidiscrete(40, alpha, T)
    prev = None
    order_rows = []
    for dt in (1e-2, 5e-3, 2.5e-3, 1.25e-3, 6.25e-4):
        e_adi = np.max(np.abs(run_adi(ic1(40), alpha, dt, T) - semi))
        e_cn = np.max(np.abs(run_implicit("CN", ic1(40), alpha, dt, T, 1e-12)[0] - semi))
        o = ("   -  ", "   -  ") if prev is None else (f"{np.log2(prev[0] / e_adi):6.3f}", f"{np.log2(prev[1] / e_cn):6.3f}")
        lines.append(f"  {dt:.3e}   {e_adi:.3e}   {o[0]}   {e_cn:.3e}   {o[1]}")
        prev = (e_adi, e_cn)
        order_rows.append((dt, e_adi, e_cn))
    lines.append("  → 기울기 2. IC-1(모드 (1,1))에서는 g_ADI(Δt) = g1(μ)² 이 CN을 Δt/2로 두 번 한 것과 정확히 같아서,")
    lines.append("    ADI(Δt)의 오차 = CN(Δt/2)의 오차, 즉 CN보다 4배 작다 (λ11 = 2μ1 이라 가능한 우연한 일치).")

    # ── (3) work–precision ─────────────────────────────────────
    dt_rules = {"FTCS": lambda h: h**2 / (4 * alpha), "BE": lambda h: C_BE * h**2,
                "CN": lambda h: C_CN * h, "ADI": lambda h: C_CN * h}
    solvers = dict(METHODS)
    solvers["ADI"] = (adi, False)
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
            lines.append(f"  {NAMES[key]:25s} n = {nn:4d}  dt = {dt:.3e}  err = {res['error_pde']:.3e}  "
                         f"time = {res['elapsed_time']:.4f} s  CG = {res['cg_iterations']}")
        data[key] = np.array(pts)
    spatial = abs(np.exp(-alpha * (4 - 4 * np.cos(np.pi / 40)) * T * 40**2) - np.exp(-2 * np.pi**2 * alpha * T))
    lines.append(f"  n = 40: spatial error |semi-discrete - PDE| = {spatial:.3e}. CN: {spatial:.3e} - (time error) "
                 f"→ the two errors have opposite signs and partly cancel (F11 (b)), ADI's smaller time error cancels less.")
    save_csv("f17_work_precision", ["scheme", "n", "dt", "error_pde", "time_median_s", "cg_iterations"], csv_rows)
    lines.append(f"  fastest run reaching error <= {target:g}:")
    for key, arr in data.items():
        ok = arr[:, 3] <= target
        lines.append(f"    {NAMES[key]:25s} " + (f"n = {int(arr[ok, 0][0])}, {arr[ok, 2][0]:.4f} s" if ok.any() else "not reached"))

    # ── (4) 한 스텝 비용: IC-2 (일반 데이터) ────────────────────────
    lines += ["", "(4) cost per time step on IC-2 (rough data), dt = 0.1 h (r = 0.1 n), first 5 steps, median of 3",
              "      n     r     CN+CG time/step   CG iterations/step   ADI time/step   ratio CN/ADI"]
    cost = []
    for nn in cost_n:
        r = 0.1 * nn
        its = []

        def cn(u):
            u2, it = cn_step(u, r, tol)
            its.append(it)
            return u2

        fac = thomas_factor(nn - 1, 0.5 * r)
        t_cn = per_step_time(cn, ic2(nn))
        t_adi = per_step_time(lambda u: adi_step(u, r, fac), ic2(nn))
        it_mean = np.mean(its)
        cost.append((nn, t_cn, t_adi, it_mean))
        lines.append(f"  {nn:5d}  {r:5.1f}     {t_cn * 1e3:8.3f} ms          {it_mean:6.1f}            "
                     f"{t_adi * 1e3:7.3f} ms      {t_cn / t_adi:6.1f}")
    cost = np.array(cost)
    s_cn = np.polyfit(np.log(cost[:, 0]), np.log(cost[:, 1]), 1)[0]
    s_adi = np.polyfit(np.log(cost[:, 0]), np.log(cost[:, 2]), 1)[0]
    lines.append(f"  fitted growth of time/step with n: CN+CG ~ n^{s_cn:.2f}, ADI ~ n^{s_adi:.2f} "
                 f"(theory: ADI n^2; CG n^2 x sqrt(1 + 4r) iterations ~ n^2.5 when r ∝ n)")
    lines.append("  ※ 이 크기에서는 ADI의 시간이 연산량(n²)보다 파이썬 반복문 횟수(Thomas 알고리즘의 n번)에 좌우돼서")
    lines.append("    기울기가 이론보다 작게 나온다. 그래도 n = 160에서 CN+CG보다 한 스텝이 훨씬 싸다.")

    # ── (5) 거친 데이터 ───────────────────────────────────────────
    n, r = 40, 10.0
    dt = r / n**2
    fac = thomas_factor(n - 1, 0.5 * r)
    ua, uc, ub = ic2(n), ic2(n), ic2(n)
    lines += ["", "(5) IC-2, n = 40, r = 10: max-norm error vs semi-discrete exact (sine-mode reference), interior min U",
              "    step    ADI error   CN error   BE error    ADI min U   CN min U"]
    for m in range(1, 6):
        ua = adi_step(ua, r, fac)
        uc, _ = cn_step(uc, r, 1e-10)
        ub, _ = be_step(ub, r, 1e-10)
        ref = semidiscrete_solution(ic2(n), alpha, m * dt)
        if m in (1, 2, 5):
            lines.append(f"    {m:4d}    {np.max(np.abs(ua - ref)):.3e}   {np.max(np.abs(uc - ref)):.3e}  "
                         f"{np.max(np.abs(ub - ref)):.3e}   {ua[1:-1, 1:-1].min():+.4f}    {uc[1:-1, 1:-1].min():+.4f}")
    lines += ["    ADI의 고주파 증폭인자: (높은, 낮은) 모드는 g → −1 (부호 교대), (높은, 높은) 모드는 g → (−1)(−1) = +1.",
              "    → ADI도 L-안정이 아니다. 이 경우 음수는 생기지 않았지만(모서리의 (높은, 높은) 모드가 부호를 안 바꿔서),",
              "      불연속선 근처 톱니 진동이 남아 오차가 BE보다 4~7배 크다. 거친 데이터에는 시작 단계가 필요하다."]
    save_text("f17_adi", "\n".join(lines))

    # ── 그림 ─────────────────────────────────────────────────────
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
    style = {"FTCS": "s-", "BE": "o-", "CN": "^-", "ADI": "D-"}
    label = {"FTCS": "FTCS, Δt = h²/4α", "BE": f"Backward Euler, Δt = {C_BE:g}·h²",
             "CN": f"Crank–Nicolson (CG), Δt = {C_CN:g}·h", "ADI": f"ADI, Δt = {C_CN:g}·h"}
    for key, arr in data.items():
        a1.loglog(arr[:, 2], arr[:, 3], style[key], label=label[key], lw=2.2 if key == "ADI" else 1.4)
        for nn, _, t, e in arr:
            a1.annotate(f"{int(nn)}", (t, e), textcoords="offset points", xytext=(4, 4), fontsize=7)
    a1.axhline(target, color="gray", ls=":", lw=1, label=f"target error {target:g}")
    a1.set_xlabel(f"wall-clock time (s, median of {repeats} runs)")
    a1.set_ylabel("max-norm error vs exact PDE, T = 0.1 (dimensionless)")
    a1.set_title("(a) work–precision with ADI (IC-1, labels = n)")
    a1.grid(True, which="major", color="0.85", lw=0.8)
    a1.legend(fontsize=8)

    a2.loglog(cost[:, 0], cost[:, 1] * 1e3, "^-", label="Crank–Nicolson + CG")
    a2.loglog(cost[:, 0], cost[:, 2] * 1e3, "D-", label="ADI")
    ref = cost[0, 2] * 1e3 * (cost[:, 0] / cost[0, 0]) ** 2
    a2.loglog(cost[:, 0], ref, "k--", lw=1, label="slope 2 (O(n²) per step)")
    a2.set_xticks(cost[:, 0])
    a2.set_xticklabels([str(int(v)) for v in cost[:, 0]])
    a2.minorticks_off()
    a2.set_xlabel("n (grid intervals per side)")
    a2.set_ylabel("time per step (ms, median of 3)")
    a2.set_title("(b) cost per step on IC-2, Δt = 0.1·h")
    a2.grid(True, which="major", color="0.85", lw=0.8)
    a2.legend(fontsize=8)
    fig.suptitle("F17: Peaceman–Rachford ADI", fontsize=12)
    fig.tight_layout()
    save_figure(fig, "f17_adi")


if __name__ == "__main__":
    main()
