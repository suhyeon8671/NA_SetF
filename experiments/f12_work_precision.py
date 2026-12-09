"""F12 Work–precision (+ F8 reproducible timing).

방법마다 F3이 정한 대로 (h, Δt) 쌍을 줄여 가며
  FTCS: Δt = h^2 / (4 alpha)   (안정 한계, r = 1/4)
  BE  : Δt = C_BE * h^2        (Δt ∝ h^2)
  CN  : Δt = C_CN * h          (Δt ∝ h)
PDE 정확해 대비 오차(T = 0.1, IC-1) vs 실행 시간을 log–log 로 한 그림에 그린다.
질문: 오차 1e-4 에 가장 빨리 도달하는 방법은? BE가 이기는 구간이 있나?
F8: 시간은 3회 실행의 중앙값이고, 세 번의 측정값과 컴퓨터 정보를 함께 저장한다.
"""
import os
import platform
import sys

import numpy as np
import matplotlib.pyplot as plt

from heat.run import run_and_measure, METHODS
from experiments.output import save_figure, save_text, save_csv

NAMES = {"FTCS": "FTCS", "BE": "Backward Euler", "CN": "Crank–Nicolson"}


def machine_info(repeats):
    return (f"platform : {platform.platform()}\n"
            f"processor: {platform.processor() or platform.machine()}\n"
            f"cpu count: {os.cpu_count()}\n"
            f"python   : {sys.version.split()[0]}\n"
            f"numpy    : {np.__version__}\n"
            f"timing   : median of {repeats} runs (time.perf_counter)")


def time_at_error(arr, e):
    # arr 열: n, dt, time, err, cg, steps. 오차 e 에 도달하는 시간 (log–log 직선 보간)
    t, err = arr[:, 2], arr[:, 3]
    for i in range(len(err) - 1):
        if err[i] >= e >= err[i + 1]:
            w = np.log(e / err[i]) / np.log(err[i + 1] / err[i])
            return float(np.exp(np.log(t[i]) + w * np.log(t[i + 1] / t[i]))), "interpolated"
    # 목표에 못 미치면 마지막 두 점으로 연장 (보고서에 "extrapolated"로 표시)
    w = np.log(e / err[-2]) / np.log(err[-1] / err[-2])
    return float(np.exp(np.log(t[-2]) + w * np.log(t[-1] / t[-2]))), "extrapolated"


def best_within_time(arr, t0):
    # 시간 t0 이하로 얻은 측정점 중 가장 작은 오차와 그때의 n (없으면 None)
    ok = arr[:, 2] <= t0
    return (float(arr[ok, 3].min()), int(arr[ok, 0][np.argmin(arr[ok, 3])])) if ok.any() else None


def judge_backward_euler(data):
    # BE의 각 측정점 (시간 t0, 오차 e_be)을 다른 방법과 비교한다.
    #   loses        : 다른 방법에 "시간이 t0 이하이면서 오차가 더 작은" 측정점이 있음
    #   wins         : 시간이 t0 이하인 다른 방법의 측정점이 있고, 그 점들이 모두 BE보다 오차가 큼
    #   no comparison: 시간이 t0 이하인 다른 방법의 측정점이 하나도 없음 (이긴 것이 아님)
    #                  → 참고로 다른 방법의 가장 싼 실행(시간, 오차)을 함께 적는다
    # 1 ms 미만의 측정은 잡음 수준이라 판정에 쓰지 않는다고 표시한다.
    noise_level = 1e-3
    lines = []
    lines.append("\ndoes backward Euler ever win?  (best error another scheme reaches in no more time)")
    verdicts = []
    for n, dt, t0, e_be, cg, steps in data["BE"]:
        parts, beaten, compared = [], False, False
        for other in ["FTCS", "CN"]:
            best = best_within_time(data[other], t0)
            if best is None:
                cheapest = data[other][np.argmin(data[other][:, 2])]
                parts.append(f"{NAMES[other]}: no run this fast (cheapest n={int(cheapest[0])}: "
                             f"{cheapest[3]:.2e} in {cheapest[2]:.4f} s)")
            else:
                compared = True
                parts.append(f"{NAMES[other]}: {best[0]:.2e} (n={best[1]})")
                beaten |= best[0] < e_be
        if beaten:
            verdict = "BE loses"
        elif compared:
            verdict = "BE wins"
        else:
            verdict = "no comparison"
        if t0 < noise_level:
            verdict += " (time < 1 ms: timing noise)"
        verdicts.append(verdict)
        lines.append(f"  BE n = {int(n):4d}, t = {t0:.4f} s, err {e_be:.2e} | " + ", ".join(parts)
                     + f"  → {verdict}")
    wins = sum(v.startswith("BE wins") and "noise" not in v for v in verdicts)
    no_cmp = sum(v.startswith("no comparison") for v in verdicts)
    if wins:
        lines.append(f"  → BE wins at {wins} measured point(s)")
    else:
        lines.append(f"  → BE never wins in this range ({len(verdicts) - no_cmp} points compared, "
                     f"{no_cmp} with no comparison)")

    return lines


def main(alpha=1.0, T=0.1, tol=1e-10, repeats=3, n_list=(10, 20, 40, 80, 160),
         C_BE=1.0, C_CN=0.1, target=1e-4):
    # C_BE, C_CN 은 우리가 고른 비례상수 → 보고서에 적을 것
    dt_rules = {"FTCS": lambda h: h**2 / (4 * alpha),
                "BE": lambda h: C_BE * h**2,
                "CN": lambda h: C_CN * h}

    info = machine_info(repeats)
    print(info)

    data, csv_rows = {}, []
    for key, (solver, use_cg) in METHODS.items():
        pts = []
        for n in n_list:
            h = 1 / n
            dt = dt_rules[key](h)
            kwargs = {"tol": tol} if use_cg else {}
            res = run_and_measure(solver, n, dt, T, alpha, use_cg=use_cg, repeats=repeats, **kwargs)
            steps = int(round(T / dt))
            pts.append((n, dt, res["elapsed_time"], res["error_pde"], res["cg_iterations"], steps))
            csv_rows.append((key, n, h, dt, alpha * dt / h**2, steps, res["error_pde"], res["error_semi"],
                             res["elapsed_time"], *res["times"], res["cg_iterations"]))
            print(f"{NAMES[key]:15s} n = {n:4d}  dt = {dt:.3e}  steps = {steps:6d}  "
                  f"err_PDE = {res['error_pde']:.3e}  time = {res['elapsed_time']:.4f} s")
        data[key] = np.array(pts, dtype=float)
    save_csv("f12_work_precision",
             ["scheme", "n", "h", "dt", "r", "steps", "error_pde", "error_semi", "time_median_s"]
             + [f"time_run{i + 1}_s" for i in range(repeats)] + ["cg_iterations"], csv_rows)

    lines = [info, "",
             f"F12: work–precision, IC-1, T = {T}, CG tol = {tol:g}, error = max-norm vs exact PDE",
             f"dt rules: FTCS h^2/(4 alpha), BE {C_BE:g} h^2, CN {C_CN:g} h", "",
             f"time to reach error {target:g}:"]
    reach = {}
    for key, arr in data.items():
        reach[key], how = time_at_error(arr, target)
        lines.append(f"  {NAMES[key]:15s} {reach[key]:.4f} s  ({how})")
    lines.append(f"  → fastest: {NAMES[min(reach, key=reach.get)]}")

    lines += judge_backward_euler(data)

    lines.append("\nCG iterations per step (IC-1 is an eigenvector, so CG is unusually cheap here):")
    for key in ["BE", "CN"]:
        per_step = ", ".join(f"n={int(n)}: {cg / s:.2f}" for n, _, _, _, cg, s in data[key])
        lines.append(f"  {NAMES[key]:15s} {per_step}")
    save_text("f12_work_precision", "\n".join(lines))

    fig, ax = plt.subplots(figsize=(7, 5))
    style = {"FTCS": "s-", "BE": "o-", "CN": "^-"}
    label = {"FTCS": "FTCS, Δt = h²/4α", "BE": f"Backward Euler, Δt = {C_BE:g}·h²",
             "CN": f"Crank–Nicolson, Δt = {C_CN:g}·h"}
    for key, arr in data.items():
        ax.loglog(arr[:, 2], arr[:, 3], style[key], label=label[key])
        for n, _, t, e, _, _ in arr:
            ax.annotate(f"{int(n)}", (t, e), textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.axhline(target, color="gray", ls=":", lw=1, label=f"target error {target:g}")
    ax.set_xlabel(f"wall-clock time (s, median of {repeats} runs)")
    ax.set_ylabel("max-norm error vs exact PDE, T = 0.1 (dimensionless)")
    ax.set_title("F12: work–precision diagram (labels = n)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, "f12_work_precision")


if __name__ == "__main__":
    main()