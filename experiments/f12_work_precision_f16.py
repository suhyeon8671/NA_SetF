"""보고서 그림 5와 표 8 (F12): F16의 IC-1 실측값으로 그린 다섯 방법의 비용–정확도.

F16(`python -m experiments.f16_banded_cholesky`)이 저장한 results/excel/f16_work_precision.csv 를 읽어
FTCS, BE+CG, CN+CG, BE+Cholesky, CN+Cholesky 를 한 그림에 그린다. 새로 시간을 재지 않는다.
시간 간격: FTCS h^2/4, 두 BE 변형 h^2, 두 CN 변형 0.1h (F16 의 기본값).

실행 순서: python -m experiments.f16_banded_cholesky  →  python -m experiments.f12_work_precision_f16
(python run_challenge.py 는 이 순서로 둘 다 실행한다.)
"""
import math

import matplotlib.pyplot as plt

from experiments.output import load_csv, save_figure, save_text

# CSV 의 scheme 이름 → 그림 범례 이름과 모양
STYLE = {
    "FTCS":    ("FTCS",        dict(color="C0", marker="s", ls="-")),
    "BE":      ("BE+CG",       dict(color="C1", marker="o", ls="-")),
    "CN":      ("CN+CG",       dict(color="C2", marker="^", ls="-")),
    "BE-Chol": ("BE+Cholesky", dict(color="C3", marker="o", ls="--", mfc="none")),
    "CN-Chol": ("CN+Cholesky", dict(color="C4", marker="x", ls="--")),
}


def main(target=1e-4):
    rows = load_csv("f16_work_precision")
    data = {key: sorted([r for r in rows if r["scheme"] == key], key=lambda r: r["n"]) for key in STYLE}

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for key, (label, style) in STYLE.items():
        pts = data[key]
        if not pts:
            continue
        t = [p["time_median_s"] for p in pts]
        e = [p["error_pde"] for p in pts]
        ax.loglog(t, e, lw=1.4, ms=4.5, label=label, **style)
        for p in pts:
            ax.annotate(f"{int(p['n'])}", (p["time_median_s"], p["error_pde"]),
                        textcoords="offset points", xytext=(3, 4), fontsize=6)
    ax.axhline(target, color="gray", ls=":", lw=1.2, label=f"Target $10^{{{round(math.log10(target))}}}$")
    ax.set_xlabel("Wall-clock time [s] (median of 3 runs)")
    ax.set_ylabel("PDE max-norm error at T = 0.1 [dimensionless]")
    ax.legend(ncol=2, fontsize=7, loc="upper right")
    fig.tight_layout()
    save_figure(fig, "f12_work_precision_f16")

    # 표 8: 목표 오차 이하를 달성한 실행 중 가장 짧은 시간
    lines = [f"F12 (from F16 IC-1 measurements): fastest run with PDE max-norm error <= {target:g}, T = 0.1",
             f"  {'method':12s} {'n':>4s}   {'max error':>11s}   {'time (s), median':>17s}   {'min–max of 3 runs':>20s}"]
    for key, (label, _) in STYLE.items():
        ok = [p for p in data[key] if p["error_pde"] <= target]
        if ok:
            best = min(ok, key=lambda p: p["time_median_s"])
            spread = (f"{best['time_min_s']:.6f}–{best['time_max_s']:.6f}"
                      if "time_min_s" in best else "(not recorded)")
            lines.append(f"  {label:12s} {int(best['n']):4d}   {best['error_pde']:.4e}   {best['time_median_s']:17.6f}   {spread:>20s}")
        else:
            lines.append(f"  {label:12s}    -   not reached in the measured range")
    save_text("f12_work_precision_f16", "\n".join(lines))


if __name__ == "__main__":
    main()
