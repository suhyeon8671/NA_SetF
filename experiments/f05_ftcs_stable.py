"""보고서 그림 1 (F5): 안정 범위(r = 0.2)에서 계산한 FTCS 해와 PDE 정확해의 중앙 단면.

IC-1, n = 40, alpha = 1, dt = 0.2 h^2 = 1.25e-4, T = 0.1 (800 스텝).
y = 0.5 (배열의 가운데 행)에서 x에 따른 값을 비교하고, 내부 격자점 최대노름 오차를 표로 남긴다.

실행: python -m experiments.f05_ftcs_stable
"""
import numpy as np
import matplotlib.pyplot as plt

from heat import ic1, exact_pde, max_err, run_ftcs
from experiments.output import save_figure, save_text


def main(n=40, alpha=1.0, r=0.2, T=0.1):
    h = 1 / n
    dt = r * h**2 / alpha
    u = run_ftcs(ic1(n), alpha, dt, T)
    exact = exact_pde(n, alpha, T)
    err = max_err(u, exact)

    x = np.linspace(0.0, 1.0, n + 1)
    mid = n // 2                                   # 첫 번째 축이 y 이므로 가운데 행이 y = 0.5

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(x, exact[mid], "k--", lw=1.2, label="Exact PDE")
    ax.plot(x, u[mid], "-", color="C0", marker="o", ms=3.5, markevery=4, lw=1.2,
            label=f"FTCS (r = {r:.2f})")
    ax.set_xlabel("x [-]")
    ax.set_ylabel("Temperature u [-]")
    ax.legend(loc="lower center", fontsize=8)
    fig.tight_layout()
    save_figure(fig, "f05_ftcs_stable")

    steps = int(round(T / dt))
    save_text("f05_ftcs_stable", "\n".join([
        f"F5: FTCS on IC-1, n = {n}, r = {r}, dt = {dt:.4e}, T = {T} ({steps} steps)",
        f"  max-norm error vs exact PDE solution (interior grid points) = {err:.4e}",
        f"  centre value: FTCS = {u[mid, mid]:.6f}, exact = {exact[mid, mid]:.6f}",
    ]))


if __name__ == "__main__":
    main()
