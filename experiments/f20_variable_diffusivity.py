"""F20 (챌린지) Variable diffusivity: u_t = ∇·(α(x, y)∇u), α에 점프가 있을 때 안정성 한계.

두 가지 α를 쓴다 (n = 40, IC-2, 경계 u = 0).
  jump     : x < 1/2 에서 α = 1, x > 1/2 에서 α = 10   (영역의 절반)
  inclusion: 가운데 작은 정사각형 |x−½|, |y−½| < 0.1 에서만 α = 10  (넓이 4%)
예측: FTCS 안정 조건은 Δt ≤ 2h²/λ_max(A_α) 이고, Gershgorin 정리로 λ_max ≤ 8 α_max 이므로
      한계는 대략 h²/(4 α_max) — α가 큰 영역이 아무리 작아도 α_max 가 한계를 정한다.
r_max = α_max Δt / h² 로 쓰면 F9와 같은 꼴: r_max ∈ {0.20, 0.25, 0.26, 0.30}.
비교: α = 1 기준으로 Δt = h²/4 를 고르면 (r_max = 2.5) 바로 폭발한다.
"""
import numpy as np
import matplotlib.pyplot as plt

from heat.problem import grid, ic2
from heat.variable import face_coefficients, ftcs_step_var, be_step_var, gershgorin_bound, power_iteration
from experiments.output import save_figure, save_text

ALPHA_HIGH = 10.0
FIELDS = {
    "jump": lambda X, Y: np.where(X > 0.5, ALPHA_HIGH, 1.0),
    "inclusion": lambda X, Y: np.where((np.abs(X - 0.5) < 0.1) & (np.abs(Y - 0.5) < 0.1), ALPHA_HIGH, 1.0),
}


def main(n=40, T=0.05, r_list=(0.20, 0.25, 0.26, 0.30), r_naive=0.25, rho_be=10.0, be_steps=5):
    h = 1 / n
    x = grid(n)
    u0 = ic2(n)
    lines = [f"F20: variable diffusivity, n = {n}, IC-2, u = 0 on the boundary, alpha in {{1, {ALPHA_HIGH:g}}}",
             "lambda_max(A_alpha) by our own power iteration (4000 iterations, Rayleigh quotient)", ""]

    eig = {}
    lines.append("  field       lambda_max   Gershgorin <= 8*alpha_max   dt limit 2h^2/lambda_max   "
                 "h^2/(4*alpha_max)   h^2/(4*alpha_min)")
    for name, f in FIELDS.items():
        ax, ay = face_coefficients(f, n)
        lam, v = power_iteration(ax, ay)
        eig[name] = (ax, ay, lam, v)
        lines.append(f"  {name:10s}  {lam:10.4f}   {gershgorin_bound(ax, ay):8.3f} <= {8 * ALPHA_HIGH:5.1f}"
                     f"            {2 * h**2 / lam:.4e}                 {h**2 / (4 * ALPHA_HIGH):.4e}"
                     f"          {h**2 / 4:.4e}")
    lam_const = 4 + 4 * np.cos(np.pi * h)
    lines.append(f"  (alpha = 1 everywhere: lambda_max = {lam_const:.4f}, dt limit {2 * h**2 / lam_const:.4e})")
    lines.append("  → 넓이 4%인 inclusion도 lambda_max 가 jump와 거의 같다: 한계는 alpha_max 가 정한다.")

    # ── FTCS: jump 경우, r_max = alpha_max dt / h^2 ─────────────────
    ax, ay, lam, v_top = eig["jump"]
    cases = [(r, f"r_max = {r:.2f}") for r in r_list] + [(r_naive * ALPHA_HIGH, f"dt = h²/4 from α_min (r_max = {r_naive * ALPHA_HIGH:g})")]
    hist, final = {}, {}
    lines += ["", "FTCS on the jump field (T = 0.05; stop if max|U| > 1e8)",
              "  case                          dt          steps   final t     max|U| at end   "
              "growth/step (measured)   1 - dt*lambda_max/h^2 (theory)"]
    for r_max, label in cases:
        dt = r_max * h**2 / ALPHA_HIGH
        rho = dt / h**2
        num_steps = int(np.floor(T / dt + 1e-9))
        u = u0.copy()
        t_list, max_list, coef = [0.0], [np.max(np.abs(u))], [float(np.sum(u * v_top))]
        for m in range(1, num_steps + 1):
            u = ftcs_step_var(u, rho, ax, ay)
            t_list.append(m * dt)
            max_list.append(np.max(np.abs(u)))
            coef.append(float(np.sum(u * v_top)))
            if max_list[-1] > 1e8:
                break
        coef = np.array(coef)
        k = min(20, len(coef) - 1)
        ratios = coef[1:k + 1] / coef[:k]
        growth = np.sign(np.median(ratios)) * np.exp(np.mean(np.log(np.abs(ratios))))   # 부호 포함 기하평균
        theory = 1 - rho * lam
        hist[label] = (np.array(t_list), np.array(max_list))
        final[label] = u
        lines.append(f"  {label:28s}  {dt:.3e}  {len(t_list) - 1:6d}  {t_list[-1]:.4f}   {max_list[-1]:12.3e}"
                     f"    {growth:+.4f}                  {theory:+.4f}")
    lines.append("  (measured growth = signed geometric mean of c_{m+1}/c_m over the first 20 steps, "
                 "c_m = coefficient of the top eigenvector)")

    # ── BE: 같은 점프에서 큰 Δt 도 안정 (A_alpha 가 SPD라서 A-안정 논리가 그대로 성립) ──
    lines += ["", f"Backward Euler with dt = {rho_be:g} h^2 (r_max = {rho_be * ALPHA_HIGH:g}), {be_steps} steps, CG tol 1e-10, warm start"]
    for name in ["jump", "inclusion"]:
        axx, ayy = eig[name][0], eig[name][1]
        u, its = u0.copy(), []
        for _ in range(be_steps):
            u, it = be_step_var(u, rho_be, axx, ayy)
            its.append(it)
        lines.append(f"  {name:10s}: interior min U = {u[1:-1, 1:-1].min():+.3e}, max U = {u.max():.4f}, "
                     f"CG iterations per step = {its}")
    ones = lambda X, Y: np.ones_like(X)
    a1, b1 = face_coefficients(ones, n)
    u, its = u0.copy(), []
    for _ in range(be_steps):
        u, it = be_step_var(u, rho_be, a1, b1)
        its.append(it)
    lines.append(f"  alpha = 1 : interior min U = {u[1:-1, 1:-1].min():+.3e}, max U = {u.max():.4f}, "
                 f"CG iterations per step = {its}")
    lines.append("  → implicit은 여전히 안정하고 0 <= U <= 1 을 지킨다. 대신 조건수 1 + 8 r_max 가 커져서 CG 반복이 늘어난다.")
    save_text("f20_variable_diffusivity", "\n".join(lines))

    # ── 그림 ─────────────────────────────────────────────────────
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    ax0 = axs[0]
    for label, (t, mx) in hist.items():
        if "α_min" in label:
            style = dict(ls=":", lw=2.2, color="purple")
        elif label == f"r_max = {min(r_list):.2f}":
            style = dict(ls="--", lw=2.4, zorder=3)      # 0.20과 0.25는 거의 겹쳐서 굵은 점선으로
        else:
            style = dict(lw=1.6)
        ax0.semilogy(t, mx, label=label, **style)
    ax0.set_xlabel("time t (dimensionless)")
    ax0.set_ylabel("max |U^m| (dimensionless)")
    ax0.set_title("(a) FTCS on the jump field (α = 1 | 10)")
    ax0.grid(True, which="major", color="0.85", lw=0.8)
    ax0.legend(fontsize=8)

    u_end = final["r_max = 0.26"]
    lim = np.max(np.abs(u_end))
    m1 = axs[1].pcolormesh(x, x, u_end, shading="nearest", cmap="RdBu_r", vmin=-lim, vmax=lim)
    axs[1].axvline(0.5, color="k", lw=1, ls=":")
    axs[1].set_aspect("equal")
    axs[1].set_title(f"(b) FTCS r_max = 0.26 at t = {hist['r_max = 0.26'][0][-1]:.3f}")
    axs[1].set_xlabel("x")
    axs[1].set_ylabel("y")
    fig.colorbar(m1, ax=axs[1], shrink=0.8, label="u (dimensionless)")

    v = eig["inclusion"][3]
    m2 = axs[2].pcolormesh(x, x, np.abs(v) / np.abs(v).max(), shading="nearest", cmap="viridis")
    axs[2].plot([0.4, 0.6, 0.6, 0.4, 0.4], [0.4, 0.4, 0.6, 0.6, 0.4], "w--", lw=1)
    axs[2].set_aspect("equal")
    axs[2].set_title(f"(c) top eigenvector, inclusion (λ_max = {eig['inclusion'][2]:.1f})")
    axs[2].set_xlabel("x")
    axs[2].set_ylabel("y")
    fig.colorbar(m2, ax=axs[2], shrink=0.8, label="|v| / max|v|")
    fig.suptitle("F20: variable diffusivity — the explicit limit is set by α_max, wherever it is", fontsize=12)
    fig.tight_layout()
    save_figure(fig, "f20_variable_diffusivity")


if __name__ == "__main__":
    main()
