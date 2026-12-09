"""F18 (챌린지) Neumann boundary: 단열 벽에서 전체 열 Σ u_ij h² 가 반올림 오차까지 보존되는가.

(1) 검증: IC-N = 1 + cos πx cos πy (단열 벽의 고유함수).
    PDE 정확해  u = 1 + e^{−2π²αt} cos πx cos πy,
    반이산 정확해 U(t) = 1 + e^{−αλ11 t/h²} cos πx_i cos πy_j,  λ11 = 4 − 4cos πh  (Dirichlet와 같은 값)
    → BE·CN 시간 차수, CN 공간 차수 (셀 중심 격자도 2차).
(2) 보존: 사각형 초기값 (가운데 [¼, ¾]² 의 셀만 1), n = 40, 200 스텝.
    FTCS(r = ¼), BE·CN(r = 1)을 CG tol 10⁻⁴·10⁻¹⁰, warm start·0에서 시작으로 비교한다.
(3) 오래 돌리면 해는 평균값 (전체 열 / 넓이) = 0.25 로 평평해진다.
"""
import numpy as np
import matplotlib.pyplot as plt

from heat.neumann import cell_centers, apply_AN, total_heat, ftcs_step_N, be_step_N, cn_step_N
from heat.cg_general import check_spd_operator
from experiments.output import save_figure, save_text

EPS = np.finfo(float).eps


def ic_cos(n):
    x = cell_centers(n)
    return 1 + np.outer(np.cos(np.pi * x), np.cos(np.pi * x))


def ic_box(n):
    x = cell_centers(n)
    f = ((x > 0.25) & (x < 0.75)).astype(float)
    return np.outer(f, f)


def run(step, u0, r, num_steps, **kw):
    u, its = u0.copy(), 0
    for _ in range(num_steps):
        out = step(u, r, **kw)
        if isinstance(out, tuple):
            u, it = out
            its += it
        else:
            u = out
    return u, its


def main(alpha=1.0, T=0.1, n_box=40, box_steps=200, tol_list=(1e-4, 1e-10)):
    lines = ["F18: insulated walls (Neumann), cell-centred grid, ghost cells by reflection", ""]

    # ── (1) 검증 ───────────────────────────────────────────────
    n = 40
    h = 1 / n
    x = cell_centers(n)
    v = np.outer(np.cos(np.pi * x), np.cos(np.pi * x))
    lam11 = 4 - 4 * np.cos(np.pi * h)
    check_spd_operator(lambda w: w + apply_AN(w), (n, n))            # I + A_N 이 SPD인지 점검
    lines.append(f"A_N check: max |sum(A_N u)| over a random u = "
                 f"{abs(np.sum(apply_AN(np.random.default_rng(0).random((n, n))))):.1e}  (should be rounding)")
    lines.append(f"cos-mode eigenvector check: max|A_N v - lambda11 v| = {np.max(np.abs(apply_AN(v) - lam11 * v)):.1e}")
    lines.append("")
    lines.append(f"(1a) temporal order, n = {n}, T = {T}, error vs semi-discrete exact (max norm)")
    lines.append("      dt        BE error    order     CN error    order")
    semi = 1 + np.exp(-alpha * lam11 * T / h**2) * v
    prev = None
    for dt in (2e-3, 1e-3, 5e-4):
        r = alpha * dt / h**2
        m = int(round(T / dt))
        e_be = np.max(np.abs(run(be_step_N, ic_cos(n), r, m, tol=1e-12)[0] - semi))
        e_cn = np.max(np.abs(run(cn_step_N, ic_cos(n), r, m, tol=1e-12)[0] - semi))
        o = ("   -  ", "   -  ") if prev is None else (f"{np.log2(prev[0] / e_be):6.3f}", f"{np.log2(prev[1] / e_cn):6.3f}")
        lines.append(f"  {dt:.1e}   {e_be:.3e}   {o[0]}    {e_cn:.3e}   {o[1]}")
        prev = (e_be, e_cn)

    lines.append("")
    lines.append(f"(1b) spatial order, CN with dt = h/10, T = {T}, error vs exact PDE solution (max norm)")
    lines.append("      n      CN error    order")
    prev = None
    for nn in (10, 20, 40, 80):
        hh = 1 / nn
        dt = hh / 10
        xx = cell_centers(nn)
        exact = 1 + np.exp(-2 * np.pi**2 * alpha * T) * np.outer(np.cos(np.pi * xx), np.cos(np.pi * xx))
        e = np.max(np.abs(run(cn_step_N, ic_cos(nn), alpha * dt / hh**2, int(round(T / dt)), tol=1e-12)[0] - exact))
        o = "   -  " if prev is None else f"{np.log2(prev / e):6.3f}"
        lines.append(f"  {nn:5d}    {e:.3e}   {o}")
        prev = e

    # ── (2) 보존 ───────────────────────────────────────────────
    n = n_box
    h = 1 / n
    u0 = ic_box(n)
    H0 = total_heat(u0, h)
    cases = [("FTCS, r = 1/4", ftcs_step_N, 0.25, {})]
    for tol in tol_list:
        cases.append((f"BE, r = 1, tol {tol:.0e}, warm start", be_step_N, 1.0, dict(tol=tol, warm=True)))
        cases.append((f"BE, r = 1, tol {tol:.0e}, zero start", be_step_N, 1.0, dict(tol=tol, warm=False)))
    cases.append((f"CN, r = 1, tol {tol_list[0]:.0e}, warm start", cn_step_N, 1.0, dict(tol=tol_list[0], warm=True)))
    cases.append((f"CN, r = 1, tol {tol_list[0]:.0e}, zero start", cn_step_N, 1.0, dict(tol=tol_list[0], warm=False)))

    drift = {}
    lines += ["", f"(2) conservation, box initial data, n = {n}, H(0) = {H0:.6f}, {box_steps} steps",
              "    case                                   max |H(t) - H(0)| / H(0)    total CG iterations"]
    for label, step, r, kw in cases:
        u, d, its = u0.copy(), [], 0
        for _ in range(box_steps):
            out = step(u, r, **kw)
            if isinstance(out, tuple):
                u, it = out
                its += it
            else:
                u = out
            d.append(abs(total_heat(u, h) - H0) / H0)
        drift[label] = np.array(d)
        lines.append(f"    {label:38s}   {max(d):.2e}                   {its}")
    lines += ["    machine epsilon = 2.2e-16",
              "  → FTCS와 warm start CG는 tol과 상관없이 반올림 수준으로 보존된다.",
              "    zero start CG는 보존 오차가 tol 수준이다.",
              "  이유: B = I + sA_N 이면 1ᵀB = 1ᵀ. warm start(x0 = U^m)의 첫 잔차는 r0 = b − B U^m = −c·A_N U^m 꼴이라",
              "        합이 0이고, CG의 갱신 방향은 모두 r0, B r0, B² r0, ... 의 결합이라 합이 0이다.",
              "        따라서 CG를 어디서 멈추든 Σ U^{m+1} = Σ U^m. zero start는 첫 잔차의 합이 0이 아니라서",
              "        남은 잔차만큼(≈ tol) 열이 생기거나 사라진다."]

    # ── (3) 오래 돌리기: 평균값으로 평평해짐 ─────────────────────
    snap_t = (0.0, 0.01, 0.05, 0.3)
    dt = 1.0 * h**2
    u, snaps, t = u0.copy(), {0.0: u0.copy()}, 0.0
    for target in snap_t[1:]:
        while t < target - 1e-12:
            u, _ = be_step_N(u, 1.0, tol=1e-10)
            t += dt
        snaps[target] = u.copy()
    lines += ["", f"(3) BE r = 1: at t = {snap_t[-1]}, min U = {u.min():.6f}, max U = {u.max():.6f}, "
                  f"mean = {u.mean():.12f} (= H(0) / area = {H0:.12f})"]
    save_text("f18_neumann", "\n".join(lines))

    # ── 그림 ─────────────────────────────────────────────────────
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
    steps = np.arange(1, box_steps + 1)
    for label, d in drift.items():
        style = "--" if "zero start" in label else "-"
        running = np.maximum.accumulate(d)                  # 지금까지의 최대값 (선이 깔끔하게 보이도록)
        a1.semilogy(steps, np.maximum(running, 1e-18), style, lw=1.6, label=label)
    a1.axhline(EPS, color="k", lw=1, ls=":", label="machine epsilon")
    a1.set_xlabel("time step m")
    a1.set_ylabel("max over steps ≤ m of |H − H(0)| / H(0) (dimensionless)")
    a1.set_title("(a) conservation of total heat H = Σ u h²\n(running maximum; exactly 0 drawn at 1e-18)")
    a1.grid(True, which="major", color="0.85", lw=0.8)
    a1.legend(fontsize=7, loc="center right")

    xc = cell_centers(n)
    mid = n // 2
    for tt, s in snaps.items():
        a2.plot(xc, s[mid], "-", lw=1.2, label=f"t = {tt:g}")          # 점 없이 선만 (F13 단면 그림과 같은 모양)
    a2.axhline(H0, color="gray", ls="--", lw=1, label=f"mean value {H0:g}")
    a2.set_xlabel("x (dimensionless)")
    a2.set_ylabel("u(x, y ≈ ½, t) (dimensionless)")
    a2.set_title("(b) insulated walls: the box spreads to its mean value")
    a2.grid(True, which="major", color="0.85", lw=0.8)
    a2.legend(fontsize=8)
    fig.suptitle(f"F18: Neumann boundary, cell-centred grid, n = {n}", fontsize=12)
    fig.tight_layout()
    save_figure(fig, "f18_neumann")


if __name__ == "__main__":
    main()
