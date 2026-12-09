"""F5–F7 구현 검증.

  [1] FTCS, IC-1, n = 40, T = 0.1 (F5)
  [2] BE·CN, IC-1, n = 40: PDE 정확해와 반이산 정확해 대비 최대노름 오차 (F6)
  [3] n <= 20: 우리 CG 한 스텝 vs dense numpy.linalg.solve 한 스텝 (reference) (F6)
  [4] warm start vs zero start: CG 총 반복 수 (F6)
  [5] SPD 판단: 이론 고유값 범위 vs dense eigvalsh (reference), SPD가 아닌 경우 거부 (F4·F6)
  [6] harness: 세 방법의 두 오차, 시간(3회 중앙값), CG 반복 수 (F7)

numpy.linalg.solve 와 eigvalsh 는 이 파일에서 n <= 20 참조(reference) 비교에만 쓴다.
"""
import numpy as np

from heat.problem import ic1, ic2, exact_pde, exact_semidiscrete, max_err
from heat.cg import cg_solve, check_spd
from heat.steppers import be_step, cn_step
from heat.run import run_ftcs, run_implicit, run_and_measure, METHODS
from experiments.output import save_text


# ── dense 참조해 (reference, n <= 20 에서만) ─────────────────────
def build_A_dense(n):
    # (n−1)^2 x (n−1)^2 Poisson 행렬. 참조 비교 전용, 본 계산에는 쓰지 않음
    m = n - 1
    K = 2 * np.eye(m) - np.eye(m, k=1) - np.eye(m, k=-1)
    return np.kron(np.eye(m), K) + np.kron(K, np.eye(m))


def dense_reference_step(u, r, scheme):
    # 같은 한 스텝을 numpy.linalg.solve 로 푼 참조해 (reference)
    n = u.shape[0] - 1
    m = n - 1
    A = build_A_dense(n)
    I = np.eye(m * m)
    v = u[1:-1, 1:-1].reshape(-1)
    if scheme == "BE":
        M, rhs = I + r * A, v
    else:
        M, rhs = I + 0.5 * r * A, (I - 0.5 * r * A) @ v
    w = np.linalg.solve(M, rhs)          # reference only
    out = np.zeros_like(u)
    out[1:-1, 1:-1] = w.reshape(m, m)
    return out


def main(alpha=1.0, T=0.1, tol=1e-10):
    lines = []

    # [1] FTCS (F5): r = 0.2, 800 스텝
    n = 40
    mid = n // 2
    dt = T / 800
    u = run_ftcs(ic1(n), alpha, dt, T)
    lines.append(f"[1] FTCS, IC-1, n = {n}, dt = {dt:g} (r = {alpha * dt * n**2:g}), T = {T}")
    lines.append(f"    center {u[mid, mid]:.8f},  err_PDE {max_err(u, exact_pde(n, alpha, T)):.3e},"
                 f"  err_semi {max_err(u, exact_semidiscrete(n, alpha, T)):.3e}")

    # [2] BE·CN (F6)
    lines.append(f"\n[2] IC-1, n = {n}, T = {T}, tol = {tol:g}")
    lines.append(" scheme    dt      r   center      err_PDE    err_semi  CG_iters")
    for scheme in ["BE", "CN"]:
        for dt in [1e-2, 5e-3, 1e-3]:
            u, iters = run_implicit(scheme, ic1(n), alpha, dt, T, tol)
            lines.append(f" {scheme:>4} {dt:8.0e} {alpha * dt * n**2:5.1f} {u[mid, mid]:.6f}"
                         f"  {max_err(u, exact_pde(n, alpha, T)):.3e}"
                         f"  {max_err(u, exact_semidiscrete(n, alpha, T)):.3e}  {iters:6d}")

    # [3] CG vs dense reference (IC-1은 고유벡터라 너무 쉬우므로 난수 초기값으로도 확인)
    lines.append("\n[3] one step: own CG vs dense numpy.linalg.solve (reference)")
    lines.append(" scheme   n     r   data     max|CG - ref|  CG_iters")
    rng = np.random.default_rng(0)
    for scheme in ["BE", "CN"]:
        step = be_step if scheme == "BE" else cn_step
        for n_ref in [10, 20]:
            u_rand = np.zeros((n_ref + 1, n_ref + 1))
            u_rand[1:-1, 1:-1] = rng.standard_normal((n_ref - 1, n_ref - 1))
            for r in [1.0, 10.0]:
                for name, u0 in [("IC-1", ic1(n_ref)), ("random", u_rand)]:
                    u_cg, it = step(u0, r, tol)
                    u_ref = dense_reference_step(u0, r, scheme)
                    lines.append(f" {scheme:>4} {n_ref:4d} {r:5.1f}  {name:7s}"
                                 f"  {max_err(u_cg, u_ref):.3e}      {it:4d}")

    # [4] warm start vs zero start (IC-2, T 까지 CG 총 반복 수)
    lines.append(f"\n[4] total CG iterations to T = {T}, IC-2, n = {n}, tol = 1e-8")
    lines.append(" scheme     r   zero_start  warm_start")
    for scheme in ["BE", "CN"]:
        for r in [0.5, 1.0, 10.0]:
            dt = r / (alpha * n**2)
            _, it_z = run_implicit(scheme, ic2(n), alpha, dt, T, 1e-8, warm=False)
            _, it_w = run_implicit(scheme, ic2(n), alpha, dt, T, 1e-8, warm=True)
            lines.append(f" {scheme:>4} {r:6.1f}  {it_z:9d}  {it_w:9d}")

    # [5] SPD 판단
    lines.append("\n[5] SPD check: B = I + sA, theory (eq. (3)) vs dense eigvalsh (reference)")
    lines.append("   n      s   theory_min  dense_min   theory_max  dense_max   kappa")
    for n_ref in [10, 20]:
        A = build_A_dense(n_ref)
        for s in [0.5, 1.0, 5.0, 10.0]:        # BE: s = r,  CN: s = r/2
            mu_min, mu_max = check_spd(s, n_ref)
            ev = np.linalg.eigvalsh(np.eye(A.shape[0]) + s * A)   # reference only
            lines.append(f" {n_ref:3d} {s:6.1f}  {mu_min:10.6f}  {ev.min():9.6f}"
                         f"  {mu_max:10.6f}  {ev.max():9.6f}  {mu_max / mu_min:7.2f}")
    for s in [-0.05, -0.2]:
        try:
            mu_min, _ = check_spd(s, n)
            lines.append(f" s = {s}: SPD (smallest eigenvalue {mu_min:.3f})")
        except ValueError as e:
            lines.append(f" s = {s}: rejected -> {e}")
    try:
        cg_solve(ic2(n), ic2(n), -0.2, tol=1e-8, check=False)   # 사전 판단 없이 반복 중 점검만
    except ValueError as e:
        lines.append(f" s = -0.2, check=False: rejected in the loop -> {e}")

    # [6] harness (F7): 같은 Δt 에서 세 방법
    dt = T / 800
    lines.append(f"\n[6] harness, IC-1, n = {n}, dt = {dt:g}, T = {T} (time = median of 3 runs)")
    lines.append(" method   err_PDE    err_semi   time_s    CG_iters")
    for name, (solver, use_cg) in METHODS.items():
        res = run_and_measure(solver, n, dt, T, alpha, use_cg=use_cg, repeats=3)
        lines.append(f" {name:>5}  {res['error_pde']:.3e}  {res['error_semi']:.3e}"
                     f"  {res['elapsed_time']:.4f}  {res['cg_iterations']:8d}")

    save_text("verify", "\n".join(lines))


if __name__ == "__main__":
    main()
