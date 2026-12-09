"""F20 (챌린지) 위치마다 다른 확산계수:  u_t = ∇·(α(x, y) ∇u),  경계 u = 0.

공간 이산화 (보존형 5점 스텐실)
  셀 경계(face) 중점에서 α를 계산해 흐름(flux)을 만든다.
    (A_α U)_ij = α_{i+½,j}(U_ij − U_{i+1,j}) + α_{i−½,j}(U_ij − U_{i−1,j})
               + α_{i,j+½}(U_ij − U_{i,j+1}) + α_{i,j−½}(U_ij − U_{i,j−1})
  반이산 시스템: dU/dt = −(1/h²) A_α U.   α ≡ 1 이면 A_α = A (기존 apply_A)와 같다.
  - 한 face의 계수를 양쪽 점이 함께 쓰므로 A_α는 대칭이고, 대각 우세라서 SPD다.
  - n이 짝수이고 점프가 x = 1/2 에 있으면 face 중점 (i+½)h 는 점프 위에 오지 않아서
    α를 평균 낼 필요 없이 그대로 계산하면 된다.

배열은 기존 코드와 같이 경계 포함 (n+1)x(n+1), u[행=y, 열=x].
"""
import numpy as np

from .cg_general import cg_operator


# ── 1. face 계수 ───────────────────────────────────────────────
def face_coefficients(alpha_fn, n):
    # ax[j, i] = α((i+½)h, j h)  : x 방향 face (점 i 와 i+1 사이), 모양 (n+1, n)
    # ay[j, i] = α(i h, (j+½)h)  : y 방향 face (점 j 와 j+1 사이), 모양 (n, n+1)
    h = 1 / n
    x_node = np.arange(n + 1) * h
    x_face = (np.arange(n) + 0.5) * h
    Xf, Yn = np.meshgrid(x_face, x_node)
    Xn, Yf = np.meshgrid(x_node, x_face)
    return alpha_fn(Xf, Yn), alpha_fn(Xn, Yf)


def apply_A_var(u, ax, ay):
    # A_α u (경계 포함 배열, 경계는 0으로 둔다)
    Fx = ax * (u[:, 1:] - u[:, :-1])          # x 방향 흐름, 모양 (n+1, n)
    Fy = ay * (u[1:, :] - u[:-1, :])          # y 방향 흐름, 모양 (n, n+1)
    Au = np.zeros(u.shape)                     # 실수형 (α 가 소수이면 정수 u 에서 값이 잘리지 않게)
    Au[1:-1, 1:-1] = -(Fx[1:-1, 1:] - Fx[1:-1, :-1]) - (Fy[1:, 1:-1] - Fy[:-1, 1:-1])
    return Au


# ── 2. 시간 적분 ───────────────────────────────────────────────
def ftcs_step_var(u, rho, ax, ay):
    # U^{m+1} = (I − ρ A_α) U^m,   ρ = Δt / h²  (α는 A_α 안에 들어 있음)
    return u - rho * apply_A_var(u, ax, ay)


def be_step_var(u, rho, ax, ay, tol=1e-10, warm=True):
    # (I + ρ A_α) U^{m+1} = U^m 를 CG로 푼다 (I + ρA_α 는 SPD)
    x0 = u if warm else np.zeros_like(u)
    return cg_operator(lambda v: v + rho * apply_A_var(v, ax, ay), u, x0, tol)


# ── 3. 가장 큰 고유값 (안정성 한계를 정함) ───────────────────────
def gershgorin_bound(ax, ay):
    # Gershgorin: λ_max ≤ max_ij 2·(네 face 계수의 합)  ≤ 8 α_max
    s = ax[1:-1, 1:] + ax[1:-1, :-1] + ay[1:, 1:-1] + ay[:-1, 1:-1]
    return float(2 * s.max())


def power_iteration(ax, ay, iters=4000, seed=0):
    # 직접 짠 거듭제곱법: λ_max(A_α) 와 그 고유벡터 (내부점만 무작위 시작)
    n = ax.shape[1]
    rng = np.random.default_rng(seed)
    v = np.zeros((n + 1, n + 1))
    v[1:-1, 1:-1] = rng.standard_normal((n - 1, n - 1))
    v /= np.linalg.norm(v)
    lam = 0.0
    for _ in range(iters):
        w = apply_A_var(v, ax, ay)
        lam = float(np.sum(v * w))             # Rayleigh 몫
        v = w / np.linalg.norm(w)
    return lam, v
