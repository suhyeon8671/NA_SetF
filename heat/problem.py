"""문제 설정: 격자, 초기조건(IC-1, IC-2), 정확해와 기준해.

배열은 경계를 포함한 (n+1)x(n+1) 크기이고 u[행=y, 열=x] 배치이다. 경계값은 항상 0이다.
"""
import numpy as np


# ── 1. 격자와 초기조건 ─────────────────────────────────────────
def grid(n):
    # 0부터 1까지 n+1개 점 (h = 1/n), 경계 포함
    return np.linspace(0, 1, n + 1)


def ic1(n):
    # IC-1: u0 = sin(pi x) sin(pi y). 경계는 정확히 0으로 둔다 (sin(pi)는 1e-16이 나오므로)
    x = grid(n)
    X, Y = np.meshgrid(x, x)
    u = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u[[0, -1], :] = 0.0
    u[:, [0, -1]] = 0.0
    return u


def ic2(n):
    # IC-2: [1/4, 3/4]^2 에서 1, 나머지 0 (사각형 테두리 위의 점은 1로 둠)
    x = grid(n)
    X, Y = np.meshgrid(x, x)
    inside = (X >= 0.25) & (X <= 0.75) & (Y >= 0.25) & (Y <= 0.75)
    return inside.astype(float)


# ── 2. IC-1의 정확해 ───────────────────────────────────────────
def exact_pde(n, alpha, T):
    # PDE 정확해: e^{-2 pi^2 alpha T} sin(pi x) sin(pi y)
    return np.exp(-2 * np.pi**2 * alpha * T) * ic1(n)


def exact_semidiscrete(n, alpha, T):
    # 반이산 정확해, 식 (4): U(T) = e^{-alpha lambda11 T / h^2} U(0)
    h = 1 / n
    lam11 = 4 - 4 * np.cos(np.pi * h)
    return np.exp(-alpha * lam11 * T / h**2) * ic1(n)


def max_err(u, v):
    # 최대노름 오차
    return float(np.max(np.abs(u - v)))


# ── 3. 사인 모드 전개로 계산하는 기준해 (reference) ──────────────
#   식 (3): A의 고유벡터는 v_kl(i, j) = sin(k pi x_i) sin(l pi y_j), 고유값 lambda_kl.
#   U0 = sum c_kl v_kl 로 전개하면
#     반이산 정확해:          U(t) = sum c_kl e^{-alpha lambda_kl t / h^2} v_kl
#     선형시스템을 정확히 푼 BE: U^m  = sum c_kl g_BE(lambda_kl)^m v_kl
#   IC-2처럼 모든 모드가 섞인 초기값의 기준해로 쓴다. numpy 행렬 곱만 쓴다.
def sine_matrix(n):
    # S[i-1, k-1] = sin(k pi x_i). S는 대칭이고 S @ S = (n/2) I
    idx = np.arange(1, n)
    return np.sin(np.pi * np.outer(idx, idx) / n)


def eigenvalues(n):
    # lam[l-1, k-1] = 4 - 2cos(k pi h) - 2cos(l pi h)   (행 = y 방향 l, 열 = x 방향 k)
    c = 2 - 2 * np.cos(np.arange(1, n) * np.pi / n)
    return c[:, None] + c[None, :]


def to_modes(u):
    # 경계 포함 배열 → 모드 계수 C
    n = u.shape[0] - 1
    S = sine_matrix(n)
    return (2 / n) ** 2 * (S @ u[1:-1, 1:-1] @ S)


def from_modes(C):
    # 모드 계수 C → 경계 포함 배열
    n = C.shape[0] + 1
    S = sine_matrix(n)
    out = np.zeros((n + 1, n + 1))
    out[1:-1, 1:-1] = S @ C @ S
    return out


def semidiscrete_solution(u0, alpha, t):
    # 임의의 초기값에 대한 반이산 정확해 (시간 오차 0, 공간 오차만 있음)
    n = u0.shape[0] - 1
    h = 1 / n
    return from_modes(to_modes(u0) * np.exp(-alpha * eigenvalues(n) * t / h**2))


def be_exact_solution(u0, r, num_steps):
    # 선형시스템을 정확히 푼 BE 해 (CG 오차만 따로 재기 위한 기준)
    n = u0.shape[0] - 1
    return from_modes(to_modes(u0) * (1 / (1 + r * eigenvalues(n))) ** num_steps)


def checkerboard(n):
    # 가장 높은 모드 v_{n-1,n-1} = (-1)^{i+j} sin(pi x_i) sin(pi y_j)
    s = np.sin((n - 1) * np.pi * grid(n))
    v = np.outer(s, s)
    v[[0, -1], :] = 0.0
    v[:, [0, -1]] = 0.0
    return v


def mode_coefficient(u, v):
    # u 안의 모드 v 계수 c = <u, v> / <v, v>  (고유벡터끼리 직교)
    return float(np.sum(u * v) / np.sum(v * v))
