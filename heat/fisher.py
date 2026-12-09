"""F19 (챌린지) Fisher 반응–확산 방정식  u_t = Δu + u(1 − u)  를 IMEX로 푼다.

IMEX (implicit–explicit) Euler:
  확산은 암시적(강성이라 큰 Δt에서도 안정), 반응은 명시적(비선형이라 뉴턴법이 필요 없음).
    (I + ρ A_N) U^{m+1} = U^m + Δt · U^m (1 − U^m),   ρ = Δt / h²
  왼쪽 행렬은 열방정식 BE와 같은 꼴이라 CG를 그대로 쓴다 (매 스텝 선형 연립방정식 하나).

영역과 경계
  단위 정사각형은 진행파가 달리기에 너무 좁다 (파면 두께가 O(1)). 그래서 긴 띠 [0, L] × [0, W]를 쓰고,
  벽은 모두 단열(Neumann, F18의 셀 중심 격자)로 둔다. 초기값이 y에 무관하면 파면은 평평하게 x 방향으로 간다.
"""
import numpy as np

from .neumann import apply_AN
from .cg_general import cg_operator


def imex_step(u, dt, h, tol=1e-10, clip=True):
    rho = dt / h**2
    b = u + dt * u * (1 - u)                       # 반응은 명시적
    u_new, it = cg_operator(lambda v: v + rho * apply_AN(v), b, u, tol)   # 확산은 암시적, warm start
    if clip:
        # 연립방정식을 정확히 풀면 (I + ρA_N)^{-1} 의 원소가 모두 0 이상(M-행렬)이고 b >= 0 이라 해도 0 이상이다.
        # 음수는 CG 허용오차에서 생긴 잡음뿐이다. 그런데 u = 0 은 불안정한 평형점(성장률 1)이고
        # u < 0 이면 −u² 항 때문에 유한 시간에 −∞로 폭발하므로, 이 잡음 음수를 0으로 자른다.
        np.maximum(u_new, 0.0, out=u_new)
    return u_new, it


def front_position(u, h, level=0.5):
    # 각 행에서 u 가 level 을 처음 지나는 x 를 선형 보간으로 찾고 행 평균을 낸다
    x = (np.arange(u.shape[1]) + 0.5) * h
    pos = []
    for row in u:
        i = np.argmax(row < level)                 # 처음으로 level 아래가 되는 셀
        if i == 0:
            return np.nan
        pos.append(x[i - 1] + (row[i - 1] - level) / (row[i - 1] - row[i]) * h)
    return float(np.mean(pos))


def discrete_speed(dt, h, lam=np.linspace(0.3, 1.8, 30001)):
    # 이 IMEX + 5점 스텐실 스킴이 갖는 선형 확산 속도 (pulled front 이론의 이산판):
    #   u ~ e^{−λx} 꼴 꼬리에서 한 스텝 배율 (1 + Δt) / (1 − Δt κ(λ)),  κ(λ) = (4/h²) sinh²(λh/2)
    #   성장률 σ(λ) = ln(배율)/Δt,  속도 c* = min_λ σ(λ)/λ.   (Δt, h → 0 이면 κ = λ², c* = 2)
    kappa = 4 / h**2 * np.sinh(lam * h / 2) ** 2
    ok = 1 - dt * kappa > 0
    sigma = np.log((1 + dt) / (1 - dt * kappa[ok])) / dt
    c = sigma / lam[ok]
    k = np.argmin(c)
    return float(c[k]), float(lam[ok][k])


# ── 직접 풀이 (CG 대신): y 방향 cos 변환 + x 방향 Thomas ──────────────────
#   CG는 오차가 '절대' 크기(≈ tol·||b||)로 퍼진다. 파면 앞쪽의 아주 작은 꼬리(지수적으로 작은 값)보다 이 잡음이
#   훨씬 커서, u = 0 이 불안정(성장률 1)한 Fisher 방정식에서는 잡음이 e^t 로 자라 가짜 점화가 생긴다.
#   여기서는 연립방정식을 정확히 푼다:
#     (1) y 방향: 단열 벽의 고유벡터 cos(ℓπ(j+½)/ny) 로 변환 (직교 행렬 곱)
#     (2) 모드 ℓ 마다 x 방향 삼중대각 (1 + ρμ_ℓ) I + ρ A_x  를 Thomas 로 푼다
#   A_x 쪽은 M-행렬이라 Thomas 의 소거·대입이 모두 '양수의 합'이 되어 뺄셈 상쇄가 없다 →
#   작은 값도 상대 정확도로 계산되고 0 이상이 유지된다.
def cos_matrix(ny):
    # 열 ℓ = 단열 벽 고유벡터, 정규직교
    j = np.arange(ny)
    C = np.cos(np.pi * np.outer(j + 0.5, np.arange(ny)) / ny)
    C[:, 0] *= np.sqrt(1 / ny)
    C[:, 1:] *= np.sqrt(2 / ny)
    return C


def direct_factor(nx, ny, rho):
    # 모드별 삼중대각 소거 계수 (run 한 번에 한 번만 계산)
    mu = 2 - 2 * np.cos(np.pi * np.arange(ny) / ny)              # y 방향 고유값
    diag = np.empty((nx, ny))
    diag[:] = 1 + rho * (2 + mu)                                    # 안쪽 셀
    diag[0] = diag[-1] = 1 + rho * (1 + mu)                         # 단열 벽 옆 셀 (이웃 하나)
    off = -rho
    cp = np.empty((nx, ny))
    inv = np.empty((nx, ny))
    inv[0] = 1 / diag[0]
    cp[0] = off * inv[0]
    for i in range(1, nx):
        inv[i] = 1 / (diag[i] - off * cp[i - 1])
        cp[i] = off * inv[i]
    return cos_matrix(ny), off, cp, inv


def direct_solve(fac, b):
    # (I + ρA_N) u = b,  b 모양 (ny, nx)
    C, off, cp, inv = fac
    d = (C.T @ b).T                                  # (nx, ny): y 방향 모드 계수
    y = np.empty_like(d)
    y[0] = d[0] * inv[0]
    for i in range(1, d.shape[0]):
        y[i] = (d[i] - off * y[i - 1]) * inv[i]
    x = np.empty_like(d)
    x[-1] = y[-1]
    for i in range(d.shape[0] - 2, -1, -1):
        x[i] = y[i] - cp[i] * x[i + 1]
    return C @ x.T


def imex_step_direct(u, dt, fac):
    b = u + dt * u * (1 - u)
    return direct_solve(fac, b)
