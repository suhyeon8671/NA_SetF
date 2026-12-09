"""F18 (챌린지) 단열 벽 (Neumann 경계, ∂u/∂n = 0).  F19 Fisher 방정식에서도 쓴다.

격자: 셀 중심 격자. 셀 크기 h, 셀 중심 x_i = (i + ½)h, 배열 모양 (ny, nx), 경계값은 저장하지 않는다.
경계 처리: 벽 바깥에 고스트 셀을 두고 바로 안쪽 셀 값을 복사한다(반사).
  → 벽을 가로지르는 흐름 = (안쪽 − 고스트)/h = 0, 즉 단열.
그러면 A_N U = Σ_(이웃 셀) (U_ij − U_이웃) 이 되고 (벽 쪽 이웃은 빠짐)
  - A_N 은 대칭, 양의 준정부호, 상수 벡터 1 이 영공간:  1ᵀ A_N = 0
  - 그래서 Σ_ij (A_N U)_ij = 0  →  어떤 θ-method든 전체 열 Σ U_ij h² 가 보존된다.
  - I + s A_N 의 고유값은 1 이상이라 SPD → CG를 그대로 쓸 수 있다.
고유벡터: cos(kπ x_i) cos(ℓπ y_j), 고유값 (2 − 2cos kπh) + (2 − 2cos ℓπh)  (Dirichlet의 sin 대신 cos)
"""
import numpy as np

from .cg_general import cg_operator


def cell_centers(n):
    # 단위 구간을 셀 n개로 나눈 셀 중심 (i + ½)h
    return (np.arange(n) + 0.5) / n


def apply_AN(u):
    # 고스트 셀 = 경계 셀 값 (np.pad 의 "edge") → 벽에서 법선 미분 0
    p = np.pad(u, 1, mode="edge")
    return 4 * u - p[:-2, 1:-1] - p[2:, 1:-1] - p[1:-1, :-2] - p[1:-1, 2:]


def total_heat(u, h):
    # 전체 열량 Σ u_ij h²  (셀 하나의 넓이 h²)
    return float(np.sum(u)) * h * h


def ftcs_step_N(u, r):
    return u - r * apply_AN(u)


def be_step_N(u, r, tol=1e-10, warm=True):
    # (I + r A_N) U^{m+1} = U^m
    x0 = u if warm else np.zeros_like(u)
    return cg_operator(lambda v: v + r * apply_AN(v), u, x0, tol)


def cn_step_N(u, r, tol=1e-10, warm=True):
    # (I + r/2 A_N) U^{m+1} = (I − r/2 A_N) U^m
    b = u - 0.5 * r * apply_AN(u)
    x0 = u if warm else np.zeros_like(u)
    return cg_operator(lambda v: v + 0.5 * r * apply_AN(v), b, x0, tol)
