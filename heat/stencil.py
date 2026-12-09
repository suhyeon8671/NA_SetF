"""5점 스텐실: 행렬 A를 저장하지 않고 A·u 를 계산한다 (matrix-free)."""
import numpy as np


def apply_A(u):
    # Poisson 행렬 A (대각 4, 이웃 -1)를 곱한 결과. u는 경계 포함 (n+1)x(n+1), 경계는 0.
    Au = np.zeros_like(u)

    center = u[1:-1, 1:-1]
    left   = u[1:-1, :-2]
    right  = u[1:-1, 2:]
    below  = u[:-2, 1:-1]
    above  = u[2:, 1:-1]

    Au[1:-1, 1:-1] = 4 * center - (left + right + below + above)
    return Au


def apply_B(u, s):
    # B = I + sA.  BE는 s = r, CN은 s = r/2
    return u + s * apply_A(u)


def dot(a, b):
    # 경계값은 0이므로 배열 전체 내적 = 내부점 내적
    return float(np.sum(a * b))
