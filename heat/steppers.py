"""시간 적분 한 스텝: FTCS 식 (5), backward Euler 식 (6), Crank–Nicolson 식 (7).

r = alpha * dt / h^2.  BE·CN은 (I + sA) u_new = b 를 CG로 풀고 (새 배열, CG 반복 횟수)를 돌려준다.
"""
import numpy as np

from .stencil import apply_A
from .cg import cg_solve


def ftcs_step(u, r):
    # U^{m+1} = (I - rA) U^m. 경계는 계속 0으로 두고 내부 점만 갱신한다.
    u = np.asarray(u, dtype=float)     # 정수 배열이면 결과 배열도 정수가 되어 0.36 같은 값이 0으로 잘린다
    u_next = np.zeros_like(u)

    center = u[1:-1, 1:-1]
    left   = u[1:-1, :-2]
    right  = u[1:-1, 2:]
    below  = u[:-2, 1:-1]
    above  = u[2:, 1:-1]

    u_next[1:-1, 1:-1] = (
        (1 - 4*r) * center
        + r * (left + right + below + above)
    )
    return u_next


def be_step(u, r, tol, warm=True):
    # (I + rA) u_new = u   →  B = I + sA 에서 s = r, 오른쪽 b = u
    # warm start: CG 시작값 x0 = u (이전 시각의 해), warm=False 이면 0에서 시작
    x0 = u if warm else np.zeros_like(u)
    return cg_solve(b=u, x0=x0, s=r, tol=tol)


def cn_step(u, r, tol, warm=True):
    # (I + r/2 A) u_new = (I - r/2 A) u  →  s = r/2, b = u - (r/2) A u
    b = u - 0.5 * r * apply_A(u)
    x0 = u if warm else np.zeros_like(u)
    return cg_solve(b=b, x0=x0, s=0.5 * r, tol=tol)


def rannacher_start(u, r, tol, warm=True):
    # Rannacher start-up: 첫 Δt 를 BE(Δt/2) 두 번으로 대신한다 (고주파 모드 감쇠)
    u, it1 = be_step(u, r / 2, tol, warm)
    u, it2 = be_step(u, r / 2, tol, warm)
    return u, it1 + it2
