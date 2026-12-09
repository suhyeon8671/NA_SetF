"""F17 (챌린지) ADI: Peaceman–Rachford 교대 방향 암시적 방법.

A = A_x + A_y  (A_x: x 방향 2차 차분 [−1, 2, −1], A_y: y 방향).  r = αΔt/h².
  반 스텝 1 (x 암시적):  (I + r/2 A_x) U* = (I − r/2 A_y) U^m
  반 스텝 2 (y 암시적):  (I + r/2 A_y) U^{m+1} = (I − r/2 A_x) U*
- 한 반 스텝은 길이 n−1 인 삼중대각 연립방정식을 (n−1)개 푸는 것 → 직접 짠 Thomas 알고리즘.
  모든 행(또는 열)을 numpy로 한꺼번에 풀어서 반복문은 길이 방향 (n−1)번뿐이다.
- 비용: 한 스텝 O(n²), CG처럼 반복 횟수가 데이터나 r에 따라 늘지 않는다.
- 증폭인자: 모드 (k, ℓ)에 대해 g = g1(μ_k) g1(μ_ℓ),  g1(μ) = (1 − rμ/2)/(1 + rμ/2),  μ_k = 2 − 2cos kπh.
  |g1| ≤ 1 이라 무조건 안정, A_x 와 A_y 가 교환 가능해서 2차 정확도.

배열은 기존 코드와 같이 경계 포함 (n+1)x(n+1), u[행=y, 열=x], 경계값 0.
"""
import numpy as np

from .problem import ic1


# ── 1. Thomas 알고리즘 (상수 계수 삼중대각, 여러 오른쪽 변을 한꺼번에) ──────────
def thomas_factor(m, c):
    # (I + cT) x = d 의 소거 계수.  T = tridiag(−1, 2, −1), 크기 m.
    # 행렬이 스텝마다 같으므로 run 한 번에 한 번만 계산한다 (Section 4 힌트).
    diag, off = 1 + 2 * c, -c
    cp = np.zeros(m)            # 수정된 위 대각 c'_i
    inv = np.zeros(m)           # 1 / (수정된 대각)
    inv[0] = 1 / diag
    cp[0] = off * inv[0]
    for i in range(1, m):
        inv[i] = 1 / (diag - off * cp[i - 1])
        cp[i] = off * inv[i]
    return off, cp, inv


def thomas_solve(fac, d):
    # d 의 첫 번째 축 방향으로 푼다. d 모양 (m, k): k개의 연립방정식을 동시에.
    off, cp, inv = fac
    d = np.asarray(d, dtype=float)     # 정수 d 이면 y, x 가 정수가 되어 값이 잘린다
    m = d.shape[0]
    y = np.empty_like(d)
    y[0] = d[0] * inv[0]
    for i in range(1, m):                       # 전진 소거
        y[i] = (d[i] - off * y[i - 1]) * inv[i]
    x = np.empty_like(d)
    x[-1] = y[-1]
    for i in range(m - 2, -1, -1):              # 후진 대입
        x[i] = y[i] - cp[i] * x[i + 1]
    return x


# ── 2. 한 방향 2차 차분 ─────────────────────────────────────────
def apply_Ax(v):
    # 내부 배열 v (m×m, 행 = y, 열 = x) 에 A_x 적용. 경계(0)는 패딩으로 처리
    p = np.pad(v, ((0, 0), (1, 1)))
    return 2 * v - p[:, :-2] - p[:, 2:]


def apply_Ay(v):
    p = np.pad(v, ((1, 1), (0, 0)))
    return 2 * v - p[:-2, :] - p[2:, :]


# ── 3. ADI 한 스텝과 T까지 실행 ─────────────────────────────────
def adi_step(u, r, fac):
    v = u[1:-1, 1:-1]
    # 반 스텝 1: x 방향 암시적. x는 열 방향이라 전치해서 첫 축으로 만든 뒤 푼다.
    rhs = v - 0.5 * r * apply_Ay(v)
    v_star = thomas_solve(fac, rhs.T).T
    # 반 스텝 2: y 방향 암시적 (y는 행 = 첫 축)
    rhs = v_star - 0.5 * r * apply_Ax(v_star)
    v_new = thomas_solve(fac, rhs)
    out = np.zeros(u.shape)                     # 실수형 (정수 입력이어도 잘리지 않게)
    out[1:-1, 1:-1] = v_new
    return out


def run_adi(u0, alpha, dt, T):
    n = u0.shape[0] - 1
    r = alpha * dt * n**2
    num_steps = int(round(T / dt))
    if abs(num_steps * dt - T) > 1e-12:
        raise ValueError("T/dt 가 정수가 아님")
    fac = thomas_factor(n - 1, 0.5 * r)          # 한 번만 계산
    u = np.array(u0, dtype=float)                # 실수형 복사본
    for _ in range(num_steps):
        u = adi_step(u, r, fac)
    return u


def adi(n, dt, T, alpha):
    # F7 harness(run_and_measure)에 넘기는 형태 (IC-1, use_cg=False)
    return run_adi(ic1(n), alpha, dt, T)


def adi_factor(n, r, k=1, l=1):
    # 모드 (k, l)의 ADI 증폭인자 (검증용)
    h = 1 / n
    g1 = lambda mu: (1 - 0.5 * r * mu) / (1 + 0.5 * r * mu)
    return g1(2 - 2 * np.cos(k * np.pi * h)) * g1(2 - 2 * np.cos(l * np.pi * h))
