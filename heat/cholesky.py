"""F16 (챌린지) 한 번만 분해: I + sA 의 밴드 Cholesky (밴드폭 n−1).

M = I + sA (BE는 s = r, CN은 s = r/2) 를 내부점 자연 순서(행 = y 블록, 블록 안 = x)로 쓰면
블록 삼중대각 행렬이다:  대각 블록 D = (1 + 4s)I − s(x 방향 이웃),  비대각 블록 −sI  (크기 m = n−1).
밴드폭이 m 이라 Cholesky 인자 L 도 밴드 안(p−m ≤ q ≤ p)에만 값이 있고, 이것을 m×m 블록 단위로 계산한다.
  S_1 = D,                     L_11 = chol(S_1)
  L_{j+1,j} = −s L_jj^{−T}       (M_{j+1,j} = −sI 에서)        ← 위삼각 블록 = 밴드의 바깥쪽 대각선들
  S_{j+1} = D − L_{j+1,j} L_{j+1,j}ᵀ = D − s² S_j^{−1},   L_{j+1,j+1} = chol(S_{j+1})
비용: 블록 m개 × (m×m Cholesky + 역행렬 + 곱) = O(m⁴) = O(n⁴), 한 run에 한 번.
풀이: 전진·후진 대입을 블록 단위로 하면 블록마다 m×m 행렬-벡터 곱 2번 → 한 스텝 O(n³).
  삼각 대입을 블록 안에서 한 줄씩 하면 파이썬 반복문이 n² 번이 되므로, 분해할 때 L_jj^{−1} 을 한 번 미리
  계산해 두고 스텝마다는 행렬-벡터 곱만 한다 (복잡도는 같고, 반복문은 n 번).
모든 계산은 직접 짠 코드다 (numpy.linalg 의 분해·풀이 함수는 쓰지 않음).
"""
import numpy as np

from .stencil import apply_A


def dense_cholesky(S):
    # 대칭 양정치 행렬 S = L Lᵀ (열 단위, 벡터화). 양정치가 아니면 멈춘다 (SPD 점검 겸용).
    S = np.asarray(S, dtype=float)     # 정수 행렬이면 L 도 정수가 되어 제곱근·나눗셈 결과가 잘린다
    m = S.shape[0]
    L = np.zeros_like(S)
    for k in range(m):
        d = S[k, k] - np.dot(L[k, :k], L[k, :k])
        if d <= 0.0:
            raise ValueError(f"matrix is not SPD (pivot {d:.3e} at column {k})")
        L[k, k] = np.sqrt(d)
        L[k + 1:, k] = (S[k + 1:, k] - L[k + 1:, :k] @ L[k, :k]) / L[k, k]
    return L


def lower_inverse(L):
    # 아래삼각 L 의 역행렬 (전진 대입을 단위행렬의 모든 열에 한꺼번에)
    L = np.asarray(L, dtype=float)     # 정수 행렬이면 역행렬 원소(1/2 등)가 잘린다
    m = L.shape[0]
    X = np.zeros_like(L)
    for i in range(m):
        rhs = -L[i, :i] @ X[:i, :]
        rhs[i] += 1.0
        X[i, :] = rhs / L[i, i]
    return X


def band_cholesky(n, s, keep_L=False):
    # M = I + sA 의 블록-밴드 Cholesky. 반환: 블록 대각 인자의 역행렬 목록 Linv[j] = L_jj^{−1}
    # keep_L=True 이면 검증용으로 블록 대각 인자 L_jj 도 함께 돌려준다
    m = n - 1
    Ldiag = np.empty((m, m, m)) if keep_L else None
    D = (1 + 4 * s) * np.eye(m) - s * (np.eye(m, k=1) + np.eye(m, k=-1))
    Linv = np.empty((m, m, m))
    S = D.copy()
    for j in range(m):
        Ljj = dense_cholesky(S)
        Linv[j] = lower_inverse(Ljj)
        if keep_L:
            Ldiag[j] = Ljj
        if j < m - 1:
            # S_{j+1} = D − s² (L_jj L_jjᵀ)^{−1} = D − s² Linvᵀ Linv
            S = D - s**2 * (Linv[j].T @ Linv[j])
    return (Linv, Ldiag) if keep_L else Linv


def band_solve(Linv, s, b):
    # (I + sA) x = b.  b 는 경계 포함 (n+1)x(n+1) 배열, 행 j 가 y 블록
    m = Linv.shape[0]
    rhs = np.asarray(b[1:-1, 1:-1], dtype=float)   # 정수 b 이면 중간 배열 y, x 가 정수가 되어 값이 잘린다
    y = np.empty_like(rhs)
    y[0] = Linv[0] @ rhs[0]
    for j in range(1, m):                         # 전진: L y = b,  L_{j,j−1} = −s Linv[j−1]ᵀ
        y[j] = Linv[j] @ (rhs[j] + s * (Linv[j - 1].T @ y[j - 1]))
    x = np.empty_like(rhs)
    x[-1] = Linv[-1].T @ y[-1]
    for j in range(m - 2, -1, -1):                # 후진: Lᵀ x = y,  L_{j+1,j}ᵀ = −s Linv[j]
        x[j] = Linv[j].T @ (y[j] + s * (Linv[j] @ x[j + 1]))
    out = np.zeros(b.shape)                       # 실수형 (정수 입력이어도 잘리지 않게)
    out[1:-1, 1:-1] = x
    return out


def run_cholesky(scheme, u0, alpha, dt, T):
    # BE 또는 CN 을 T까지. 분해는 run 한 번에 한 번만 (Section 1.5, 힌트)
    n = u0.shape[0] - 1
    r = alpha * dt * n**2
    num_steps = int(round(T / dt))
    if abs(num_steps * dt - T) > 1e-12:
        raise ValueError("T/dt 가 정수가 아님")
    s = r if scheme == "BE" else 0.5 * r
    Linv = band_cholesky(n, s)
    u = np.array(u0, dtype=float)                 # 실수형 복사본
    for _ in range(num_steps):
        b = u if scheme == "BE" else u - 0.5 * r * apply_A(u)
        u = band_solve(Linv, s, b)
    return u
