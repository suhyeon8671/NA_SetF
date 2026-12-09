"""matrix-free 켤레기울기법(CG)과 SPD 판단. B = I + sA 꼴의 연립방정식 Bx = b 를 푼다."""
import numpy as np

from .stencil import apply_B, dot


# ── 1. SPD 판단 ───────────────────────────────────────────────
#   CG는 B가 SPD(대칭 양의 정부호)일 때만 수렴이 보장된다.
#   matrix-free라 고유값을 직접 구할 수 없으므로 세 단계로 판단한다.
#     (1) 이론 판정: 식 (3)으로 A의 고유값 범위를 알므로 B의 고유값 1 + s*lambda 의 최솟값을 계산
#     (2) 수치 점검: 무작위 벡터로 대칭성·양정치성 확인 (apply_A 구현 실수를 잡기 위함)
#     (3) 반복 중 점검: cg_solve 안에서 매 반복 p^T B p > 0 인지 확인
_spd_checked = {}   # 같은 (s, n)은 한 번만 검사해서 시간 측정에 영향이 없게 함


def check_spd(s, n, ntest=3, seed=0):
    key = (float(s), int(n))
    if key in _spd_checked:
        return _spd_checked[key]

    # (1) 이론 판정: B는 대칭이므로 "모든 고유값 > 0" 이면 SPD.
    #     1 + s*lambda 는 lambda의 일차함수라 최솟값은 양 끝 중 하나 (s의 부호에 따라 바뀜)
    h = 1 / n
    lam_min = 4 - 4 * np.cos(np.pi * h)
    lam_max = 4 + 4 * np.cos(np.pi * h)
    mu_min = float(min(1 + s * lam_min, 1 + s * lam_max))
    mu_max = float(max(1 + s * lam_min, 1 + s * lam_max))
    if mu_min <= 0.0:
        raise ValueError(f"B = I + sA is not SPD: smallest eigenvalue 1 + s*lambda = {mu_min:.3e} <= 0 (s = {s})")

    # (2) 수치 점검: 대칭성 y^T B x = x^T B y, 양정치성 x^T B x > 0 (필요조건 점검)
    rng = np.random.default_rng(seed)          # 난수 seed 고정
    for _ in range(ntest):
        x = np.zeros((n + 1, n + 1))
        y = np.zeros((n + 1, n + 1))
        x[1:-1, 1:-1] = rng.standard_normal((n - 1, n - 1))
        y[1:-1, 1:-1] = rng.standard_normal((n - 1, n - 1))
        Bx, By = apply_B(x, s), apply_B(y, s)

        scale = np.sqrt(dot(x, x) * dot(y, y)) * (1 + 8 * abs(s))   # ||B|| <= 1 + 8|s|
        if abs(dot(y, Bx) - dot(x, By)) > 1e-10 * scale:
            raise ValueError("B is not symmetric: y^T B x != x^T B y (check apply_A)")
        if dot(x, Bx) <= 0.0:
            raise ValueError("B is not positive definite: x^T B x <= 0 (check apply_A)")

    _spd_checked[key] = (mu_min, mu_max)
    return mu_min, mu_max


# ── 2. CG: Bx = b 풀기 ───────────────────────────────────────
def cg_solve(b, x0, s, tol=1e-8, maxiter=10_000, check=True):
    # 반환: (해 x, 반복 횟수).  멈춤 기준: ||b - Bx|| <= tol * ||b||
    # check=False 이면 사전 SPD 판단을 건너뛴다 (반복 중 점검만 남음, 테스트용)
    if check:
        check_spd(s, b.shape[0] - 1)

    # 1. 초기 추정값 (warm start에서는 이전 시간의 해 U^m)
    #    실수형 복사본으로 만든다. 정수 x0 를 그대로 복사하면 아래 x += alpha_k * p 에서 자료형 오류가 난다.
    b = np.asarray(b, dtype=float)
    x = np.array(x0, dtype=float)

    # 2. 초기 잔차 q0 = b - Bx0
    q = b - apply_B(x, s)
    qq = dot(q, q)

    bnorm = np.sqrt(dot(b, b))
    if bnorm == 0.0:
        return np.zeros_like(b), 0
    stop = (tol * bnorm) ** 2          # ||q|| <= tol * ||b|| 이면 종료

    # 3. 초기 탐색 방향 p0 = q0
    p = q.copy()
    iters = 0

    # 4. 반복 (반복 전에도 검사 → 0회 종료 가능)
    while qq > stop:
        if iters >= maxiter:
            raise RuntimeError(f"CG did not converge in {maxiter} iterations")

        Bp = apply_B(p, s)             # 반복당 행렬-벡터 곱 1번
        pBp = dot(p, Bp)
        # B가 SPD이면 p != 0 일 때 항상 p^T B p > 0. 0 이하이면 SPD가 아니므로 중단한다.
        if pBp <= 0.0:
            raise ValueError(f"B is not SPD: p^T B p = {pBp:.3e} <= 0 at iteration {iters}")
        alpha_k = qq / pBp             # 이동 거리
        x += alpha_k * p               # 해 갱신
        q -= alpha_k * Bp              # 잔차 갱신
        qq_new = dot(q, q)
        beta = qq_new / qq
        p = q + beta * p               # 새 탐색 방향
        qq = qq_new
        iters += 1

    # 5. 해와 반복 횟수 반환
    return x, iters
