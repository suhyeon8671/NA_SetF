"""임의의 SPD 연산자용 matrix-free CG (Part IV 챌린지 F18·F19·F20에서 사용).

heat/cg.py 의 cg_solve 는 B = I + sA (Dirichlet 5점 스텐실) 전용이다.
챌린지에서는 단열 경계(F18·F19)나 위치마다 다른 확산계수(F20) 때문에 행렬이 달라지므로,
같은 CG 알고리즘을 "행렬-벡터 곱 함수(matvec)"를 받는 형태로 일반화했다.
  - 멈춤 기준, 반복 중 SPD 점검(p^T B p > 0), 반환값 (x, 반복 횟수)은 cg_solve 와 같다.
  - 배열 모양은 상관없다(2D 배열 그대로). 내적은 전체 원소의 합으로 계산한다.
"""
import numpy as np


def dot(a, b):
    return float(np.sum(a * b))


def check_spd_operator(matvec, shape, ntest=3, seed=0):
    # 무작위 벡터로 대칭성 y^T B x = x^T B y 와 양정치성 x^T B x > 0 을 확인한다 (구현 실수 점검용).
    rng = np.random.default_rng(seed)
    for _ in range(ntest):
        x = rng.standard_normal(shape)
        y = rng.standard_normal(shape)
        Bx, By = matvec(x), matvec(y)
        scale = np.sqrt(dot(Bx, Bx) * dot(y, y)) + np.sqrt(dot(By, By) * dot(x, x))
        if abs(dot(y, Bx) - dot(x, By)) > 1e-10 * scale:
            raise ValueError("operator is not symmetric: y^T B x != x^T B y")
        if dot(x, Bx) <= 0.0:
            raise ValueError("operator is not positive definite: x^T B x <= 0")


def cg_operator(matvec, b, x0, tol=1e-8, maxiter=10_000):
    # Bx = b 를 푼다. matvec(x) = Bx.  멈춤 기준: ||b - Bx|| <= tol * ||b||
    b = np.asarray(b, dtype=float)
    x = np.array(x0, dtype=float)          # 실수형 복사본 (정수 x0 이면 x += a*p 에서 자료형 오류)
    q = b - matvec(x)                      # 초기 잔차
    qq = dot(q, q)
    bnorm = np.sqrt(dot(b, b))
    if bnorm == 0.0:
        return np.zeros_like(b), 0
    stop = (tol * bnorm) ** 2
    p = q.copy()
    iters = 0
    while qq > stop:
        if iters >= maxiter:
            raise RuntimeError(f"CG did not converge in {maxiter} iterations")
        Bp = matvec(p)
        pBp = dot(p, Bp)
        if pBp <= 0.0:                     # SPD가 아니면 중단 (반복 중 점검)
            raise ValueError(f"operator is not SPD: p^T B p = {pBp:.3e} <= 0 at iteration {iters}")
        a = qq / pBp
        x += a * p
        q -= a * Bp
        qq_new = dot(q, q)
        p = q + (qq_new / qq) * p
        qq = qq_new
        iters += 1
    return x, iters
