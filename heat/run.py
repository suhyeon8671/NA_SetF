"""시각 T까지 실행하는 함수와 검증 harness (F7).

run_and_measure 는 어떤 방법이든 T까지 실행하고
  (i) PDE 정확해, (ii) 반이산 정확해 (4) 에 대한 최대노름 오차,
  실행 시간(여러 번 실행하면 중앙값), implicit 방법의 CG 총 반복 횟수를 돌려준다.
"""
import time

import numpy as np

from .problem import ic1, exact_pde, exact_semidiscrete
from .steppers import ftcs_step, be_step, cn_step, rannacher_start


# ── 1. 시각 T까지 반복 ───────────────────────────────────────
def _num_steps(dt, T):
    # 스텝 수 T/dt. T = 0 이면 0 스텝 (아무것도 하지 않음)
    if dt <= 0 or T < 0:
        raise ValueError("dt는 양수, T는 0 이상이어야 합니다.")
    num_steps = int(round(T / dt))
    if abs(num_steps * dt - T) > 1e-12:
        raise ValueError("T/dt 가 정수가 아님")
    return num_steps


def run_ftcs(u0, alpha, dt, T):
    # 안정 조건(r <= 1/4)을 일부러 어기는 실험도 하므로 r이 커도 에러를 내지 않는다.
    n = u0.shape[0] - 1
    h = 1 / n
    r = alpha * dt / h**2
    # 실수형 복사본으로 시작한다. 정수 배열을 그대로 쓰면 ftcs_step 의 결과(예: 0.36)가 정수로 잘려 0이 된다.
    u = np.array(u0, dtype=float)
    for _ in range(_num_steps(dt, T)):
        u = ftcs_step(u, r)
    return u


def run_implicit(scheme, u0, alpha, dt, T, tol=1e-10, rannacher=False, warm=True):
    # scheme: "BE" 또는 "CN".  반환: 시각 T의 해, CG 총 반복 횟수
    if scheme not in ("BE", "CN"):
        # 오타("Cn", "BE " 등)가 조용히 CN으로 실행되지 않도록 바로 멈춘다
        raise ValueError(f'scheme은 "BE" 또는 "CN"이어야 합니다 (받은 값: {scheme!r}).')
    # 실수형 복사본으로 시작한다. 정수 배열이면 warm start(x0 = u)에서 CG의 x += a*p 가 자료형 오류로 멈춘다.
    u0 = np.array(u0, dtype=float)
    n = u0.shape[0] - 1
    h = 1 / n
    r = alpha * dt / h**2
    num_steps = _num_steps(dt, T)

    if num_steps == 0:
        # T = 0: 시간이 흐르지 않았으므로 초기값 그대로, CG 반복 0번 (Rannacher 시작도 하지 않음)
        return u0, 0

    u = u0
    total_iters = 0
    first = 0

    if rannacher and scheme == "CN":
        u, it = rannacher_start(u, r, tol, warm)
        total_iters += it
        first = 1

    step = be_step if scheme == "BE" else cn_step
    for _ in range(first, num_steps):
        u, it = step(u, r, tol, warm)
        total_iters += it

    return u, total_iters


# ── 2. harness 에 넘기는 방법들 (IC-1, 정확해를 아는 검증용) ──────
def ftcs(n, dt, T, alpha):
    return run_ftcs(ic1(n), alpha, dt, T)


def backward_euler(n, dt, T, alpha, tol=1e-10):
    return run_implicit("BE", ic1(n), alpha, dt, T, tol)


def crank_nicolson(n, dt, T, alpha, tol=1e-10):
    return run_implicit("CN", ic1(n), alpha, dt, T, tol)


METHODS = {"FTCS": (ftcs, False), "BE": (backward_euler, True), "CN": (crank_nicolson, True)}


# ── 3. 검증 harness ──────────────────────────────────────────
def run_and_measure(solver, n, dt, T, alpha=1.0, use_cg=False, repeats=1, **solver_kwargs):
    """전달받은 함수를 T까지 실행하고 오차, 시간, CG 횟수를 반환.

    repeats: 같은 계산을 여러 번 실행해 시간의 중앙값을 쓴다 (F8: 3회 중앙값).
    solver_kwargs: tol 같은 추가 입력을 solver에 그대로 넘긴다.
    """
    if n < 2 or dt <= 0 or T <= 0 or alpha <= 0:
        raise ValueError("n은 2 이상, dt·T·alpha는 양수여야 합니다.")
    # repeats는 1 이상의 정수여야 한다 (0이면 한 번도 실행하지 않아 결과가 없고, bool·실수는 실수로 보고 막는다)
    if isinstance(repeats, bool) or not isinstance(repeats, (int, np.integer)) or repeats < 1:
        raise ValueError(f"repeats는 1 이상의 정수여야 합니다 (받은 값: {repeats!r}).")

    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        output = solver(n=n, dt=dt, T=T, alpha=alpha, **solver_kwargs)
        times.append(time.perf_counter() - start)

    # FTCS는 온도 배열, BE·CN은 (온도 배열, CG 횟수)를 반환
    if use_cg:
        u_num, cg_iterations = output
    else:
        u_num, cg_iterations = output, 0
    u_num = np.asarray(u_num, dtype=float)

    # 경계를 포함한 배열이면 내부만 비교
    if u_num.shape == (n + 1, n + 1):
        u_num = u_num[1:-1, 1:-1]
    elif u_num.shape != (n - 1, n - 1):
        raise ValueError(f"온도 배열의 크기 {u_num.shape}가 n={n}과 맞지 않습니다.")

    u_pde = exact_pde(n, alpha, T)[1:-1, 1:-1]
    u_semi = exact_semidiscrete(n, alpha, T)[1:-1, 1:-1]

    return {
        "u_num": u_num,
        "n": n,
        "dt": dt,
        "T": T,
        "alpha": alpha,
        "error_pde": float(np.max(np.abs(u_num - u_pde))),
        "error_semi": float(np.max(np.abs(u_num - u_semi))),
        "elapsed_time": float(np.median(times)),
        "times": times,
        "cg_iterations": int(cg_iterations),
    }
