# Part IV 챌린지 (F16–F20)

기존 저장소(`heat/`, `experiments/`)에 챌린지용 파일을 추가했다. 리뷰를 반영해 기존 파일도 일부 고쳤다.
- `heat/run.py`에 입력 검사, `heat/run.py`·`heat/steppers.py`·`heat/cg.py`에 실수형 변환 (정수 배열도 값이 잘리지 않게).
- `experiments/output.py`: 결과를 `results/graph/`, `results/figure/`, `results/excel/`로 나눠 저장.
- F10·F11 그림 모양 (순수 공간 오차 선, (a)·(b) 분리)과 보고서 그림 1·5를 다시 만드는 `f05_ftcs_stable.py`, `f12_work_precision_f16.py` 추가 (README 참고).

어느 것도 실수 입력의 계산 결과는 바꾸지 않는다.

## 실행

```bash
python run_challenge.py                       # 다섯 개 전부 + 보고서 그림 5 (약 3~4분, 대부분 F16의 시간 측정)
python -m experiments.f20_variable_diffusivity  # 하나만
```

그림(`.png`)은 `results/graph/`, 표(`.txt`)는 `results/figure/`, 데이터(`.csv`)는 `results/excel/`에 저장된다 (기존 실험과 같은 곳, `experiments/output.py`).

## 추가한 파일

| 과제 | 방법 코드 (`heat/`) | 실험 (`experiments/`) | 결과 |
|---|---|---|---|
| 공통 | `cg_general.py` — 임의 SPD 연산자용 CG (`cg_solve`와 같은 알고리즘, 행렬-벡터 곱 함수를 받음) | — | — |
| F16 | `cholesky.py` — I + sA 의 밴드 Cholesky (블록 단위), 분해 1회 | `f16_banded_cholesky.py` (+ `f12_work_precision_f16.py`: 보고서 그림 5) | `f16_banded_cholesky.png/.txt`, `f16_work_precision.csv`, `f16_full_run_cost.csv`, `f12_work_precision_f16.png/.txt` |
| F17 | `adi.py` — Thomas 알고리즘, Peaceman–Rachford ADI | `f17_adi.py` | `f17_adi.png/.txt`, `f17_work_precision.csv` |
| F18 | `neumann.py` — 셀 중심 격자 단열 경계, FTCS·BE·CN | `f18_neumann.py` | `f18_neumann.png/.txt` |
| F19 | `fisher.py` — IMEX Euler, 직접 풀이(cos 변환 + Thomas), 파면 위치 | `f19_fisher.py` | `f19_fisher.png/.txt` |
| F20 | `variable.py` — ∇·(α∇u) 보존형 스텐실, 거듭제곱법 | `f20_variable_diffusivity.py` | `f20_variable_diffusivity.png/.txt` |

## 결과 요약

아래 숫자는 저장소 `results/`의 결과다. 오차·증폭인자 같은 계산값은 어디서 돌려도 (반올림 수준까지) 같지만,
**시간과 시간 비교(F16·F17)는 컴퓨터와 실행마다 달라진다.**

측정 환경 (`results/figure/f12_work_precision.txt`에 기록): Windows 11 (10.0.26300), Intel64 Family 6 Model 142 Stepping 11,
논리 코어 8개, Python 3.12.10, numpy 2.5.5. 시간은 모두 3회 측정의 중앙값이다.

- **F20** 점프가 있는 α (1 | 10): λ_max(A_α) = 79.70 (α ≡ 1이면 7.99). FTCS 한계는 r_max = α_max Δt/h² ≤ 0.251.
  넓이 4%짜리 작은 α = 10 영역도 λ_max = 77.4 → **한계는 α_max가 정한다.** 측정 증폭인자가 이론값 1 − Δt λ_max/h²와 4자리까지 일치.
- **F18** 단열 경계: 전체 열이 FTCS와 warm start CG에서 반올림 오차(10⁻¹⁶) 수준으로 보존된다.
  0에서 시작한 CG는 tol 수준으로 샌다(tol 10⁻⁴ → 4×10⁻⁴). 이유는 warm start의 첫 잔차 합이 0이기 때문.
  BE 1차, CN 2차, 공간 2차 확인.
- **F17** ADI: 2차 확인. IC-1에서는 ADI(Δt) = CN(Δt/2)라 시간 오차가 CN의 1/4.
  IC-2에서 한 스텝 비용은 n = 160일 때 CN+CG보다 약 9.1배 싸다(시간은 컴퓨터마다 다름). 다만 L-안정이 아니라 거친 데이터의 진동은 남는다.
- **F19** Fisher: 파면 속도가 2에 천천히 다가간다. log 보정 −(3/2) ln t (Bramson)와 맞고, 해상도를 높이면 맞춘 속도가 2.017 → 2.007 → 2.004.
  **CG로 풀면 실패한다.** 오차가 절대 크기로 퍼져서, u = 0이 불안정한 이 방정식에서는 잡음이 자라 폭발하거나 가짜로 점화된다.
  그래서 M-행렬 직접 풀이로 바꿨다 (F15 "what did not work"에 쓸 거리).
- **F16** 밴드 Cholesky: L Lᵀ = M (4×10⁻¹⁶), CG와 tol 수준으로 일치. IC-1(F12 조건)에서는 CG가 한 스텝 1~2회로 끝나서 CG가 빠르다.
  일반 데이터에서는 IC-2로 T = 0.1까지 **끝까지 돌린 총 시간을 직접 쟀다** (3회 중앙값, 괄호는 최소–최대, BE 규칙 Δt = h², CN 규칙 Δt = 0.1h).
  Cholesky의 일(분해 1회 + 스텝마다 대입)은 데이터와 무관해서 같은 n, Δt의 IC-1 실행 시간을 쓴다.
  - **BE 규칙(r = 1)은 n ≥ 40에서 CG가 빠르다.** Cholesky/CG 시간 비율은 n = 20, 40, 80, 160에서 0.88, 1.72, 1.58, 3.85이고,
    n = 160에서는 27.24 s (26.76–35.51) 대 7.08 s (6.59–7.85)로 CG가 약 3.8배 빠르다.
    r = 1이면 CG가 스텝당 평균 5~13회로 끝나서, 스텝마다 O(n³)인 대입보다 싸다.
  - **CN 규칙(r = 0.1n)은 시험한 모든 n에서 Cholesky가 빠르다** (비율 0.60, 0.68, 0.84, 0.84, n = 160에서 1.90 s 대 2.27 s).
    r이 커서 CG가 스텝당 평균 21~39회 반복하기 때문이다. n = 80, 160에서는 차이가 약 16%로 작다.
  - BE 규칙의 n = 20을 빼면 두 방법의 최소–최대 범위가 겹치지 않아서, 이 결론은 측정 잡음에 흔들리지 않는다.
  - **처음 몇 스텝으로 전체를 추정하면 안 된다.** warm start CG의 스텝당 반복 수는 해가 매끄러워지면서 크게 준다
    (BE n = 160: 첫 5스텝 28.8회 → 전체 평균 4.9회, CN n = 160: 85.6회 → 39.0회). 이전 버전은 첫 5스텝으로 추정해서
    CG 비용을 반복 수 기준 1.3~6배 크게 잡았고, 그래서 'BE 규칙에서도 Cholesky가 싸다'는 잘못된 결론이 나왔다.
  - 자세한 값: `results/figure/f16_banded_cholesky.txt`의 (4), `results/excel/f16_full_run_cost.csv`.

## 규칙 준수

- 모든 분해·풀이(Cholesky, Thomas, CG, 거듭제곱법)는 직접 짠 코드다. `numpy.linalg.solve`는 F16 검증(n = 10)에서 **참조용**으로만 쓴다
  (저장소 전체에서는 F5–F7 검증(n ≤ 20)에서도 참조용으로만 쓴다. README의 "규칙과 재현성" 참고).
- 시간은 3회 측정의 중앙값이다 (F8과 같음). 정수 초기값도 실수형 복사본으로 바꿔서 계산한다.
