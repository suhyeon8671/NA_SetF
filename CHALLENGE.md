# Part IV 챌린지 (F16–F20)

기존 저장소(`heat/`, `experiments/`)에 챌린지용 파일을 **추가만** 했다. 기존 실험 파일은 고치지 않았다.
(리뷰를 반영해 기존 파일 세 개도 고쳤다: `heat/run.py`에 입력 검사, `heat/run.py`·`heat/steppers.py`·`heat/cg.py`에 실수형 변환.
 정수 배열을 넣어도 값이 잘리거나 자료형 오류로 멈추지 않게 하는 것뿐이라, 실수 입력의 계산 결과는 바뀌지 않는다.)

## 실행

```bash
python run_challenge.py                       # 다섯 개 전부 (약 1~2분, 대부분 F16의 시간 측정)
python -m experiments.f20_variable_diffusivity  # 하나만
```

그림(`.png`)과 표(`.txt`, `.csv`)는 모두 `results/`에 저장된다 (기존 실험과 같은 곳, `experiments/output.py`).

## 추가한 파일

| 과제 | 방법 코드 (`heat/`) | 실험 (`experiments/`) | 결과 |
|---|---|---|---|
| 공통 | `cg_general.py` — 임의 SPD 연산자용 CG (`cg_solve`와 같은 알고리즘, 행렬-벡터 곱 함수를 받음) | — | — |
| F16 | `cholesky.py` — I + sA 의 밴드 Cholesky (블록 단위), 분해 1회 | `f16_banded_cholesky.py` | `f16_banded_cholesky.png/.txt`, `f16_work_precision.csv` |
| F17 | `adi.py` — Thomas 알고리즘, Peaceman–Rachford ADI | `f17_adi.py` | `f17_adi.png/.txt`, `f17_work_precision.csv` |
| F18 | `neumann.py` — 셀 중심 격자 단열 경계, FTCS·BE·CN | `f18_neumann.py` | `f18_neumann.png/.txt` |
| F19 | `fisher.py` — IMEX Euler, 직접 풀이(cos 변환 + Thomas), 파면 위치 | `f19_fisher.py` | `f19_fisher.png/.txt` |
| F20 | `variable.py` — ∇·(α∇u) 보존형 스텐실, 거듭제곱법 | `f20_variable_diffusivity.py` | `f20_variable_diffusivity.png/.txt` |

## 결과 요약

아래 숫자는 저장소 `results/`의 결과다. 오차·증폭인자 같은 계산값은 어디서 돌려도 (반올림 수준까지) 같지만,
**시간과 시간 비교(F16·F17)는 컴퓨터와 실행마다 달라진다.**

측정 환경 (`results/f12_work_precision.txt`에 기록): Windows 11 (10.0.26300), Intel64 Family 6 Model 142 Stepping 11,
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
- **F16** 밴드 Cholesky: L Lᵀ = M (4×10⁻¹⁶), CG와 tol 수준으로 일치. IC-1(F12 조건)에서는 CG가 1~2회로 끝나서 CG가 빠르다.
  일반 데이터 비용으로 비교한 조건: CG 한 스텝 시간은 IC-2의 처음 5스텝 평균(warm start, tol 10⁻¹⁰), Cholesky는 분해 1회 + 풀이 시간,
  T = 0.1까지의 총 시간을 BE 규칙(Δt = h², r = 1)과 CN 규칙(Δt = 0.1h, r = 0.1n)으로 계산했다.
  - **BE 규칙, n = 160은 두 방법이 거의 같은 구간이다.** 제출한 결과에서는 총 시간 비율(Cholesky/CG)이 1.01(25.26 s vs 25.09 s)로 CG가 근소하게 빨랐지만,
    다른 실행에서는 Cholesky가 더 빠르게 나오기도 했다. 차이가 측정 잡음 수준이라 '어느 쪽이 이긴다'고 말할 수 없고,
    n = 80까지는 Cholesky가 확실히 빠르다(비율 0.70).
  - **CN 규칙은 r이 커서 CG 반복이 늘어나므로** n = 160에서도 Cholesky가 약 2.3배 빠르다(2.19 s vs 4.94 s).

## 규칙 준수

- 모든 분해·풀이(Cholesky, Thomas, CG, 거듭제곱법)는 직접 짠 코드다. `numpy.linalg.solve`는 F16 검증(n = 10)에서 **참조용**으로만 쓴다.
- 시간은 3회 측정의 중앙값이다 (F8과 같음). 정수 초기값도 실수형 복사본으로 바꿔서 계산한다.
