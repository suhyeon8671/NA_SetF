# 2차원 열방정식 · Set F

단위 정사각형 (0, 1)² 위의 열방정식 u_t = α(u_xx + u_yy) (경계 u = 0)를 FTCS, Backward Euler(BE), Crank–Nicolson(CN)으로 풀고 비교합니다. BE·CN의 연립방정식은 직접 구현한 matrix-free 켤레기울기법(CG)으로 풉니다. 길이, 시간, 온도는 무차원이고 열확산계수 α의 기본값은 1입니다. Part IV 챌린지(F16–F20)도 포함하며, 자세한 내용은 `CHALLENGE.md`에 있습니다.

Numerical Analysis (MTH3019-2), Fall 2026, Final Project, Set F.

## 로컬에서 시작하기

이 파일과 `pyproject.toml`이 있는 폴더에서 터미널을 열어 실행하세요.

```bash
uv sync
uv run python run_all.py          # Part I–III (F5–F14), 약 20~30초
uv run python run_challenge.py    # Part IV 챌린지 (F16–F20) + 보고서 그림 5, 약 3~4분
```

`uv sync`가 Python 3.13과 프로젝트 전용 `.venv`를 준비합니다.

uv 없이 실행하려면 다음과 같이 하면 됩니다.

```bash
python -m pip install numpy matplotlib
python run_all.py
python run_challenge.py
```

`run_all.py`는 구현 검증을 먼저 수행한 뒤 실험별 결과를 `results/` 아래에 종류별로 저장합니다: 그림(.png)은 `results/graph/`, 수치 표(.txt)는 `results/figure/`, 데이터(.csv)는 `results/excel/`. `run_challenge.py`도 같은 곳에 저장합니다. 다시 실행하면 같은 이름의 파일을 덮어씁니다.

제출한 `results/`는 Windows 11, Python 3.12.10, numpy 2.5.5에서 만들었습니다(`results/figure/f12_work_precision.txt`에 기록). 오차·기울기·증폭인자는 어디서 실행해도 같지만, 실행 시간(F12, F16, F17)은 컴퓨터와 실행마다 달라집니다.

## 폴더 구성

```
├── heat/                   # 수치 방법 (패키지)
│   ├── problem.py          # 격자, IC-1·IC-2, 정확해, 사인 모드 전개 기준해
│   ├── stencil.py          # 5점 스텐실 A·u (행렬을 저장하지 않음), B = I + sA
│   ├── cg.py               # matrix-free CG, SPD 판단
│   ├── steppers.py         # FTCS·BE·CN 한 스텝, Rannacher 시작 단계
│   ├── run.py              # 시각 T까지 실행, 검증 harness (오차·시간·CG 반복 수)
│   ├── cg_general.py       # 임의 SPD 연산자용 CG (챌린지 공통)
│   ├── cholesky.py         # F16 밴드 Cholesky
│   ├── adi.py              # F17 ADI (Thomas 알고리즘)
│   ├── neumann.py          # F18 단열 경계 (셀 중심 격자)
│   ├── fisher.py           # F19 Fisher 반응–확산 방정식
│   └── variable.py         # F20 가변 확산계수
├── experiments/            # 과제별 실험 (과제 하나당 스크립트 하나)
│   ├── output.py           # results/ 저장 도우미 (graph, figure, excel)
│   ├── f05_f07_verify.py
│   ├── f05_ftcs_stable.py  # 보고서 그림 1
│   ├── f09_stability.py
│   ├── f10_spatial_order.py
│   ├── f11_temporal_order.py
│   ├── f12_work_precision.py
│   ├── f12_work_precision_f16.py  # 보고서 그림 5·표 8 (F16 결과로 그림)
│   ├── f13_rough_data.py
│   ├── f14_cg_study.py
│   ├── f16_banded_cholesky.py
│   ├── f17_adi.py
│   ├── f18_neumann.py
│   ├── f19_fisher.py
│   └── f20_variable_diffusivity.py
├── results/                # 제출 시점 결과. graph/ 그림(.png), figure/ 표(.txt), excel/ 데이터(.csv). 다시 실행하면 덮어씀
├── run_all.py              # Part I–III 전체 실행
├── run_challenge.py        # 챌린지 F16–F20 전체 실행
├── CHALLENGE.md            # 챌린지 설명과 결과 요약
├── pyproject.toml          # 의존성 (numpy, matplotlib)
└── .python-version         # Python 3.13
```

배열은 경계를 포함한 `(n+1, n+1)` 크기이고, 첫 번째 축이 y, 두 번째 축이 x입니다. 경계값은 항상 0입니다.

## 공통 함수 사용 예

```python
from heat import ic1, run_implicit, exact_pde, max_err

n = 40
u, iters = run_implicit("CN", ic1(n), alpha=1.0, dt=1e-3, T=0.1)
print(u[n // 2, n // 2], max_err(u, exact_pde(n, 1.0, 0.1)), iters)
# 0.139043...  1.32e-04  230
```

첫 번째 인수를 `"BE"`로 바꾸면 backward Euler로 계산합니다. FTCS는 `run_ftcs(u0, alpha, dt, T)`를 쓰면 됩니다. 두 오차와 실행 시간, CG 반복 수를 한 번에 얻으려면 harness를 사용합니다.

```python
from heat.run import run_and_measure, crank_nicolson

res = run_and_measure(crank_nicolson, n=40, dt=1e-3, T=0.1, use_cg=True, repeats=3)
print(res["error_pde"], res["error_semi"], res["elapsed_time"], res["cg_iterations"])
```

## 실험과 재현

한 실험만 실행하려면 저장소 루트에서 `python -m experiments.f13_rough_data`처럼 모듈 이름을 사용합니다(`python experiments\f13_rough_data.py`처럼 파일을 직접 실행하면 `heat`를 찾지 못합니다). 설정값은 각 파일의 `main` 함수 인수에서 바꿀 수 있습니다. 표는 그림과 같은 이름의 `.txt`(와 `.csv`)로 저장됩니다.

| 과제 | experiments 모듈 | 그림과 표에서 볼 것 |
|---|---|---|
| F5–F7 | `f05_f07_verify`, `f05_ftcs_stable` | IC-1 검증표, n ≤ 20에서 dense reference와의 차이, warm start 비교, SPD 판단, harness 출력 |
| F9 | `f09_stability` | r = 0.20, 0.25, 0.26, 0.30에서 max\|U\|의 변화와 식 (8)의 예측선, r = 0.26의 마지막 해(체커보드) |
| F10 | `f10_spatial_order` | CN, Δt = h, n = 10~160의 PDE 대비 오차(합산, 기울기 2.03)와 순수 공간 오차(기울기 2.00). n = 10은 적합에서 제외 |
| F11 | `f11_temporal_order` | (a) 반이산 정확해 기준 시간 수렴(기울기 1, 1, 2), (b) PDE 기준 공간 오차 바닥 |
| F8·F12 | `f12_work_precision`, `f12_work_precision_f16` | 오차 vs 실행 시간, 3회 측정값과 중앙값, 실행 환경. 보고서 그림 5·표 8은 F16의 IC-1 측정값으로 그린 다섯 방법 비교(`f12_work_precision_f16`, F16 다음에 실행) |
| F13 | `f13_rough_data` | IC-2, r = 10에서 t = Δt, 2Δt, 5Δt의 단면과 2D 스냅숏, 측정 증폭인자 vs g(z) |
| F14 | `f14_cg_study` | r에 따른 CG 반복 수(처음 5스텝 평균과 T = 0.1까지 전체 평균. 전체 평균에서 warm start가 덜 반복한 건 r ≤ 0.5뿐), warm start가 더 많이 반복하는 이유(a-2: 앞 스텝의 CG 오차가 잔차에서 rλ배로 커짐), tol이 최종 오차에 주는 영향 |
| F16 | `f16_banded_cholesky` | 밴드 Cholesky 검증, IC-2로 T = 0.1까지 끝까지 돌린 Cholesky·CG 총 시간 실측 비교(3회 중앙값과 최소–최대). 제출한 결과에서 BE 규칙은 n ≥ 40에서 CG, CN 규칙은 모든 n에서 Cholesky가 빠름. 시간은 실행 환경에 따라 다름 |
| F17 | `f17_adi` | ADI의 2차 정확도, work–precision, IC-2에서 한 스텝 비용 |
| F18 | `f18_neumann` | 단열 경계에서 전체 열량 보존, 상자가 평균값으로 퍼지는 단면 |
| F19 | `f19_fisher` | Fisher 방정식 파면 속도가 2에 다가가는 모습 (Bramson 보정) |
| F20 | `f20_variable_diffusivity` | 점프가 있는 α에서 λ_max와 FTCS 안정 한계 |

### 보고서 그림 다시 만들기

그림 파일은 `results/graph/`에 저장됩니다. 그림 5는 F16 결과를 읽어서 그리므로 F16을 먼저 실행해야 합니다(`run_challenge.py`는 이 순서로 실행합니다).

| 보고서 그림 | 파일 (`results/graph/`) | 실행 |
|---|---|---|
| 그림 1 | `f05_ftcs_stable.png` | `python -m experiments.f05_ftcs_stable` |
| 그림 2 | `f09_max_semilog.png`, `f09_checkerboard_r026.png` | `python -m experiments.f09_stability` |
| 그림 3 | `f10_spatial_order.png` | `python -m experiments.f10_spatial_order` |
| 그림 4 | `f11a_temporal_order.png`, `f11b_error_floor.png` | `python -m experiments.f11_temporal_order` |
| 그림 5, 표 8 | `f12_work_precision_f16.png` (표: `results/figure/f12_work_precision_f16.txt`) | `python -m experiments.f16_banded_cholesky` 다음 `python -m experiments.f12_work_precision_f16` |
| 그림 6 | `f13_cross_section.png` | `python -m experiments.f13_rough_data` |
| 그림 7, 8 | `f14_cg_study.png` (그림 7은 (a) 패널, 그림 8은 (b)·(c) 패널) | `python -m experiments.f14_cg_study` |
| 그림 9 | `f13_snapshots.png` | `python -m experiments.f13_rough_data` |
| 그림 10 | `f16_banded_cholesky.png` | `python -m experiments.f16_banded_cholesky` |
| 그림 11 | `f17_adi.png` | `python -m experiments.f17_adi` |
| 그림 12 | `f18_neumann.png` | `python -m experiments.f18_neumann` |
| 그림 13 | `f19_fisher.png` | `python -m experiments.f19_fisher` |
| 그림 14 | `f20_variable_diffusivity.png` | `python -m experiments.f20_variable_diffusivity` |

`f12_work_precision.png`(세 방법만 비교한 F12 단독 실행 결과)는 보고서에 넣지 않았지만 F8의 시간 측정 스크립트 결과로 함께 저장됩니다.

### 실험에서 직접 정한 값

- **F9:** r을 정확히 지키면 r = 0.26, 0.30에서 T/Δt가 정수가 아닙니다. r은 그대로 두고 t ≤ 0.05인 마지막 스텝까지 계산합니다. 마지막 시각은 표에 있습니다.
- **F12:** Δt는 FTCS에 h²/(4α), BE에 1·h², CN에 0.1·h를 씁니다. 과제는 비례 관계만 정하므로 상수는 `main`의 `C_BE`, `C_CN`에서 바꿀 수 있습니다. 비용을 비교할 때는 이 상수와 격자 목록을 함께 기록하세요.
- **F14:** IC-1은 A의 고유벡터라서 CG가 한 스텝에 1~2회로 끝납니다. 그래서 반복 수는 IC-2로 재고, tol의 영향은 IC-1과 IC-2 둘 다 봅니다. IC-2의 기준해는 `heat/problem.py`의 사인 모드 전개로 계산합니다.

## 규칙과 재현성

- 시간 적분(FTCS·BE·CN)과 선형 풀이기(CG)는 직접 구현했습니다. 챌린지의 Cholesky 분해, Thomas 알고리즘, 거듭제곱법도 직접 구현했습니다. 라이브러리 풀이기는 본 계산에 쓰지 않습니다.
- `numpy.linalg.solve`와 `numpy.linalg.eigvalsh`는 참조(reference) 비교에만 씁니다: `experiments/f05_f07_verify.py`(n ≤ 20), `experiments/f16_banded_cholesky.py`(n = 10).
- 오차는 모두 최대노름입니다. 각 표의 첫 줄에 기준해를 적었습니다.
- 난수 seed는 0으로 고정했습니다. 실행 시간은 3회 측정의 중앙값이고, 실행 환경은 `results/figure/f12_work_precision.txt`에 기록됩니다.
- 실행 시간은 컴퓨터마다 다르므로, 보고서에 넣는 그림은 보고서에 적을 컴퓨터에서 다시 만듭니다.
