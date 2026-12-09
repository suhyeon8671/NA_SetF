"""Part IV 챌린지(F16~F20) 실험을 순서대로 실행해 results/ 의 그림과 표를 만든다.

실행: python run_challenge.py   (약 3~4분, 대부분 F16의 시간 측정)
하나만: python -m experiments.f20_variable_diffusivity  처럼 실행
"""
import time

from experiments import (f16_banded_cholesky, f17_adi, f18_neumann, f19_fisher,
                         f20_variable_diffusivity, f12_work_precision_f16)

STEPS = [
    ("F20 variable diffusivity", f20_variable_diffusivity),
    ("F18 Neumann boundary", f18_neumann),
    ("F17 ADI", f17_adi),
    ("F19 Fisher reaction–diffusion (IMEX)", f19_fisher),
    ("F16 banded Cholesky", f16_banded_cholesky),
    ("F12 figure from F16 results (report Fig. 5, Table 8)", f12_work_precision_f16),   # F16 결과를 읽으므로 F16 다음
]

if __name__ == "__main__":
    total = time.perf_counter()
    for title, module in STEPS:
        start = time.perf_counter()
        print(f"\n=== {title} ===", flush=True)
        module.main()
        print(f"--- done in {time.perf_counter() - start:.1f} s", flush=True)
    print(f"\nall done in {time.perf_counter() - total:.1f} s")
