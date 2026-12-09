"""모든 검증과 실험을 순서대로 실행해 results/ 의 그림과 표를 다시 만든다.

실행: python run_all.py   (또는 uv run python run_all.py)
"""
import time

from experiments import (f05_f07_verify, f05_ftcs_stable, f09_stability, f10_spatial_order, f11_temporal_order,
                         f12_work_precision, f13_rough_data, f14_cg_study)

STEPS = [
    ("F5–F7 verification", f05_f07_verify),
    ("F5 FTCS cross-section (report Fig. 1)", f05_ftcs_stable),
    ("F9 stability limit", f09_stability),
    ("F10 spatial order", f10_spatial_order),
    ("F11 temporal order", f11_temporal_order),
    ("F8·F12 work–precision", f12_work_precision),
    ("F13 rough data", f13_rough_data),
    ("F14 CG study", f14_cg_study),
]

if __name__ == "__main__":
    total = time.perf_counter()
    for title, module in STEPS:
        start = time.perf_counter()
        print(f"\n=== {title} ===", flush=True)
        module.main()
        print(f"--- done in {time.perf_counter() - start:.1f} s", flush=True)
    print(f"\nall done in {time.perf_counter() - total:.1f} s")
