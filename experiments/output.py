"""실험 결과 저장: 저장소 루트의 results/ 아래에 종류별로 저장한다.

  results/graph/   그림 (.png)
  results/figure/  수치 표 (.txt)
  results/excel/   데이터 (.csv)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                 # 창을 띄우지 않고 파일로만 저장
import matplotlib.pyplot as plt       # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
GRAPH_DIR = RESULTS / "graph"      # .png
TEXT_DIR = RESULTS / "figure"      # .txt
CSV_DIR = RESULTS / "excel"        # .csv


def apply_uniform_grid(fig):
    """균일한 격자: 주 눈금에만 연한 격자선을 긋고 보조 격자는 끈다 (로그축은 10의 거듭제곱마다)."""
    from matplotlib.collections import QuadMesh
    from matplotlib.image import AxesImage
    for ax in fig.axes:
        ax.grid(False, which="minor")                                   # 보조 격자 끄기
        is_colorbar = ax.get_label() == "<colorbar>" or hasattr(ax, "_colorbar")
        is_image = (any(isinstance(c, QuadMesh) for c in ax.collections)
                    or any(isinstance(im, AxesImage) for im in ax.images))
        is_twin = not ax.patch.get_visible()                            # twinx/twiny 보조축
        if is_colorbar or is_image or is_twin:
            ax.grid(False, which="major")
            continue
        ax.grid(True, which="major", color="0.85", linewidth=0.8)       # 주 눈금 격자
        ax.set_axisbelow(True)                                          # 격자는 데이터 뒤로


def save_figure(fig, name):
    apply_uniform_grid(fig)   # 저장 직전 균일한 격자 적용
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    path = GRAPH_DIR / f"{name}.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"saved {path.relative_to(ROOT)}")


def save_text(name, text):
    # 화면에도 출력하고 같은 내용을 .txt 로 저장
    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    path = TEXT_DIR / f"{name}.txt"
    path.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"saved {path.relative_to(ROOT)}")


def save_csv(name, header, rows):
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    path = CSV_DIR / f"{name}.csv"
    lines = [",".join(header)] + [",".join(str(v) for v in row) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved {path.relative_to(ROOT)}")


def load_csv(name):
    """save_csv 로 저장한 표를 다시 읽는다: 열 이름 → 값 목록 (숫자는 float)."""
    path = CSV_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path.relative_to(ROOT)} 가 없습니다. 먼저 해당 실험을 실행하세요.")
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    header = lines[0].split(",")
    rows = [line.split(",") for line in lines[1:]]

    def conv(v):
        try:
            return float(v)
        except ValueError:
            return v
    return [{h: conv(v) for h, v in zip(header, row)} for row in rows]
