"""실험 결과 저장: 그림(.png)과 표(.txt, .csv)를 모두 저장소 루트의 results/ 한 폴더에 저장한다."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                 # 창을 띄우지 않고 파일로만 저장
import matplotlib.pyplot as plt       # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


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
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"saved {path.relative_to(ROOT)}")


def save_text(name, text):
    # 화면에도 출력하고 같은 내용을 .txt 로 저장
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.txt"
    path.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"saved {path.relative_to(ROOT)}")


def save_csv(name, header, rows):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.csv"
    lines = [",".join(header)] + [",".join(str(v) for v in row) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved {path.relative_to(ROOT)}")
