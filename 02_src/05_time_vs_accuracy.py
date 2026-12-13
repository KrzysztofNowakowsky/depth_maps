"""
Wykres czas przetwarzania vs dokładność 3D (Kamień milowy: analiza wydajności).

Oś X: czas inferencji na klatkę [s] z 03_output/evaluation/benchmark.csv (mediana).
Oś Y: mediana błędu Cloud-to-Cloud [cm] z 03_output/evaluation/c2c_3d_summary.csv.

Dla każdego modelu MDE rysowane są dwa punkty: surowa predykcja (pusty znacznik)
i predykcja po korekcji skali względem SGBM (pełny znacznik), połączone strzałką.
Korekcja wymaga mapy SGBM, więc jej czas = czas modelu + czas SGBM.

Czas SGBM: jeśli w benchmark.csv nie ma wiersza "sgbm", a lokalnie są obrazy
w 01_input/images/, skrypt mierzy go sam (--sgbm-frames klatek) i dopisuje wiersz.

Uruchomienie (z głównego katalogu repozytorium):
    python 02_src/05_time_vs_accuracy.py
"""
import argparse
import csv
import importlib.util
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIR_EVAL = PROJECT_ROOT / "03_output" / "evaluation"
DIR_IMAGES = PROJECT_ROOT / "01_input" / "images"
PATH_BENCH = DIR_EVAL / "benchmark.csv"
PATH_C2C = DIR_EVAL / "c2c_3d_summary.csv"
PATH_PLOT = DIR_EVAL / "time_vs_accuracy.png"

# klucz w benchmark.csv -> nazwa w c2c_3d_summary.csv, kolor
MODELS = {
    "unidepthv2": ("UniDepth v2", "#1f77b4"),
    "depth_anything_v2": ("Depth Anything V2", "#2ca02c"),
    "metric3d_convnext_large": ("Metric3D", "#7f7f7f"),
    "depth_pro": ("Depth Pro", "#8c564b"),
}
# przesunięcie podpisu punktu po korekcji: (dx, dy [pt], ha, va) - żeby podpisy się nie nakładały
LABEL_POS = {
    "unidepthv2": (14, -2, "left", "center"),
    "depth_anything_v2": (14, 2, "left", "bottom"),
    "metric3d_convnext_large": (-14, 0, "right", "center"),
    "depth_pro": (-14, 0, "right", "center"),
}
SGBM_NAME = "StereoSGBM (OpenCV)"
SGBM_COLOR = "#bcbd22"


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def measure_sgbm(n_frames: int) -> float | None:
    """Mierzy medianę czasu StereoSGBM [ms] na n_frames parach stereo. Zwraca None, gdy brak obrazów."""
    left_files = sorted(DIR_IMAGES.rglob("left_*.png"))
    if not left_files:
        return None
    spec = importlib.util.spec_from_file_location(
        "sgbm_mod", PROJECT_ROOT / "02_src" / "03_sgbm_and_linear_correction.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fx, base = mod.load_stereo_params(mod.PATH_CAMERA_YAML)

    step = max(1, len(left_files) // n_frames)
    times_ms = []
    for left_path in left_files[::step][:n_frames]:
        right_path = left_path.with_name(left_path.name.replace("left_", "right_", 1))
        if not right_path.exists():
            continue
        left = cv2.imread(str(left_path), cv2.IMREAD_UNCHANGED)
        right = cv2.imread(str(right_path), cv2.IMREAD_UNCHANGED)
        t0 = time.perf_counter()
        mod.compute_sgbm_depth_map(left, right, fx, base)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    if not times_ms:
        return None
    return float(np.median(times_ms))


def append_sgbm_row(sgbm_ms: float, n: int):
    rows = read_csv(PATH_BENCH)
    fields = list(rows[0].keys())
    row = {k: "" for k in fields}
    row.update({
        "model": "sgbm", "provider": "OpenCV", "device": "CPU", "frames_timed": n,
        "infer_mean_ms": round(sgbm_ms, 1), "infer_median_ms": round(sgbm_ms, 1),
        "frame_mean_ms": round(sgbm_ms, 1), "fps_infer": round(1000.0 / sgbm_ms, 2),
    })
    with open(PATH_BENCH, "a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=fields).writerow(row)
    print(f"Dopisano czas SGBM do {PATH_BENCH.name}: {sgbm_ms:.0f} ms/klatkę")


def main():
    parser = argparse.ArgumentParser(description="Wykres czas vs dokładność C2C")
    parser.add_argument("--sgbm-frames", type=int, default=30, help="ile par stereo użyć do pomiaru czasu SGBM")
    args = parser.parse_args()

    bench = {r["model"]: r for r in read_csv(PATH_BENCH)}
    c2c = {r["Model"]: r for r in read_csv(PATH_C2C)}

    if "sgbm" not in bench:
        sgbm_ms = measure_sgbm(args.sgbm_frames)
        if sgbm_ms is not None:
            append_sgbm_row(sgbm_ms, args.sgbm_frames)
            bench = {r["model"]: r for r in read_csv(PATH_BENCH)}
        else:
            print("[UWAGA] Brak czasu SGBM w benchmark.csv i brak obrazów w 01_input/images - "
                  "SGBM pominięty na wykresie, korekcja liczona bez czasu SGBM.")
    sgbm_s = float(bench["sgbm"]["infer_median_ms"]) / 1000.0 if "sgbm" in bench else 0.0
    device = next(iter(bench.values())).get("device", "")

    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=150)

    for key, (name, color) in MODELS.items():
        if key not in bench:
            continue
        t_raw = float(bench[key]["infer_median_ms"]) / 1000.0
        t_corr = t_raw + sgbm_s
        raw = c2c.get(f"{name} (raw)")
        corr = c2c.get(f"{name} (SGBM corr.)")
        if raw is None or corr is None:
            continue
        y_raw = float(raw["C2C_Mediana [m]"]) * 100
        y_corr = float(corr["C2C_Mediana [m]"]) * 100

        ax.scatter(t_raw, y_raw, s=110, facecolors="white", edgecolors=color, linewidths=2, zorder=3)
        ax.scatter(t_corr, y_corr, s=130, color=color, edgecolors="black", linewidths=0.6, zorder=4,
                   label=f"{name}")
        ax.annotate("", xy=(t_corr, y_corr), xytext=(t_raw, y_raw),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.4, alpha=0.8), zorder=2)
        dx, dy, ha, va = LABEL_POS.get(key, (12, 0, "left", "center"))
        ax.annotate(f"{name}: {y_corr:.1f} cm\n({float(corr['Punkty < 10 cm [%]']):.0f}% pkt < 10 cm)",
                    xy=(t_corr, y_corr), xytext=(dx, dy), textcoords="offset points",
                    fontsize=8.5, ha=ha, va=va)

    if "sgbm" in bench and SGBM_NAME in c2c:
        y = float(c2c[SGBM_NAME]["C2C_Mediana [m]"]) * 100
        ax.scatter(sgbm_s, y, s=150, marker="D", color=SGBM_COLOR, edgecolors="black", linewidths=0.6,
                   zorder=4, label="StereoSGBM")
        ax.annotate(f"StereoSGBM\n{y:.1f} cm, {c2c[SGBM_NAME]['Punkty < 10 cm [%]']}% < 10 cm",
                    xy=(sgbm_s, y), xytext=(10, 8), textcoords="offset points", fontsize=8.5)
    elif SGBM_NAME in c2c:
        # brak zmierzonego czasu SGBM: pokazujemy tylko jego dokładność jako linię odniesienia
        y = float(c2c[SGBM_NAME]["C2C_Mediana [m]"]) * 100
        ax.axhline(y, color=SGBM_COLOR, ls="--", lw=1.6, zorder=1,
                   label=f"StereoSGBM: {y:.1f} cm (czas niezmierzony)")

    ax.set_xscale("log")
    ax.set_xlabel(f"Czas przetwarzania jednej klatki [s] (skala log., {device})")
    ax.set_ylabel("Mediana błędu C2C względem skanu .las [cm]")
    ax.set_title("Czas vs dokładność rekonstrukcji 3D\n"
                 "pusty znacznik = surowy model, pełny = po korekcji skali SGBM", fontsize=11)
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.set_ylim(bottom=0)
    xmin, xmax = ax.get_xlim()
    ax.set_xlim(xmin / 2.5, xmax * 1.5)  # miejsce na podpisy
    ax.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    plt.savefig(PATH_PLOT, bbox_inches="tight")
    plt.close()
    print(f"Zapisano wykres: {PATH_PLOT}")



if __name__ == "__main__":
    main()
