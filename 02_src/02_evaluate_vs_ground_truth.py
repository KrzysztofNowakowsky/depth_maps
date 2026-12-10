import csv
import re
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np


# ############################## KONFIGURACJA #################################
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DIR_GROUND_TRUTH = PROJECT_ROOT / "01_input" / "ground_truth"
DIR_PREDICTIONS = PROJECT_ROOT / "03_output" / "depth_maps"
DIR_EVAL_OUT = PROJECT_ROOT / "03_output" / "evaluation"

ROI_ROWS = (34, 918)
ROI_COLS = (88, 1270)

# Zakres poprawnych odległości dla pomieszczenia (zgodnie z parametrami TSDF z PDF: 0.4 m - 7.0 m)
MIN_VALID_DEPTH = 0.4
MAX_VALID_DEPTH = 7.0

MODEL_LABELS = {
    "unidepthv2": "UniDepth v2",
    "depth_anything_v2": "Depth Anything V2",
    "depth_pro": "Depth Pro (FP16)",
    "metric3d_convnext_large": "Metric3D ConvNeXt-Large",
}


# ########################### FUNKCJE POMOCNICZE ##############################
def extract_timestamp(filename_stem: str) -> str:
    """Wyciąga znacznik czasu np. '1775563549_191486372' z nazwy pliku."""
    match = re.search(r"(\d+_\d+)", filename_stem)
    return match.group(1) if match else filename_stem


def build_gt_index(gt_root: Path) -> dict[tuple[str, str], Path]:
    """Buduje słownik {(sekwencja, timestamp): ścieżka_do_pliku_GT}."""
    index = {}
    for gt_file in gt_root.rglob("*"):
        if gt_file.is_file() and gt_file.suffix.lower() in {".tif", ".tiff", ".png", ".exr"}:
            seq_name = gt_file.parent.name
            ts = extract_timestamp(gt_file.stem)
            index[(seq_name, ts)] = gt_file
    return index


def compute_metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float] | None:
    """Oblicza zestaw metryk błędu mapy głębi względem Ground Truth."""
    # Ograniczenie do obszaru ROI
    pred_roi = pred[ROI_ROWS[0]:ROI_ROWS[1], ROI_COLS[0]:ROI_COLS[1]]
    gt_roi = gt[ROI_ROWS[0]:ROI_ROWS[1], ROI_COLS[0]:ROI_COLS[1]]

    # Maska pikseli z poprawnym pomiarem referencyjnym i predykcją
    valid = (
        np.isfinite(gt_roi)
        & np.isfinite(pred_roi)
        & (gt_roi >= MIN_VALID_DEPTH)
        & (gt_roi <= MAX_VALID_DEPTH)
        & (pred_roi > 0.0)
    )

    if np.count_nonzero(valid) == 0:
        return None

    p = pred_roi[valid].astype(np.float64)
    g = gt_roi[valid].astype(np.float64)

    abs_err = np.abs(p - g)
    sq_err = (p - g) ** 2
    ratio = np.maximum(p / g, g / p)

    return {
        "mae": float(np.mean(abs_err)),
        "rmse": float(np.sqrt(np.mean(sq_err))),
        "abs_rel": float(np.mean(abs_err / g)),
        "delta_1": float(np.mean(ratio < 1.25) * 100.0),
        "delta_2": float(np.mean(ratio < 1.25 ** 2) * 100.0),
        "delta_3": float(np.mean(ratio < 1.25 ** 3) * 100.0),
        "abs_errors_sample": abs_err,  # do wykresu ECDF
    }


def depth_map_to_world_points(
    depth_map: np.ndarray,
    focal_px: float,
    T_w_c: np.ndarray | None = None,
) -> np.ndarray:
    """
    Kamienie milowe A1-A2 (slajdy 11 i 14-15):
    Przelicza mapę głębi na chmurę punktów 3D w układzie kamery,
    a następnie (jeśli podano T_w_c 4x4) transformuje ją do układu Ground Truth.
    """
    H, W = depth_map.shape
    rows, cols = np.indices((H, W), dtype=np.float32)

    valid = np.isfinite(depth_map) & (depth_map >= MIN_VALID_DEPTH) & (depth_map <= MAX_VALID_DEPTH)
    r = rows[valid]
    c = cols[valid]
    d = depth_map[valid]

    # Wzory ze slajdu 11: układ środka zdjęcia
    x = c - (W / 2.0) + 0.5
    y = r - (H / 2.0) + 0.5

    X_c = (x / focal_px) * d
    Y_c = (y / focal_px) * d
    Z_c = d

    pts_cam = np.stack([X_c, Y_c, Z_c], axis=-1)  # (N, 3)

    if T_w_c is None:
        return pts_cam

    # Transformacja SE(3) do układu zewnętrznego (World / Ground Truth)
    ones = np.ones((pts_cam.shape[0], 1), dtype=np.float32)
    pts_hom = np.hstack([pts_cam, ones])  # (N, 4)
    pts_world = (T_w_c @ pts_hom.T).T[:, :3]
    return pts_world


def plot_ecdf(all_errors: dict[str, np.ndarray], save_path: Path):
    """Generuje wykres ECDF (Empirical Cumulative Density Function) błędu głębi."""
    plt.figure(figsize=(9, 6), dpi=150)

    for model_key, errors in all_errors.items():
        if len(errors) == 0:
            continue
        sorted_err = np.sort(errors)
        ecdf = np.arange(1, len(sorted_err) + 1) / float(len(sorted_err))
        label = MODEL_LABELS.get(model_key, model_key)
        plt.plot(sorted_err, ecdf, linewidth=2.0, label=label)

    plt.xlim(0.0, 0.50)  # zakres błędu w metrach (można dostosować np. do 0.30 lub 1.0)
    plt.ylim(0.0, 1.0)
    plt.xlabel("Błąd bezwzględny głębi |pred - GT| [m]")
    plt.ylabel("Cumulative probability (ECDF)")
    plt.title("Porównanie dokładności modeli MDE względem Ground Truth (ECDF)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Zapisano wykres ECDF: {save_path}")


# ############################ GŁÓWNA PĘTLA ###################################
def main():
    DIR_EVAL_OUT.mkdir(parents=True, exist_ok=True)
    gt_index = build_gt_index(DIR_GROUND_TRUTH)
    if not gt_index:
        raise FileNotFoundError(f"Nie znaleziono plików Ground Truth w {DIR_GROUND_TRUTH}")
    print(f"Zaindeksowano {len(gt_index)} map głębi Ground Truth.\n")

    summary_rows = []
    ecdf_errors_by_model = {}

    for model_key in MODEL_LABELS:
        model_pred_dir = DIR_PREDICTIONS / model_key
        if not model_pred_dir.exists():
            print(f"[POMINIĘTO] Brak wyników dla modelu: {model_key}")
            continue

        pred_files = sorted(model_pred_dir.rglob("left_*.tif"))  # tylko lewa kamera (GT jest dla left_*)
        image_metrics = []
        sampled_errors = []

        for pred_path in pred_files:
            seq_name = pred_path.parent.name
            ts = extract_timestamp(pred_path.stem)
            gt_path = gt_index.get((seq_name, ts))

            if gt_path is None:
                continue

            # IMREAD_UNCHANGED jest kluczowe, aby zachować format float32 w metrach!
            pred_map = cv2.imread(str(pred_path), cv2.IMREAD_UNCHANGED)
            gt_map = cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED)

            if pred_map is None or gt_map is None:
                continue

            # Jeśli mapa GT ma inną rozdzielczość niż obraz wejściowy, dopasuj sąsiedztwem
            if pred_map.shape != gt_map.shape:
                gt_map = cv2.resize(gt_map, (pred_map.shape[1], pred_map.shape[0]), interpolation=cv2.INTER_NEAREST)

            res = compute_metrics(pred_map, gt_map)
            if res is not None:
                image_metrics.append(res)
                # Równomierne próbkowanie co 20. piksela z każdego zdjęcia do lekkiego wykresu ECDF
                sampled_errors.append(res["abs_errors_sample"][::20])

        if not image_metrics:
            print(f"[UWAGA] Brak sparowanych par obraz-GT dla modelu '{model_key}'.")
            continue

        all_sampled = np.concatenate(sampled_errors)
        ecdf_errors_by_model[model_key] = all_sampled

        row = {
            "model": MODEL_LABELS[model_key],
            "matched_images": len(image_metrics),
            "MAE [m]": round(float(np.mean([m["mae"] for m in image_metrics])), 4),
            "RMSE [m]": round(float(np.mean([m["rmse"] for m in image_metrics])), 4),
            "AbsRel": round(float(np.mean([m["abs_rel"] for m in image_metrics])), 4),
            "Median Err [m]": round(float(np.median(all_sampled)), 4),
            "P90 Err [m]": round(float(np.percentile(all_sampled, 90)), 4),
            "delta < 1.25 [%]": round(float(np.mean([m["delta_1"] for m in image_metrics])), 2),
            "delta < 1.25^2 [%]": round(float(np.mean([m["delta_2"] for m in image_metrics])), 2),
            "delta < 1.25^3 [%]": round(float(np.mean([m["delta_3"] for m in image_metrics])), 2),
        }
        summary_rows.append(row)

    if not summary_rows:
        print("Brak wyników do zapisania. Sprawdź nazwy plików w 01_input/ground_truth.")
        return

    # Wyświetlenie tabeli w konsoli
    print("=" * 95)
    print(f"{'Model':<26} | {'Obrazy':>6} | {'MAE [m]':>8} | {'RMSE [m]':>8} | {'AbsRel':>7} | {'Mediana':>8} | {'d<1.25':>7}")
    print("-" * 95)
    for r in summary_rows:
        print(
            f"{r['model']:<26} | {r['matched_images']:>6} | {r['MAE [m]']:>8.4f} | "
            f"{r['RMSE [m]']:>8.4f} | {r['AbsRel']:>7.4f} | {r['Median Err [m]']:>8.4f} | {r['delta < 1.25 [%]']:>6.2f}%"
        )
    print("=" * 95)

    # Zapis do CSV
    csv_path = DIR_EVAL_OUT / "metrics_summary.csv"
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\nZapisano zbiorczą tabelę metryk: {csv_path}")

    # Generowanie wykresu ECDF
    plot_ecdf(ecdf_errors_by_model, DIR_EVAL_OUT / "ecdf_comparison.png")


if __name__ == "__main__":
    main()