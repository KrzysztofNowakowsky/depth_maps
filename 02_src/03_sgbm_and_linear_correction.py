import csv
import re
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import yaml


# ############################## KONFIGURACJA #################################
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DIR_IMAGES = PROJECT_ROOT / "01_input" / "images"
DIR_GROUND_TRUTH = PROJECT_ROOT / "01_input" / "ground_truth"
PATH_CAMERA_YAML = PROJECT_ROOT / "01_input" / "camera_data_for_stereorectified_images.yaml"

DIR_DEPTH_MAPS = PROJECT_ROOT / "03_output" / "depth_maps"
DIR_EVAL_OUT = PROJECT_ROOT / "03_output" / "evaluation"

ROI_ROWS = (34, 918)
ROI_COLS = (88, 1270)

MIN_VALID_DEPTH = 0.4
MAX_VALID_DEPTH = 7.0

BASE_MODELS = {
    "unidepthv2": "UniDepth v2",
    "depth_anything_v2": "Depth Anything V2",
    "depth_pro": "Depth Pro (FP16)",
    "metric3d_convnext_large": "Metric3D ConvNeXt-Large",
}


# ########################### FUNKCJE POMOCNICZE ##############################
def load_stereo_params(yaml_path: Path) -> tuple[float, float]:
    """Odczytuje ogniskową Camera1.fx [px] oraz bazę stereo Base [m] z pliku YAML."""
    fx = 556.254285
    base = 0.3040628
    if not yaml_path.exists():
        print(f"[UWAGA] Brak pliku YAML {yaml_path}. Używam wartości z kodu: fx={fx}, Base={base}")
        return fx, base

    raw_text = yaml_path.read_text(encoding="utf-8", errors="ignore")
    cleaned = "\n".join(line for line in raw_text.splitlines() if not line.strip().startswith("%YAML"))
    data = yaml.safe_load(cleaned)
    data = data if isinstance(data, dict) else {}

    fx_key = next((k for k in ("Camera1.fx", "fx") if k in data), None)
    base_key = next((k for k in ("Base", "base", "Stereo.b", "Camera.bf") if k in data), None)
    if fx_key:
        fx = float(data[fx_key])
    if base_key == "Camera.bf":
        # Format ORB-SLAM: bf = baza * fx -> baza = bf / fx
        base = float(data[base_key]) / fx
    elif base_key:
        base = float(data[base_key])

    print(f"Parametry stereo: fx={fx:.4f} px ({fx_key or 'WARTOŚĆ Z KODU'}), "
          f"Base={base:.6f} m ({base_key or 'WARTOŚĆ Z KODU'})")
    if fx_key is None or base_key is None:
        print(f"[UWAGA] Brak klucza w YAML. Dostępne klucze: {sorted(data.keys())}")
    return fx, base


def extract_timestamp(filename_stem: str) -> str:
    match = re.search(r"(\d+_\d+)", filename_stem)
    return match.group(1) if match else filename_stem


def create_sgbm_matcher() -> cv2.StereoSGBM:
    """Konfiguruje ekstraktor StereoSGBM z biblioteki OpenCV."""
    block_size = 5
    num_disparities = 16 * 16  # 256 px -> minimalna mierzalna głębia ~0.66 m
    return cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=8 * 3 * block_size ** 2,
        P2=32 * 3 * block_size ** 2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32,
        preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def compute_sgbm_depth_map(
    left_img: np.ndarray,
    right_img: np.ndarray,
    matcher: cv2.StereoSGBM,
    fx: float,
    base: float,
) -> np.ndarray:
    """Oblicza mapę paralaksy i przelicza ją na głębię w metrach: d = f * Base / paralaksa."""
    if left_img.ndim == 3:
        left_gray = cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY)
    else:
        left_gray = left_img

    if right_img.ndim == 3:
        right_gray = cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY)
    else:
        right_gray = right_img

    # OpenCV zwraca dysparycję pomnożoną przez 16 (stałoprzecinkowo)
    disp_fixed = matcher.compute(left_gray, right_gray)
    disparity = disp_fixed.astype(np.float32) / 16.0

    depth_full = np.zeros_like(disparity, dtype=np.float32)
    valid_disp = disparity > 1.0
    depth_full[valid_disp] = (fx * base) / disparity[valid_disp]

    # Odrzucenie wartości spoza fizycznego zakresu pomieszczenia oraz spoza ROI
    depth_full[(depth_full < MIN_VALID_DEPTH) | (depth_full > MAX_VALID_DEPTH)] = 0.0
    masked_depth = np.zeros_like(depth_full, dtype=np.float32)
    masked_depth[ROI_ROWS[0]:ROI_ROWS[1], ROI_COLS[0]:ROI_COLS[1]] = depth_full[
        ROI_ROWS[0]:ROI_ROWS[1], ROI_COLS[0]:ROI_COLS[1]
    ]
    return masked_depth


def fit_robust_linear_scale(
    mde_depth: np.ndarray,
    ref_depth: np.ndarray,
    iterations: int = 3,
) -> tuple[float, float]:
    """
    Kamień milowy 4 (slajd 18):
    Dopasowuje regresję liniową: ref_depth = slope * mde_depth + intercept
    z iteracyjnym odrzucaniem punktów odstających SGBM.
    """
    mde_roi = mde_depth[ROI_ROWS[0]:ROI_ROWS[1], ROI_COLS[0]:ROI_COLS[1]]
    ref_roi = ref_depth[ROI_ROWS[0]:ROI_ROWS[1], ROI_COLS[0]:ROI_COLS[1]]

    valid = (
        np.isfinite(mde_roi)
        & np.isfinite(ref_roi)
        & (mde_roi >= MIN_VALID_DEPTH)
        & (mde_roi <= MAX_VALID_DEPTH)
        & (ref_roi >= MIN_VALID_DEPTH)
        & (ref_roi <= MAX_VALID_DEPTH)
    )

    x = mde_roi[valid].astype(np.float64)
    y = ref_roi[valid].astype(np.float64)

    if len(x) < 100:
        return 1.0, 0.0

    # Próbkowanie dla przyspieszenia obliczeń przy zachowaniu pełnej geometrii sceny
    if len(x) > 50000:
        step = len(x) // 50000
        x = x[::step]
        y = y[::step]

    inliers = np.ones(len(x), dtype=bool)
    slope, intercept = 1.0, 0.0

    for _ in range(iterations):
        if np.count_nonzero(inliers) < 50:
            break
        slope, intercept = np.polyfit(x[inliers], y[inliers], deg=1)
        residuals = np.abs(y - (slope * x + intercept))
        mad = np.median(residuals)
        sigma = max(1.4826 * mad, 0.05)
        inliers = residuals < (2.5 * sigma)

    # Zabezpieczenie przed niestabilnym dopasowaniem
    if not (0.1 < slope < 10.0):
        return 1.0, 0.0

    return float(slope), float(intercept)


def apply_linear_correction(mde_depth: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    """Stosuje korekcję liniową wyłącznie wewnątrz obszaru ROI."""
    corrected = np.zeros_like(mde_depth, dtype=np.float32)
    roi = mde_depth[ROI_ROWS[0]:ROI_ROWS[1], ROI_COLS[0]:ROI_COLS[1]]
    valid = roi > 0.0
    roi_corr = np.zeros_like(roi, dtype=np.float32)
    roi_corr[valid] = np.clip(slope * roi[valid] + intercept, MIN_VALID_DEPTH, MAX_VALID_DEPTH)
    corrected[ROI_ROWS[0]:ROI_ROWS[1], ROI_COLS[0]:ROI_COLS[1]] = roi_corr
    return corrected


def build_gt_index(gt_root: Path) -> dict[tuple[str, str], Path]:
    index = {}
    for gt_file in gt_root.rglob("*"):
        if gt_file.is_file() and gt_file.suffix.lower() in {".tif", ".tiff", ".png", ".exr"}:
            index[(gt_file.parent.name, extract_timestamp(gt_file.stem))] = gt_file
    return index


def evaluate_model_folder(model_dir: Path, gt_index: dict[tuple[str, str], Path]) -> tuple[dict | None, np.ndarray]:
    """Oblicza metryki 2D względem Ground Truth dla zadanego katalogu z mapami głębi."""
    metrics_list = []
    sampled_errors = []

    for pred_path in sorted(model_dir.rglob("left_*.tif")):
        seq_name = pred_path.parent.name
        ts = extract_timestamp(pred_path.stem)
        gt_path = gt_index.get((seq_name, ts))
        if gt_path is None:
            continue

        pred = cv2.imread(str(pred_path), cv2.IMREAD_UNCHANGED)
        gt = cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED)
        if pred is None or gt is None:
            continue

        if pred.shape != gt.shape:
            gt = cv2.resize(gt, (pred.shape[1], pred.shape[0]), interpolation=cv2.INTER_NEAREST)

        pred_roi = pred[ROI_ROWS[0]:ROI_ROWS[1], ROI_COLS[0]:ROI_COLS[1]]
        gt_roi = gt[ROI_ROWS[0]:ROI_ROWS[1], ROI_COLS[0]:ROI_COLS[1]]

        valid = (
            np.isfinite(gt_roi)
            & np.isfinite(pred_roi)
            & (gt_roi >= MIN_VALID_DEPTH)
            & (gt_roi <= MAX_VALID_DEPTH)
            & (pred_roi > 0.0)
        )
        if np.count_nonzero(valid) == 0:
            continue

        p = pred_roi[valid].astype(np.float64)
        g = gt_roi[valid].astype(np.float64)
        abs_err = np.abs(p - g)
        ratio = np.maximum(p / g, g / p)

        metrics_list.append({
            "mae": float(np.mean(abs_err)),
            "rmse": float(np.sqrt(np.mean((p - g) ** 2))),
            "abs_rel": float(np.mean(abs_err / g)),
            "delta_1": float(np.mean(ratio < 1.25) * 100.0),
        })
        sampled_errors.append(abs_err[::25])

    if not metrics_list:
        return None, np.array([])

    all_err = np.concatenate(sampled_errors)
    summary = {
        "matched_images": len(metrics_list),
        "MAE [m]": round(float(np.mean([m["mae"] for m in metrics_list])), 4),
        "RMSE [m]": round(float(np.mean([m["rmse"] for m in metrics_list])), 4),
        "AbsRel": round(float(np.mean([m["abs_rel"] for m in metrics_list])), 4),
        "Median Err [m]": round(float(np.median(all_err)), 4),
        "delta < 1.25 [%]": round(float(np.mean([m["delta_1"] for m in metrics_list])), 2),
    }
    return summary, all_err


def save_visual_comparison_panel(gt_index: dict[tuple[str, str], Path], save_path: Path):
    """Generuje planszę porównawczą (RGB, GT, SGBM oraz 4 modele MDE) do readme.md."""
    sample_tif = next(DIR_DEPTH_MAPS.glob("unidepthv2/*/left_*.tif"), None)
    if sample_tif is None:
        return

    seq_name = sample_tif.parent.name
    stem = sample_tif.stem
    ts = extract_timestamp(stem)

    rgb_path = DIR_IMAGES / seq_name / f"{stem}.png"
    gt_path = gt_index.get((seq_name, ts))
    if not rgb_path.exists() or gt_path is None:
        return

    rgb = cv2.cvtColor(cv2.imread(str(rgb_path)), cv2.COLOR_BGR2RGB)
    gt = cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED).astype(np.float32)

    panels = [("Obraz wejściowy RGB", rgb, True), ("Ground Truth", gt, False)]
    candidates = [
        ("sgbm", "StereoSGBM (OpenCV)"),
        ("unidepthv2", "UniDepth v2"),
        ("depth_anything_v2_corrected", "Depth Anything V2 (po korekcji)"),
        ("depth_pro", "Depth Pro (FP16)"),
        ("metric3d_convnext_large_corrected", "Metric3D (po korekcji)"),
    ]

    for folder_name, title in candidates:
        p = DIR_DEPTH_MAPS / folder_name / seq_name / f"{stem}.tif"
        if not p.exists() and folder_name.endswith("_corrected"):
            p = DIR_DEPTH_MAPS / folder_name.replace("_corrected", "") / seq_name / f"{stem}.tif"
        if p.exists():
            d = cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float32)
            panels.append((title, d, False))

    n = len(panels)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4.2 * rows), dpi=150)
    axes = np.atleast_1d(axes).flatten()

    cmap = plt.get_cmap("turbo").copy()
    cmap.set_bad(color="black")
    im_ref = None

    for idx, ax in enumerate(axes):
        if idx >= n:
            ax.axis("off")
            continue
        title, img_data, is_rgb = panels[idx]
        if is_rgb:
            ax.imshow(img_data)
        else:
            masked = np.ma.masked_where((img_data < MIN_VALID_DEPTH) | (img_data > MAX_VALID_DEPTH), img_data)
            im_ref = ax.imshow(masked, cmap=cmap, vmin=MIN_VALID_DEPTH, vmax=MAX_VALID_DEPTH)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")

    if im_ref is not None:
        cbar = fig.colorbar(im_ref, ax=axes.tolist(), shrink=0.75, pad=0.02)
        cbar.set_label("Głębia [m]")

    plt.suptitle(f"Porównanie map głębi w jednej skali metrycznej ({seq_name} / {stem})", fontsize=12, fontweight="bold")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"Zapisano planszę wizualną do readme.md: {save_path}")


# ############################ GŁÓWNA PĘTLA ###################################
def main():
    DIR_EVAL_OUT.mkdir(parents=True, exist_ok=True)
    fx, base = load_stereo_params(PATH_CAMERA_YAML)
    print(f"Parametry stereo: fx = {fx:.4f} px, Base = {base:.6f} m\n")

    # 1. Obliczenie głębi metodą SGBM (Kamień milowy 3)
    print("=== KROK 1: Obliczanie map głębi metodą StereoSGBM ===")
    matcher = create_sgbm_matcher()
    sgbm_dir = DIR_DEPTH_MAPS / "sgbm"
    left_files = sorted(DIR_IMAGES.rglob("left_*.png"))
    sgbm_count = 0

    for left_path in left_files:
        right_path = left_path.with_name(left_path.name.replace("left_", "right_", 1))
        if not right_path.exists():
            continue

        seq_name = left_path.parent.name
        out_path = sgbm_dir / seq_name / f"{left_path.stem}.tif"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        left_img = cv2.imread(str(left_path), cv2.IMREAD_UNCHANGED)
        right_img = cv2.imread(str(right_path), cv2.IMREAD_UNCHANGED)
        if left_img is None or right_img is None:
            continue

        depth_sgbm = compute_sgbm_depth_map(left_img, right_img, matcher, fx, base)
        cv2.imwrite(str(out_path), depth_sgbm)
        sgbm_count += 1

    print(f"Wygenerowano {sgbm_count} map głębi StereoSGBM.\n")

    # 2. Liniowa korekcja skali MDE względem SGBM (Kamień milowy 4)
    print("=== KROK 2: Liniowa korekcja skali modeli MDE względem SGBM ===")
    for model_key, label in BASE_MODELS.items():
        raw_dir = DIR_DEPTH_MAPS / model_key
        if not raw_dir.exists():
            continue

        corr_dir = DIR_DEPTH_MAPS / f"{model_key}_corrected"
        slopes, intercepts = [], []

        for pred_path in sorted(raw_dir.rglob("left_*.tif")):
            seq_name = pred_path.parent.name
            sgbm_path = sgbm_dir / seq_name / pred_path.name
            if not sgbm_path.exists():
                continue

            mde_map = cv2.imread(str(pred_path), cv2.IMREAD_UNCHANGED)
            sgbm_map = cv2.imread(str(sgbm_path), cv2.IMREAD_UNCHANGED)
            if mde_map is None or sgbm_map is None:
                continue

            slope, intercept = fit_robust_linear_scale(mde_map, sgbm_map)
            slopes.append(slope)
            intercepts.append(intercept)

            corr_map = apply_linear_correction(mde_map, slope, intercept)
            out_corr_path = corr_dir / seq_name / pred_path.name
            out_corr_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_corr_path), corr_map)

        if slopes:
            print(
                f"  {label:<26} -> śr. slope = {np.mean(slopes):.3f}, "
                f"śr. intercept = {np.mean(intercepts):+.3f} m ({len(slopes)} obrazów)"
            )

    # 3. Ewaluacja zbiorcza 2D i wykres ECDF (przed vs po korekcji)
    print("\n=== KROK 3: Ewaluacja porównawcza 2D względem Ground Truth ===")
    gt_index = build_gt_index(DIR_GROUND_TRUTH)
    eval_candidates = [
        ("sgbm", "StereoSGBM (OpenCV)"),
        ("unidepthv2", "UniDepth v2 (raw)"),
        ("unidepthv2_corrected", "UniDepth v2 (SGBM corr.)"),
        ("depth_anything_v2", "Depth Anything V2 (raw)"),
        ("depth_anything_v2_corrected", "Depth Anything V2 (SGBM corr.)"),
        ("depth_pro", "Depth Pro (raw)"),
        ("depth_pro_corrected", "Depth Pro (SGBM corr.)"),
        ("metric3d_convnext_large", "Metric3D (raw)"),
        ("metric3d_convnext_large_corrected", "Metric3D (SGBM corr.)"),
    ]

    rows = []
    plt.figure(figsize=(10, 6.5), dpi=150)

    for folder_name, display_name in eval_candidates:
        folder_path = DIR_DEPTH_MAPS / folder_name
        if not folder_path.exists():
            continue

        summary, errors = evaluate_model_folder(folder_path, gt_index)
        if summary is None:
            continue

        rows.append({"Model": display_name, **summary})
        sorted_err = np.sort(errors)
        ecdf = np.arange(1, len(sorted_err) + 1) / float(len(sorted_err))
        linestyle = "--" if "(raw)" in display_name else "-"
        plt.plot(sorted_err, ecdf, linestyle=linestyle, linewidth=1.9, label=display_name)

    if rows:
        print("=" * 92)
        print(f"{'Model':<32} | {'Obrazy':>6} | {'MAE [m]':>8} | {'RMSE [m]':>8} | {'AbsRel':>7} | {'d<1.25':>7}")
        print("-" * 92)
        for r in rows:
            print(
                f"{r['Model']:<32} | {r['matched_images']:>6} | {r['MAE [m]']:>8.4f} | "
                f"{r['RMSE [m]']:>8.4f} | {r['AbsRel']:>7.4f} | {r['delta < 1.25 [%]']:>6.2f}%"
            )
        print("=" * 92)

        csv_path = DIR_EVAL_OUT / "metrics_sgbm_and_correction.csv"
        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nZapisano raport CSV: {csv_path}")

        plt.xlim(0.0, 0.50)
        plt.ylim(0.0, 1.0)
        plt.xlabel("Błąd bezwzględny głębi |pred - GT| [m]")
        plt.ylabel("Cumulative probability (ECDF)")
        plt.title("Wpływ liniowej korekcji SGBM na dokładność modeli MDE (ECDF 2D)")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend(loc="lower right", fontsize=8.5)
        plt.tight_layout()
        ecdf_path = DIR_EVAL_OUT / "ecdf_2d_before_after_correction.png"
        plt.savefig(ecdf_path)
        plt.close()
        print(f"Zapisano wykres ECDF 2D: {ecdf_path}")

    save_visual_comparison_panel(gt_index, DIR_EVAL_OUT / "visual_comparison_sample.png")


if __name__ == "__main__":
    main()