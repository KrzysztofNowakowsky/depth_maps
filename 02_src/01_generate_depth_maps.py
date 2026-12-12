import argparse
import csv
import platform
import re
import shutil
import subprocess
import time
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
import yaml

try:
    import psutil  # pomiar pamięci RAM procesu (opcjonalnie)
except ImportError:
    psutil = None


# ############################## KONFIGURACJA #################################
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DIR_IMAGES = PROJECT_ROOT / "01_input" / "images"
DIR_MODELS = PROJECT_ROOT / "01_input" / "models"
PATH_CAMERA_YAML = PROJECT_ROOT / "01_input" / "camera_data_for_stereorectified_images.yaml"
DIR_OUTPUT_DEPTH = PROJECT_ROOT / "03_output" / "depth_maps"
PATH_BENCHMARK_CSV = PROJECT_ROOT / "03_output" / "evaluation" / "benchmark.csv"

# Pierwsze klatki są wolniejsze (alokacja pamięci, kompilacja kerneli CUDA/CoreML),
# więc nie wliczamy ich do średniego czasu
WARMUP_FRAMES = 3

# Parametry ROI zgodne z kodem przykładowym
ROI_ROWS = (34, 918)
ROI_COLS = (88, 1270)

# Lista 4 rekomendowanych modeli z prezentacji
MODELS_CONFIG = {
    "unidepthv2": {
        "filename": "unidepthv2.onnx",
        "default_hw": (462, 616),
        "norm_type": "imagenet",
    },
    "depth_anything_v2": {
        "filename": "depth_anything_v2_vitl_indoor_dynamic.onnx",
        "default_hw": (518, 518),
        "norm_type": "imagenet",
        # Model "dynamic": zamiast rozciągać do 518x518, krótszy bok = 518 z zachowaniem
        # proporcji, oba boki zaokrąglone do wielokrotności 14 (rozmiar patcha ViT)
        "dynamic_short_side": 518,
        "multiple_of": 14,
        # Wersja "indoor" uczona na Hypersim (1024x768, fx = 886.81 px) nie zna ogniskowej kamery,
        # więc zwraca głębię "dla kamery Hypersim". Przy krótszym boku 518 px ta ogniskowa to
        # 886.81 * 518/768 = 598.1 px; głębię skalujemy przez f_nasza / f_Hypersim (jak w Metric3D).
        "train_focal": 886.81 * 518 / 768,
    },
    "depth_pro": {
        "filename": "model_fp16.onnx",
        "default_hw": (1536, 1536),
        "norm_type": "half",  # mean=0.5, std=0.5
    },
    "metric3d_convnext_large": {
        "filename": "metric3d_convnext_large.onnx",
        "default_hw": (616, 1064),
        # Ten ONNX sam normalizuje obraz (pierwsze węzły: Sub rgb_mean, Div rgb_std),
        # więc dostaje surowe piksele RGB 0-255. Podwójna normalizacja dawała rozmytą mapę.
        "norm_type": "raw255",
        "canonical_focal": 1000.0,  # przeliczenie głębi kanonicznej Metric3D na metryczną
        # Jak w oryginalnym Metric3D: jedna skala dla obu osi + dopełnienie pasami do 616x1064.
        # Rozciąganie obrazu dawałoby różne fx i fy, a wzór na głębię zakłada jedną ogniskową.
        "keep_aspect": True,
    },
}

# Dostawcy ONNX Runtime: "auto" = CUDA (NVIDIA), jeśli jest, w przeciwnym razie CPU.
# CoreML (GPU/ANE na Macu) tylko na żądanie (--provider coreml): dla dużych ViT bywa wolniejszy niż CPU.
AVAILABLE_PROVIDERS = ort.get_available_providers()
PROVIDER_NAMES = {
    "cuda": "CUDAExecutionProvider",
    "coreml": "CoreMLExecutionProvider",
    "cpu": "CPUExecutionProvider",
}


def resolve_providers(choice: str) -> list[str]:
    """Zwraca listę providerów ONNX Runtime dla wyboru auto/cuda/coreml/cpu."""
    if choice == "auto":
        choice = "cuda" if PROVIDER_NAMES["cuda"] in AVAILABLE_PROVIDERS else "cpu"
    wanted = PROVIDER_NAMES[choice]
    if wanted not in AVAILABLE_PROVIDERS:
        raise RuntimeError(f"Provider {wanted} niedostępny. Dostępne: {AVAILABLE_PROVIDERS}. "
                           f"Dla CUDA zainstaluj onnxruntime-gpu zamiast onnxruntime.")
    return [wanted] if wanted == PROVIDER_NAMES["cpu"] else [wanted, PROVIDER_NAMES["cpu"]]


def create_session(model_path: Path, providers: list[str]):
    """Tworzy sesję ONNX; przy błędzie optymalizatora grafu ponawia bez fuzji LayerNorm.

    Depth Pro FP16 wywraca się w onnxruntime 1.2x na SimplifiedLayerNormFusion
    ("Attempting to get index by a name which does not exist: InsertedPrecisionFreeCast...").
    Zwraca None, gdy modelu nie da się wczytać — wtedy pomijamy go zamiast przerywać cały przebieg.
    """
    try:
        return ort.InferenceSession(str(model_path), providers=providers)
    except Exception as err:  # noqa: BLE001 - onnxruntime rzuca własne typy wyjątków
        print(f"[UWAGA] Błąd inicjalizacji sesji: {str(err)[:200]}")
        print("        Ponawiam bez optymalizacji SimplifiedLayerNormFusion...")
    try:
        return ort.InferenceSession(str(model_path), providers=providers,
                                    disabled_optimizers=["SimplifiedLayerNormFusion"])
    except Exception as err:  # noqa: BLE001
        print(f"[POMINIĘTO] Nie udało się wczytać modelu {model_path.name}: {str(err)[:200]}")
        return None


def gpu_memory_used_mb() -> float | None:
    """Zajęta pamięć GPU NVIDIA [MB] z nvidia-smi (None, jeśli brak karty NVIDIA)."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
        return float(out.strip().splitlines()[0])
    except (subprocess.SubprocessError, ValueError, IndexError):
        return None


def device_name() -> str:
    """Krótka nazwa sprzętu do tabeli benchmarku."""
    if shutil.which("nvidia-smi"):
        try:
            return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                  capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        except (subprocess.SubprocessError, IndexError):
            pass
    if platform.system() == "Darwin":  # Mac: np. "Apple M4" zamiast samego "arm"
        try:
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True, timeout=10).stdout.strip() or "Mac"
        except subprocess.SubprocessError:
            pass
    return platform.processor() or platform.machine()


def save_benchmark_rows(rows: list[dict]):
    """Dopisuje wyniki do benchmark.csv, zastępując stare wiersze tego samego modelu na tym samym sprzęcie."""
    PATH_BENCHMARK_CSV.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if PATH_BENCHMARK_CSV.exists():
        with PATH_BENCHMARK_CSV.open(newline="", encoding="utf-8") as f:
            existing = list(csv.DictReader(f))
    new_keys = {(r["model"], r["provider"], r["device"]) for r in rows}
    merged = [r for r in existing if (r["model"], r["provider"], r["device"]) not in new_keys] + rows
    with PATH_BENCHMARK_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(merged)
    print(f"Zapisano benchmark: {PATH_BENCHMARK_CSV}")


# ########################### FUNKCJE POMOCNICZE ##############################
def load_focal_length_from_yaml(yaml_path: Path) -> float:
    """Wczytuje ogniskową Camera1.fx [px] z pliku camera_data_for_stereorectified_images.yaml."""
    fallback_fx = 556.254285
    if not yaml_path.exists():
        print(f"[UWAGA] Brak pliku YAML kamery: {yaml_path}. Używam domyślnego f = {fallback_fx} px.")
        return fallback_fx

    raw_text = yaml_path.read_text(encoding="utf-8", errors="ignore")
    cleaned_lines = [line for line in raw_text.splitlines() if not line.strip().startswith("%YAML")]
    data = yaml.safe_load("\n".join(cleaned_lines))

    if isinstance(data, dict):
        for key in ("Camera1.fx", "Camera.fx", "fx", "f", "focal_length"):
            if key in data:
                return float(data[key])

    print(f"[UWAGA] Nie znaleziono klucza ogniskowej w YAML. Używam f = {fallback_fx} px.")
    return fallback_fx


def get_model_input_hw(input_meta, cfg: dict, roi_h: int, roi_w: int) -> tuple[int, int]:
    """Odczytuje docelową wysokość i szerokość tensora z metadanych modelu ONNX.

    Przy dynamicznym wejściu i ustawionym 'dynamic_short_side' rozmiar liczony jest
    z proporcji ROI, żeby nie deformować obrazu.
    """
    shape = input_meta.shape
    if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
        return (shape[2], shape[3])

    short_side = cfg.get("dynamic_short_side")
    if short_side:
        mult = cfg.get("multiple_of", 1)
        scale = short_side / min(roi_h, roi_w)
        h = max(mult, round(roi_h * scale / mult) * mult)
        w = max(mult, round(roi_w * scale / mult) * mult)
        return (h, w)
    return cfg["default_hw"]


def preprocess_image(
    img_bgr: np.ndarray,
    input_h: int,
    input_w: int,
    norm_type: str = "imagenet",
    target_dtype=np.float32,
    keep_aspect: bool = False,
) -> tuple[np.ndarray, dict]:
    """Przygotowuje obraz wejściowy do formatu NCHW dla wybranej sieci ONNX.

    Zwraca tensor oraz informację o skalowaniu:
    - scale: skala obrazu względem ROI (przy keep_aspect jedna dla obu osi),
    - top, left, new_h, new_w: położenie właściwego obrazu wewnątrz tensora (bez pasów).
    """
    # Konwersja BGR -> RGB (sieci MDE były trenowane na obrazach RGB)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    x_full = img_rgb.astype(np.float32) / 255.0

    if norm_type == "raw255":
        # Model normalizuje wewnątrz: podajemy piksele 0-255 bez normalizacji
        x_full = img_rgb.astype(np.float32)
        mean = np.zeros(3, dtype=np.float32)
        std = np.ones(3, dtype=np.float32)
        pad_value = np.array([123.675, 116.28, 103.53], dtype=np.float32)  # średnia ImageNet 0-255
    elif norm_type == "half":
        mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        std = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        pad_value = mean
    else:
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        pad_value = mean

    src_h, src_w = img_rgb.shape[:2]
    if keep_aspect:
        scale = min(input_h / src_h, input_w / src_w)
        new_h, new_w = round(src_h * scale), round(src_w * scale)
        top, left = (input_h - new_h) // 2, (input_w - new_w) // 2
        resized = cv2.resize(x_full, (new_w, new_h), interpolation=cv2.INTER_AREA)
        # Pasy wypełnione średnią -> po normalizacji (naszej albo wewnątrz modelu) równe 0
        x = np.empty((input_h, input_w, 3), dtype=np.float32)
        x[:] = pad_value
        x[top:top + new_h, left:left + new_w] = resized
    else:
        scale = input_w / src_w
        new_h, new_w, top, left = input_h, input_w, 0, 0
        x = cv2.resize(x_full, (input_w, input_h), interpolation=cv2.INTER_CUBIC)

    x = (x - mean) / std
    x = np.transpose(x, (2, 0, 1))
    x = np.expand_dims(x, axis=0)
    resize_info = {"scale": scale, "top": top, "left": left, "new_h": new_h, "new_w": new_w}
    return x.astype(target_dtype), resize_info


def crop_padding(depth: np.ndarray, info: dict, input_h: int, input_w: int) -> np.ndarray:
    """Wycina z mapy głębi obszar bez pasów (uwzględnia wyjście w innej rozdzielczości niż wejście)."""
    sy, sx = depth.shape[0] / input_h, depth.shape[1] / input_w
    t, l = round(info["top"] * sy), round(info["left"] * sx)
    h, w = round(info["new_h"] * sy), round(info["new_w"] * sx)
    return depth[t:t + h, l:l + w]


def postprocess_output(
    model_key: str,
    onnx_output: list[np.ndarray],
    focal_px: float,
    scale: float,
) -> np.ndarray:
    """Wyciąga 2D mapę głębi w metrach z wyjścia konkretnego modelu ONNX."""
    raw = onnx_output[0]

    if model_key == "unidepthv2":
        # UniDepth zwraca (1, 3, H, W) jako współrzędne (X, Y, Z) -> kanał 2 to głębia Z
        if raw.ndim == 4 and raw.shape[1] >= 3:
            depth = raw[:, 2:3, :, :][0, 0]
        else:
            depth = np.squeeze(raw)
    else:
        depth = np.squeeze(raw)

    depth = depth.astype(np.float32)

    # Metric3D zwraca głębię w przestrzeni kamery kanonicznej (f = 1000 px).
    # Ogniskowa obrazu podanego do sieci = f kamery * skala obrazu (jedna dla obu osi).
    if model_key == "metric3d_convnext_large":
        canonical_f = MODELS_CONFIG[model_key]["canonical_focal"]
        scaled_focal = focal_px * scale
        depth = depth * (scaled_focal / canonical_f)

    # Depth Anything indoor: głębia liczona "dla kamery Hypersim" -> przeskalowanie ogniskowych
    elif model_key == "depth_anything_v2":
        depth = depth * (focal_px * scale / MODELS_CONFIG[model_key]["train_focal"])

    return depth


# ############################ GŁÓWNA PĘTLA ###################################
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inferencja map głębi MDE (ONNX) dla obrazów left_*.png")
    parser.add_argument("--step", type=int, default=1,
                        help="co która klatka w każdej sekwencji (np. 5 = co piąta); domyślnie wszystkie")
    parser.add_argument("--skip-existing", action="store_true",
                        help="pomiń klatki, dla których mapa głębi już istnieje (wznowienie przerwanego przebiegu)")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="maks. liczba klatek na sekwencję (np. 3 do szybkiego testu)")
    parser.add_argument("--models", nargs="+", choices=list(MODELS_CONFIG), default=list(MODELS_CONFIG),
                        help="które modele liczyć; domyślnie wszystkie 4")
    parser.add_argument("--provider", choices=["auto", *PROVIDER_NAMES], default="auto",
                        help="auto = CUDA jeśli jest, inaczej CPU; coreml = GPU/ANE na Macu")
    return parser.parse_args()


def select_frames(image_paths: list[Path], step: int, max_frames: int | None) -> list[Path]:
    """Wybiera co step-tą klatkę i najwyżej max_frames klatek osobno w każdej sekwencji."""
    by_seq: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(image_paths):
        by_seq[p.parent.name].append(p)

    selected = []
    for seq_name in sorted(by_seq):
        frames = by_seq[seq_name][::max(1, step)]
        if max_frames is not None:
            frames = frames[:max_frames]
        selected.extend(frames)
    return selected


def main():
    args = parse_args()
    providers = resolve_providers(args.provider)
    focal_px = load_focal_length_from_yaml(PATH_CAMERA_YAML)
    print(f"Odczytana ogniskowa kamery: {focal_px:.2f} px")
    print(f"Providery ONNX Runtime: {providers} (dostępne: {AVAILABLE_PROVIDERS})\n")
    benchmark_rows = []

    # Tylko lewa kamera: GT, pozy i SGBM odnoszą się do left_*, right_* podwajałoby czas i psuło parowanie
    all_paths = sorted(DIR_IMAGES.rglob("left_*.png"))
    if not all_paths:
        raise FileNotFoundError(f"Nie znaleziono plików left_*.png w {DIR_IMAGES}")
    image_paths = select_frames(all_paths, args.step, args.max_frames)
    print(f"Znaleziono łącznie {len(all_paths)} zdjęć w {DIR_IMAGES}; "
          f"do przetworzenia {len(image_paths)} (step={args.step}, max_frames={args.max_frames}).\n")

    roi_h = ROI_ROWS[1] - ROI_ROWS[0]
    roi_w = ROI_COLS[1] - ROI_COLS[0]

    for model_key, cfg in MODELS_CONFIG.items():
        if model_key not in args.models:
            continue
        model_path = DIR_MODELS / cfg["filename"]
        if not model_path.exists():
            print(f"[POMINIĘTO] Brak pliku modelu: {model_path}")
            continue

        print("=" * 70)
        print(f"MODEL: {model_key} ({cfg['filename']})")
        print("=" * 70)

        # Sesję ONNX tworzymy RAZ dla danego modelu
        gpu_mem_before = gpu_memory_used_mb()
        t_load = time.perf_counter()
        session = create_session(model_path, providers)
        if session is None:
            continue
        load_s = time.perf_counter() - t_load
        used_provider = session.get_providers()[0]
        print(f"Sesja załadowana w {load_s:.1f} s, provider: {used_provider}")
        inputs_meta = session.get_inputs()
        input_meta = inputs_meta[0]
        input_name = input_meta.name

        target_dtype = np.float16 if "float16" in input_meta.type else np.float32
        input_h, input_w = get_model_input_hw(input_meta, cfg, roi_h, roi_w)
        print(f"Wejście ONNX: name='{input_name}', shape={input_meta.shape}, dtype={input_meta.type} -> używane HW=({input_h}, {input_w})")
        for extra in inputs_meta[1:]:
            print(f"  Dodatkowe wejście: name='{extra.name}', shape={extra.shape}, dtype={extra.type}")
        print(f"  Wyjścia: {[(o.name, o.shape) for o in session.get_outputs()]}")

        t_start = time.perf_counter()
        infer_ms = []   # sam session.run (czas sieci)
        frame_ms = []   # cała klatka: wczytanie, przygotowanie, sieć, zapis
        gpu_mem_peak = gpu_mem_before
        n_done = 0

        for idx, img_path in enumerate(image_paths, start=1):
            t_frame = time.perf_counter()
            seq_name = img_path.parent.name
            out_dir = DIR_OUTPUT_DEPTH / model_key / seq_name
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / f"{img_path.stem}.tif"
            if args.skip_existing and out_file.exists():
                continue  # wznowienie przerwanego przebiegu (np. Depth Pro ~2 min/klatkę na CPU)

            image = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
            if image is None:
                print(f"  [BŁĄD] Nie można wczytać obrazu: {img_path}")
                continue

            if image.ndim == 2:
                image_color = np.stack((image, image, image), axis=-1)
            else:
                image_color = image[:, :, :3]

            image_roi = image_color[ROI_ROWS[0]:ROI_ROWS[1], ROI_COLS[0]:ROI_COLS[1], :]
            onnx_input, resize_info = preprocess_image(
                image_roi,
                input_h=input_h,
                input_w=input_w,
                norm_type=cfg["norm_type"],
                target_dtype=target_dtype,
                keep_aspect=cfg.get("keep_aspect", False),
            )

            feed_dict = {input_name: onnx_input}
            # Obsługa ewentualnego drugiego wejścia (f_px) w modelu Depth Pro.
            # Sieć widzi obraz przeskalowany z ROI, więc ogniskowa musi być w pikselach
            # obrazu wejściowego (f * skala), a nie w pikselach pełnego kadru.
            if len(inputs_meta) > 1:
                second_input = inputs_meta[1]
                second_dtype = np.float16 if "float16" in second_input.type else np.float32
                f_input = focal_px * resize_info["scale"]
                feed_dict[second_input.name] = np.array([f_input], dtype=second_dtype)

            t_infer = time.perf_counter()
            onnx_output = session.run(None, feed_dict)
            infer_time_ms = (time.perf_counter() - t_infer) * 1000.0

            # Diagnostyka (1. klatka): jeśli model sam szacuje ogniskową, porównaj ze znaną
            if idx == 1:
                for out_meta, out_val in zip(session.get_outputs(), onnx_output):
                    if "focal" in out_meta.name.lower() or "fov" in out_meta.name.lower():
                        print(f"  [INFO] {out_meta.name} = {np.asarray(out_val).ravel()[:1]} "
                              f"(znana ogniskowa w skali wejścia: {focal_px * resize_info['scale']:.1f} px)")
            depth_roi = postprocess_output(model_key, onnx_output, focal_px, resize_info["scale"])
            depth_roi = crop_padding(depth_roi, resize_info, input_h, input_w)

            # Dopasowanie rozdzielczości do wycinka ROI i osadzenie w pełnym kadrze
            depth_roi_resized = cv2.resize(depth_roi, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)
            depth_map = np.zeros(image_color.shape[:2], dtype=np.float32)
            depth_map[ROI_ROWS[0]:ROI_ROWS[1], ROI_COLS[0]:ROI_COLS[1]] = depth_roi_resized

            cv2.imwrite(str(out_file), depth_map)
            n_done += 1

            if n_done > WARMUP_FRAMES:  # licznik policzonych klatek, nie idx (działa też z --skip-existing)
                infer_ms.append(infer_time_ms)
                frame_ms.append((time.perf_counter() - t_frame) * 1000.0)
            if idx == WARMUP_FRAMES + 1 or idx % 20 == 0:
                mem = gpu_memory_used_mb()
                if mem is not None and (gpu_mem_peak is None or mem > gpu_mem_peak):
                    gpu_mem_peak = mem

            if idx % 20 == 0 or idx == len(image_paths):
                print(f"  Przetworzono {idx}/{len(image_paths)} zdjęć...")

        elapsed = time.perf_counter() - t_start
        print(f"Zakończono model '{model_key}' w {elapsed:.2f} s (śr. {elapsed / len(image_paths):.3f} s/obraz).")

        if infer_ms:
            ram_mb = psutil.Process().memory_info().rss / 2**20 if psutil else None
            gpu_mb = (gpu_mem_peak - gpu_mem_before) if (gpu_mem_peak is not None and gpu_mem_before is not None) else None
            row = {
                "model": model_key,
                "provider": used_provider.replace("ExecutionProvider", ""),
                "device": device_name(),
                "input_hw": f"{input_h}x{input_w}",
                "frames_timed": len(infer_ms),
                "infer_mean_ms": round(float(np.mean(infer_ms)), 1),
                "infer_median_ms": round(float(np.median(infer_ms)), 1),
                "infer_p90_ms": round(float(np.percentile(infer_ms, 90)), 1),
                "frame_mean_ms": round(float(np.mean(frame_ms)), 1),
                "fps_infer": round(1000.0 / float(np.mean(infer_ms)), 2),
                "session_load_s": round(load_s, 1),
                "ram_process_mb": round(ram_mb) if ram_mb is not None else "",
                "gpu_mem_model_mb": round(gpu_mb) if gpu_mb is not None else "",
            }
            benchmark_rows.append(row)
            print(f"  Benchmark: sieć {row['infer_mean_ms']} ms/klatkę ({row['fps_infer']} FPS), "
                  f"cała klatka {row['frame_mean_ms']} ms\n")
        else:
            print(f"  [UWAGA] Za mało klatek do benchmarku (pierwsze {WARMUP_FRAMES} to rozgrzewka).\n")

        del session  # zwolnienie pamięci GPU przed kolejnym modelem

    if benchmark_rows:
        save_benchmark_rows(benchmark_rows)


if __name__ == "__main__":
    main()