"""
Uruchamia cały potok jedną komendą (dla osoby z kartą NVIDIA):

    python run_gpu.py              # pełny przebieg: 01 -> 02 -> 03 -> 04 + paczka zip
    python run_gpu.py --test       # szybki test: 3 klatki na sekwencję, bez TSDF
    python run_gpu.py --step 3     # co 3. klatka (szybciej, TSDF i tak wystarczy)

Przed startem sprawdza, czy są dane wejściowe i czy ONNX Runtime widzi CUDA.
Na końcu pakuje wyniki do 03_output/wyniki_<data>.zip, żeby łatwo je przesłać.
Działa na Windows, Linux i macOS (to skrypt Pythona, a nie .sh/.bat).
"""
import argparse
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "02_src"
INPUT = ROOT / "01_input"
OUTPUT = ROOT / "03_output"

REQUIRED_INPUTS = [
    INPUT / "images",
    INPUT / "ground_truth",
    INPUT / "models",
    INPUT / "transformation_to_ground_truth",
    INPUT / "camera_data_for_stereorectified_images.yaml",
]
MODEL_FILES = [
    "unidepthv2.onnx",
    "depth_anything_v2_vitl_indoor_dynamic.onnx",
    "model_fp16.onnx",
    "metric3d_convnext_large.onnx",
]


def check_inputs(need_las: bool) -> bool:
    ok = True
    for p in REQUIRED_INPUTS:
        if not p.exists():
            print(f"[BRAK] {p.relative_to(ROOT)}")
            ok = False
    for name in MODEL_FILES:
        if not (INPUT / "models" / name).exists():
            print(f"[BRAK] 01_input/models/{name} (ten model zostanie pominięty)")
    n_left = len(list((INPUT / "images").rglob("left_*.png"))) if (INPUT / "images").exists() else 0
    print(f"Obrazy left_*.png: {n_left}")
    if n_left == 0:
        ok = False
    if need_las and not list(INPUT.rglob("*.las")):
        print("[BRAK] 01_input/ground_truth_point_cloud.las (potrzebny do C2C w kroku 04)")
        ok = False
    return ok


def check_cuda(allow_cpu: bool) -> bool:
    import onnxruntime as ort
    providers = ort.get_available_providers()
    print(f"ONNX Runtime {ort.__version__}, providery: {providers}")
    if "CUDAExecutionProvider" in providers:
        return True
    print("[UWAGA] Brak CUDAExecutionProvider. Zainstaluj onnxruntime-gpu zamiast onnxruntime:\n"
          "        pip uninstall -y onnxruntime && pip install onnxruntime-gpu")
    return allow_cpu


def run_step(name: str, script: str, extra_args: list[str]) -> float:
    print("\n" + "#" * 70 + f"\n# {name}\n" + "#" * 70, flush=True)
    t0 = time.perf_counter()
    subprocess.run([sys.executable, str(SRC / script), *extra_args], cwd=ROOT, check=True)
    dt = time.perf_counter() - t0
    print(f"[OK] {name}: {dt / 60:.1f} min", flush=True)
    return dt


def pack_results(depth_every: int) -> Path:
    """Pakuje wyniki. Mapy głębi (ok. 5 MB/klatkę) tylko co depth_every-tą klatkę, żeby zip dało się przesłać."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    zip_path = OUTPUT / f"wyniki_{stamp}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder in ["evaluation", "tsdf_meshes", "point_clouds_c2c"]:
            for f in (OUTPUT / folder).rglob("*"):
                if f.is_file():
                    zf.write(f, f.relative_to(OUTPUT))
        for seq_dir in sorted(p for p in (OUTPUT / "depth_maps").glob("*/*") if p.is_dir()):
            for f in sorted(seq_dir.glob("*.tif"))[::depth_every]:
                zf.write(f, f.relative_to(OUTPUT))
    print(f"\nSpakowano wyniki: {zip_path} ({zip_path.stat().st_size / 2**20:.0f} MB)")
    return zip_path


def main():
    parser = argparse.ArgumentParser(description="Cały potok map głębi jedną komendą")
    parser.add_argument("--test", action="store_true", help="szybki test: 3 klatki na sekwencję, bez TSDF")
    parser.add_argument("--step", type=int, default=1, help="co która klatka (domyślnie każda)")
    parser.add_argument("--skip-tsdf", action="store_true", help="pomiń krok 04 (TSDF + C2C)")
    parser.add_argument("--allow-cpu", action="store_true", help="licz nawet bez CUDA (bardzo wolno)")
    parser.add_argument("--no-zip", action="store_true", help="nie pakuj wyników do zip")
    parser.add_argument("--zip-all-depth", action="store_true",
                        help="pakuj wszystkie mapy głębi (domyślnie co 10., bo pełne to kilka-kilkanaście GB)")
    args = parser.parse_args()

    skip_tsdf = args.skip_tsdf or args.test
    if not check_inputs(need_las=not skip_tsdf):
        sys.exit("\nUzupełnij 01_input/ według drzewa z readme i uruchom ponownie.")
    if not check_cuda(args.allow_cpu):
        sys.exit("\nPrzerwano: brak CUDA. Użyj --allow-cpu, jeśli na pewno chcesz liczyć na CPU.")

    gen_args = ["--step", str(args.step)]
    if args.test:
        gen_args += ["--max-frames", "3"]

    times = {}
    times["01 inferencja MDE + benchmark"] = run_step("01 inferencja MDE + benchmark", "01_generate_depth_maps.py", gen_args)
    times["02 ewaluacja 2D vs GT"] = run_step("02 ewaluacja 2D vs GT", "02_evaluate_vs_ground_truth.py", [])
    times["03 SGBM + korekcja liniowa"] = run_step("03 SGBM + korekcja liniowa", "03_sgbm_and_linear_correction.py", [])
    if not skip_tsdf:
        times["04 TSDF + C2C"] = run_step("04 TSDF + C2C", "04_tsdf_fusion_and_c2c_eval.py", [])

    print("\n" + "=" * 70 + "\nPODSUMOWANIE CZASU")
    for name, dt in times.items():
        print(f"  {name:<35} {dt / 60:6.1f} min")

    if not args.no_zip:
        pack_results(depth_every=1 if args.zip_all_depth else 10)
    print("\nGotowe. Wyślij zip (Drive/OneDrive) i commitnij 03_output/evaluation/benchmark.csv.")


if __name__ == "__main__":
    main()
