import csv
import re
from pathlib import Path
import cv2
import laspy
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import yaml


# ############################## KONFIGURACJA #################################
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DIR_INPUT = PROJECT_ROOT / "01_input"
DIR_IMAGES = DIR_INPUT / "images"
DIR_TRANSFORMS = DIR_INPUT / "transformation_to_ground_truth"
PATH_CAMERA_YAML = DIR_INPUT / "camera_data_for_stereorectified_images.yaml"

DIR_DEPTH_MAPS = PROJECT_ROOT / "03_output" / "depth_maps"
DIR_TSDF_OUT = PROJECT_ROOT / "03_output" / "tsdf_meshes"
DIR_C2C_CLOUDS_OUT = PROJECT_ROOT / "03_output" / "point_clouds_c2c"
DIR_EVAL_OUT = PROJECT_ROOT / "03_output" / "evaluation"

# Parametry TSDF zgodne ze slajdem 19 prezentacji
DEPTH_SCALE = 1.0
DEPTH_TRUNC = 7.0
MIN_DEPTH = 0.4
VOXEL_LENGTH = 0.02
SDF_TRUNC = 0.08

ROI_ROWS = (34, 918)
ROI_COLS = (88, 1270)

# Modele do rekonstrukcji TSDF i ewaluacji 3D C2C
MODELS_TO_EVALUATE = {
    "unidepthv2": "UniDepth v2 (raw)",
    "unidepthv2_corrected": "UniDepth v2 (SGBM corr.)",
    "depth_anything_v2": "Depth Anything V2 (raw)",
    "depth_anything_v2_corrected": "Depth Anything V2 (SGBM corr.)",
    "depth_pro": "Depth Pro (raw)",
    "depth_pro_corrected": "Depth Pro (SGBM corr.)",
    "metric3d_convnext_large": "Metric3D (raw)",
    "metric3d_convnext_large_corrected": "Metric3D (SGBM corr.)",
    "sgbm": "StereoSGBM (OpenCV)",
}


# ########################### FUNKCJE POMOCNICZE ##############################
def load_camera_intrinsics(yaml_path: Path) -> dict[str, float]:
    """Wczytuje parametry wewnętrzne lewej kamery po rektyfikacji stereo."""
    params = {
        "width": 1280,
        "height": 960,
        "fx": 556.254285,
        "fy": 556.254285,
        "cx": 624.186310,
        "cy": 479.549637,
    }
    if not yaml_path.exists():
        print(f"[UWAGA] Brak pliku YAML {yaml_path}. Używam parametrów z kodu: {params}")
        return params

    raw_text = yaml_path.read_text(encoding="utf-8", errors="ignore")
    cleaned = "\n".join(line for line in raw_text.splitlines() if not line.strip().startswith("%YAML"))
    data = yaml.safe_load(cleaned)
    data = data if isinstance(data, dict) else {}

    key_map = {
        "width": ("Camera.width", int),
        "height": ("Camera.height", int),
        "fx": ("Camera1.fx", float),
        "fy": ("Camera1.fy", float),
        "cx": ("Camera1.cx", float),
        "cy": ("Camera1.cy", float),
    }
    missing = []
    for name, (key, cast) in key_map.items():
        if key in data:
            params[name] = cast(data[key])
        else:
            missing.append(key)

    print(f"Parametry kamery: {params}")
    if missing:
        print(f"[UWAGA] Brak kluczy {missing} w YAML, użyto wartości z kodu. Dostępne klucze: {sorted(data.keys())}")
    return params


def extract_timestamp(filename_stem: str) -> str:
    match = re.search(r"(\d+_\d+)", filename_stem)
    return match.group(1) if match else filename_stem


def build_transform_index(transforms_root: Path) -> dict[tuple[str, str], Path]:
    """Indeksuje pliki transformacji po parze (sekwencja, znacznik_czasu)."""
    index = {}
    for p in transforms_root.rglob("*"):
        if p.is_file():
            index[(p.parent.name, extract_timestamp(p.stem))] = p
    return index


def load_transform_matrix(pose_path: Path) -> np.ndarray | None:
    """
    Wczytuje macierz transformacji 4x4 T_w_c (z układu kamery do układu Ground Truth).
    Obsługuje zapis macierzowy (4x4 lub 3x4) oraz wektor translacji + kwaternion (slajd 16).
    """
    if pose_path.suffix.lower() == ".npy":
        arr = np.load(pose_path).astype(np.float64)
        if arr.shape == (4, 4):
            return arr
        if arr.shape == (3, 4):
            T = np.eye(4, dtype=np.float64)
            T[:3, :] = arr
            return T

    text = pose_path.read_text(encoding="utf-8", errors="ignore")

    # Format AGH VisualDepth (readme RODBUK, folder 07): nagłówek "x,y,z,qw,qx,qy,qz",
    # czyli kwaternion "scalar first". Kolejność kolumn bierzemy z nagłówka, bo
    # pomylenie qw z qx daje całkowicie zły obrót kamery.
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 2 and re.search(r"[a-zA-Z]", lines[0]):
        header = [h.strip().lower() for h in re.split(r"[,;\s]+", lines[0]) if h.strip()]
        values = [float(v) for v in re.split(r"[,;\s]+", lines[1]) if v.strip()]
        col = dict(zip(header, values))
        if {"x", "y", "z", "qw", "qx", "qy", "qz"} <= col.keys():
            # scipy oczekuje kolejności [qx, qy, qz, qw] (scalar last)
            rot = Rotation.from_quat([col["qx"], col["qy"], col["qz"], col["qw"]]).as_matrix()
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = rot
            T[:3, 3] = [col["x"], col["y"], col["z"]]
            return T

    # Wyciągnięcie wszystkich liczb zmiennoprzecinkowych z pliku tekstowego / YAML / CSV
    nums = [float(x) for x in re.findall(r"[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+", text)]

    if len(nums) == 16:
        return np.array(nums, dtype=np.float64).reshape(4, 4)

    if len(nums) == 12:
        T = np.eye(4, dtype=np.float64)
        T[:3, :] = np.array(nums, dtype=np.float64).reshape(3, 4)
        return T

    # Format [tx, ty, tz, qx, qy, qz, qw] lub [timestamp, tx, ty, tz, qx, qy, qz, qw]
    if len(nums) in (7, 8):
        vals = nums[-7:]
        tx, ty, tz, qx, qy, qz, qw = vals
        rot = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = rot
        T[:3, 3] = [tx, ty, tz]
        return T

    return None


def find_and_load_las_cloud(input_dir: Path) -> cKDTree:
    """Wyszukuje plik .las w 01_input i buduje drzewo KD-tree do szybkiego obliczania C2C."""
    las_files = sorted(input_dir.rglob("*.las"))
    if not las_files:
        raise FileNotFoundError(
            f"Nie znaleziono pliku .las w {input_dir}. Umieść plik ground_truth_point_cloud.las w folderze 01_input/."
        )

    las_path = las_files[0]
    print(f"Wczytywanie chmury punktów Ground Truth z pliku: {las_path} ...")
    # Chmura ma ~145 mln punktów: laspy.read + vstack + astype robiły kilka kopii po 3.5 GB
    # (szczyt ~12 GB). Wczytujemy kawałkami do jednej z góry zaalokowanej tablicy float64,
    # a cKDTree buduje indeks bez kopiowania danych (copy_data=False).
    with laspy.open(str(las_path)) as reader:
        n_points = reader.header.point_count
        gt_xyz = np.empty((n_points, 3), dtype=np.float64)
        start = 0
        for chunk in reader.chunk_iterator(10_000_000):
            end = start + len(chunk)
            gt_xyz[start:end, 0] = chunk.x
            gt_xyz[start:end, 1] = chunk.y
            gt_xyz[start:end, 2] = chunk.z
            start = end
    print(f"Wczytano {n_points:,} punktów referencyjnych. Budowanie indeksu przestrzennego cKDTree...")
    return cKDTree(gt_xyz, copy_data=False, balanced_tree=False, compact_nodes=False)


def depth_to_world_points(
    depth_map: np.ndarray,
    cam: dict[str, float],
    T_w_c: np.ndarray,
    pixel_stride: int = 4,
) -> np.ndarray:
    """
    Kamienie milowe A1-A2 (slajdy 11 i 14-15):
    Przelicza mapę głębi na chmurę punktów 3D w układzie kamery,
    a następnie transformuje ją macierzą T_w_c do układu Ground Truth.
    """
    roi_mask = np.zeros_like(depth_map, dtype=bool)
    roi_mask[ROI_ROWS[0]:ROI_ROWS[1]:pixel_stride, ROI_COLS[0]:ROI_COLS[1]:pixel_stride] = True

    valid = (
        roi_mask
        & np.isfinite(depth_map)
        & (depth_map >= MIN_DEPTH)
        & (depth_map <= DEPTH_TRUNC)
    )
    rows, cols = np.where(valid)
    if len(rows) == 0:
        return np.empty((0, 3), dtype=np.float64)

    d = depth_map[rows, cols].astype(np.float64)
    X_c = ((cols - cam["cx"]) / cam["fx"]) * d
    Y_c = ((rows - cam["cy"]) / cam["fy"]) * d
    Z_c = d

    pts_cam = np.stack([X_c, Y_c, Z_c], axis=-1)
    pts_hom = np.hstack([pts_cam, np.ones((len(pts_cam), 1), dtype=np.float64)])
    pts_world = (T_w_c @ pts_hom.T).T[:, :3]
    return pts_world


def save_colored_c2c_ply(points: np.ndarray, distances: np.ndarray, save_path: Path, max_err_vis: float = 0.30):
    """Zapisuje chmurę punktów 3D pokolorowaną odległością C2C (do wizualizacji w CloudCompare)."""
    if len(points) == 0:
        return
    norm_err = np.clip(distances / max_err_vis, 0.0, 1.0)
    colors_rgba = plt.get_cmap("turbo")(norm_err)
    colors_rgb = colors_rgba[:, :3]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors_rgb)
    o3d.io.write_point_cloud(str(save_path), pcd)


# ############################ GŁÓWNA PĘTLA ###################################
def main():
    DIR_TSDF_OUT.mkdir(parents=True, exist_ok=True)
    DIR_C2C_CLOUDS_OUT.mkdir(parents=True, exist_ok=True)
    DIR_EVAL_OUT.mkdir(parents=True, exist_ok=True)

    cam = load_camera_intrinsics(PATH_CAMERA_YAML)
    # Macierz K dla tensorowego API Open3D (VoxelBlockGrid)
    intrinsics = o3d.core.Tensor(
        [[cam["fx"], 0.0, cam["cx"]], [0.0, cam["fy"], cam["cy"]], [0.0, 0.0, 1.0]],
        o3d.core.float64,
    )
    transform_index = build_transform_index(DIR_TRANSFORMS)
    if not transform_index:
        raise FileNotFoundError(f"Brak plików transformacji w {DIR_TRANSFORMS}")
    print(f"Zaindeksowano {len(transform_index)} plików transformacji do układu Ground Truth.")

    gt_kdtree = find_and_load_las_cloud(DIR_INPUT)

    c2c_summary_rows = []
    plt.figure(figsize=(9.5, 6.2), dpi=150)

    for model_key, display_name in MODELS_TO_EVALUATE.items():
        model_dir = DIR_DEPTH_MAPS / model_key
        if not model_dir.exists():
            continue

        print(f"\n--- Przetwarzanie 3D (TSDF + C2C): {display_name} ---")
        seq_dirs = sorted([d for d in model_dir.iterdir() if d.is_dir()])

        all_c2c_distances = []
        matched_frames = 0

        for seq_dir in seq_dirs:
            seq_name = seq_dir.name
            depth_files = sorted(seq_dir.glob("left_*.tif"))  # right_* z pozami lewej kamery rozmywa TSDF
            if not depth_files:
                continue

            # Kamień milowy 5: fuzja TSDF (slajdy 19-20)
            # ScalableTSDFVolume (stare API) w open3d 0.20 zwracał pusty mesh nawet dla
            # poprawnych danych, dlatego używamy tensorowego VoxelBlockGrid (te same parametry).
            volume = o3d.t.geometry.VoxelBlockGrid(
                attr_names=("tsdf", "weight", "color"),
                attr_dtypes=(o3d.core.float32, o3d.core.float32, o3d.core.float32),
                attr_channels=((1), (1), (3)),
                voxel_size=VOXEL_LENGTH,
                block_resolution=16,
                block_count=10000,  # tablica rośnie sama; ~7.6 tys. bloków dla 84 klatek SGBM
                device=o3d.core.Device("CPU:0"),
            )

            seq_points_vis = []
            seq_dists_vis = []
            integrated_in_seq = 0

            # Liczniki pominiętych klatek: ciche pomijanie ukrywałoby np. zły format pliku pozy
            skipped = {"brak pozy": 0, "nieczytelna poza": 0, "nieczytelna mapa": 0}

            for depth_path in depth_files:
                ts = extract_timestamp(depth_path.stem)
                pose_path = transform_index.get((seq_name, ts))
                if pose_path is None:
                    skipped["brak pozy"] += 1
                    continue

                T_w_c = load_transform_matrix(pose_path)
                if T_w_c is None:
                    if skipped["nieczytelna poza"] == 0:
                        print(f"  [UWAGA] Nie rozpoznano formatu pozy: {pose_path.name}")
                    skipped["nieczytelna poza"] += 1
                    continue

                depth_map = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
                if depth_map is None:
                    skipped["nieczytelna mapa"] += 1
                    continue

                depth_clean = depth_map.astype(np.float32)
                depth_clean[~np.isfinite(depth_clean)] = 0.0
                depth_clean[depth_clean <= MIN_DEPTH] = 0.0

                # Wczytanie obrazu wejściowego dla tekstury mesha TSDF
                rgb_path = DIR_IMAGES / seq_name / f"{depth_path.stem}.png"
                if rgb_path.exists():
                    img_bgr = cv2.imread(str(rgb_path))
                    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                else:
                    img_rgb = np.full((cam["height"], cam["width"], 3), 180, dtype=np.uint8)

                depth_t = o3d.t.geometry.Image(o3d.core.Tensor(depth_clean))
                color_t = o3d.t.geometry.Image(o3d.core.Tensor(img_rgb.astype(np.float32) / 255.0))

                # Slajd 20: Open3D wymaga transformacji odwrotnej T_c_w = inv(T_w_c)
                T_c_w = o3d.core.Tensor(np.linalg.inv(T_w_c), o3d.core.float64)
                blocks = volume.compute_unique_block_coordinates(
                    depth_t, intrinsics, T_c_w, DEPTH_SCALE, DEPTH_TRUNC
                )
                volume.integrate(
                    blocks, depth_t, color_t, intrinsics, intrinsics, T_c_w,
                    DEPTH_SCALE, DEPTH_TRUNC, SDF_TRUNC / VOXEL_LENGTH,
                )
                integrated_in_seq += 1
                matched_frames += 1

                # Kamienie milowe A1-A3: projekcja 3D, transformacja do GT i odległość C2C
                pts_world = depth_to_world_points(depth_clean, cam, T_w_c, pixel_stride=4)
                if len(pts_world) > 0:
                    dists, _ = gt_kdtree.query(pts_world, workers=-1)
                    all_c2c_distances.append(dists)
                    # Zachowanie co 4. punktu do zapisu wizualnej chmury błędów C2C
                    seq_points_vis.append(pts_world[::4])
                    seq_dists_vis.append(dists[::4])

            print(f"  {seq_name}: zintegrowano {integrated_in_seq}/{len(depth_files)} klatek, pominięto: {skipped}")

            if integrated_in_seq > 0:
                # Domyślny próg wagi 3.0 wymaga >3 obserwacji voxela; przy kilku klatkach
                # (tryb --test) mesh byłby pusty, więc obniżamy próg do n-1.
                weight_thr = float(min(3.0, max(1.0, integrated_in_seq - 1)))
                mesh = volume.extract_triangle_mesh(weight_threshold=weight_thr).to_legacy()
                mesh.compute_vertex_normals()
                mesh_path = DIR_TSDF_OUT / f"{model_key}_{seq_name}.ply"
                o3d.io.write_triangle_mesh(str(mesh_path), mesh)

            if seq_points_vis:
                c2c_ply_path = DIR_C2C_CLOUDS_OUT / f"{model_key}_{seq_name}_c2c_error.ply"
                save_colored_c2c_ply(
                    np.vstack(seq_points_vis),
                    np.concatenate(seq_dists_vis),
                    c2c_ply_path,
                )

        if not all_c2c_distances:
            print(f"  [UWAGA] Nie udało się dopasować poz do map głębi dla modelu '{model_key}'.")
            continue

        c2c_all = np.concatenate(all_c2c_distances)
        # Odfiltrowanie skrajnych odbić okiennych (> 1.5 m) do stabilnych statystyk średnich
        c2c_inliers = c2c_all[c2c_all <= 1.5]

        row = {
            "Model": display_name,
            "Klatki_3D": matched_frames,
            "C2C_MAE [m]": round(float(np.mean(c2c_inliers)), 4),
            "C2C_RMSE [m]": round(float(np.sqrt(np.mean(c2c_inliers ** 2))), 4),
            "C2C_Mediana [m]": round(float(np.median(c2c_all)), 4),
            "C2C_P90 [m]": round(float(np.percentile(c2c_all, 90)), 4),
            "Punkty < 5 cm [%]": round(float(np.mean(c2c_all < 0.05) * 100.0), 2),
            "Punkty < 10 cm [%]": round(float(np.mean(c2c_all < 0.10) * 100.0), 2),
        }
        c2c_summary_rows.append(row)

        # Wykres ECDF chmur punktów wzorowany dokładnie na slajdzie 22
        sample_ecdf = c2c_all[::10] if len(c2c_all) > 200000 else c2c_all
        sorted_d = np.sort(sample_ecdf)
        ecdf = np.arange(1, len(sorted_d) + 1) / float(len(sorted_d))
        plt.plot(sorted_d, ecdf, linewidth=2.0, label=display_name)

    if c2c_summary_rows:
        print("\n" + "=" * 98)
        print(
            f"{'Model':<32} | {'Klatki':>6} | {'C2C MAE':>8} | {'C2C Med.':>8} | "
            f"{'P90 [m]':>8} | {'<5 cm':>7} | {'<10 cm':>7}"
        )
        print("-" * 98)
        for r in c2c_summary_rows:
            print(
                f"{r['Model']:<32} | {r['Klatki_3D']:>6} | {r['C2C_MAE [m]']:>8.4f} | "
                f"{r['C2C_Mediana [m]']:>8.4f} | {r['C2C_P90 [m]']:>8.4f} | "
                f"{r['Punkty < 5 cm [%]']:>6.2f}% | {r['Punkty < 10 cm [%]']:>6.2f}%"
            )
        print("=" * 98)

        csv_path = DIR_EVAL_OUT / "c2c_3d_summary.csv"
        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(c2c_summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(c2c_summary_rows)
        print(f"\nZapisano podsumowanie C2C 3D: {csv_path}")

        plt.xlim(0.0, 0.30)
        plt.ylim(0.0, 1.0)
        plt.xlabel("error [m]")
        plt.ylabel("Cumulative probability")
        plt.title("Ewaluacja chmur punktów 3D względem skanu Ground Truth (.las) - ECDF")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend(loc="lower right", fontsize=8.5)
        plt.tight_layout()
        ecdf_3d_path = DIR_EVAL_OUT / "ecdf_c2c_3d.png"
        plt.savefig(ecdf_3d_path)
        plt.close()
        print(f"Zapisano wykres ECDF 3D (wzorowany na slajdzie 22): {ecdf_3d_path}")


if __name__ == "__main__":
    main()