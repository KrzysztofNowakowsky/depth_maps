# Estymacja map głębi i rekonstrukcja 3D scen wewnętrznych

Repozytorium zawiera kompletny potok przetwarzania obrazów do wyznaczania metrycznych map głębi, ich liniowej kalibracji, rekonstrukcji przestrzennej metodą TSDF oraz ewaluacji dokładności 2D i 3D względem danych referencyjnych (Ground Truth).

Projekt obejmuje implementację i porównanie czterech sieci głębokich monokularnej estymacji głębi (MDE) oraz klasycznego dopasowania stereoskopowego (StereoSGBM) na zbiorze danych zarejestrowanym w pomieszczeniu (*Students' Room*).

---

## Wykorzystane metody i modele

* **UniDepth v2** (`unidepthv2.onnx`) – metryczna estymacja głębi z pojedynczego obrazu z wykorzystaniem kanału współrzędnej $Z$.
* **Depth Anything V2** (`depth_anything_v2_vitl_indoor_dynamic.onnx`) – sieć oparta na architekturze ViT-Large dostrojona do scen wewnętrznych.
* **Depth Pro** (`model_fp16.onnx`) – wysokorozdzielcza sieć MDE wykorzystująca ogniskową kamery do estymacji skali metrycznej.
* **Metric3D** (`metric3d_convnext_large.onnx`) – architektura ConvNeXt-Large ze skalowaniem głębi kanonicznej do układu metrycznego na podstawie ogniskowej kamery.
* **StereoSGBM** (`OpenCV`) – wyznaczanie map paralaksy z par obrazów stereo (`left` / `right`) i przeliczenie na głębię w metrach zgodnie ze wzorem:
  $$d = f \cdot \frac{\text{Base}}{p}$$
* **Liniowa korekcja skali MDE** – kalibracja predykcji sieci neuronowych (`slope`, `intercept`) metodą odpornej regresji liniowej względem pomiarów z metody StereoSGBM.
* **Fuzja TSDF** (`Open3D`) – integracja sekwencji map głębi oraz pozycji kamery w wokselowej przestrzeni `ScalableTSDFVolume` w celu wygenerowania spójnej siatki trójkątów 3D (`.ply`).

---

## Struktura projektu

```text
├── 01_input/                                       # Dane wejściowe (umieszczane lokalnie, poza repozytorium)
│   ├── ground_truth/                               # Referencyjne mapy głębi (.tif)
│   ├── ground_truth_point_cloud.las                # Referencyjna chmura punktów ze skanera laserowego
│   ├── images/                                     # Obrazy stereo z systemu SLAM (left_*.png, right_*.png)
│   ├── models/                                     # Modele sieciowe w formacie ONNX
│   ├── transformation_to_ground_truth/             # Macierze / pozy transformacji do układu Ground Truth
│   └── camera_data_for_stereorectified_images.yaml # Parametry wewnętrzne kamery i baza stereo
├── 02_src/                                         # Kod źródłowy
│   ├── 01_generate_depth_maps.py                   # Inferencja 4 modeli ONNX i zapis map głębi (.tif)
│   ├── 02_evaluate_vs_ground_truth.py              # Ewaluacja 2D predykcji względem Ground Truth
│   ├── 03_sgbm_and_linear_correction.py            # StereoSGBM, korekcja liniowa MDE oraz wizualizacje 2D
│   └── 04_tsdf_fusion_and_c2c_eval.py              # Fuzja TSDF (.ply) oraz analiza 3D Cloud-to-Cloud (.las)
├── 03_output/                                      # Katalog wynikowy (tworzony automatycznie)
│   ├── depth_maps/                                 # Wygenerowane mapy głębi MDE, SGBM oraz po korekcji
│   ├── tsdf_meshes/                                # Wyeksportowane siatki 3D (.ply)
│   ├── point_clouds_c2c/                           # Chmury punktów 3D pokolorowane błędem C2C (.ply)
│   └── evaluation/                                 # Zbiorcze raporty CSV oraz wykresy ECDF
├── requirements.txt                                # Zależności środowiska Python
└── readme.md
```

---

## Instalacja i konfiguracja środowiska

1. Utwórz nowe środowisko w Condzie i aktywuj je:
   ```bash
   conda create -n padp_depth python=3.11 -y
   conda activate padp_depth
   ```

2. Zainstaluj wymagane biblioteki:
   ```bash
   pip install -r requirements.txt
   ```
   *(W przypadku uruchamiania obliczeń wyłącznie na procesorze CPU bez karty graficznej NVIDIA należy zainstalować `onnxruntime` zamiast `onnxruntime-gpu`).*

---

## Przygotowanie danych wejściowych

Przed uruchomieniem skryptów utwórz lokalnie katalog `01_input/` i umieść w nim:
* **Z repozytorium RODBUK AGH** (`doi:10.58032/AGH/TOGSQD`):
  * rozpakowane mapy głębi Ground Truth (`.tif`) w podfolderach sekwencji wewnątrz `01_input/ground_truth/`,
  * plik chmury punktów `ground_truth_point_cloud.las` bezpośrednio w `01_input/`.
* **Z materiałów zajęciowych (MS Teams)**:
  * rozpakowane obrazy stereo (`left_*.png`, `right_*.png`) w `01_input/images/`,
  * pliki transformacji w `01_input/transformation_to_ground_truth/`,
  * plik kalibracyjny `camera_data_for_stereorectified_images.yaml` bezpośrednio w `01_input/`,
  * cztery pliki wag `.onnx` w `01_input/models/`.

---

## Uruchomienie

Skrypty należy uruchamiać kolejno z głównego katalogu repozytorium:

```bash
python 02_src/01_generate_depth_maps.py
python 02_src/02_evaluate_vs_ground_truth.py
python 02_src/03_sgbm_and_linear_correction.py
python 02_src/04_tsdf_fusion_and_c2c_eval.py
```

Wszystkie wygenerowane mapy głębi, modele 3D (`.ply`), raporty statystyczne (`.csv`) oraz wykresy (`.png`) zostaną automatycznie zapisane w katalogu `03_output/`.