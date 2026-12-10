# Estymacja map głębi i rekonstrukcja 3D scen wewnętrznych

Repozytorium zawiera kompletny potok przetwarzania obrazów do wyznaczania metrycznych map głębi, ich kalibracji, rekonstrukcji przestrzennej (TSDF) oraz ewaluacji dokładności 2D i 3D względem danych referencyjnych (Ground Truth).

Projekt obejmuje porównanie czterech sieci głębokich monokularnej estymacji głębi (MDE) oraz klasycznego dopasowania stereoskopowego (StereoSGBM) na zbiorze danych zarejestrowanym w pomieszczeniu (*Students' Room*).

---

## Testowane metody

1. **UniDepth v2** (`unidepthv2.onnx`) – metryczna estymacja głębi z pojedynczego obrazu (wykorzystanie kanału współrzędnej $Z$).
2. **Depth Anything V2** (`depth_anything_v2_vitl_indoor_dynamic.onnx`) – model oparty na architekturze ViT-Large dostrojony do scen wewnętrznych.
3. **Depth Pro** (`model_fp16.onnx`) – wysokorozdzielcza sieć MDE wykorzystująca ogniskową kamery do wyznaczania skali metrycznej.
4. **Metric3D** (`metric3d_convnext_large.onnx`) – sieć ConvNeXt-Large z przeskalowaniem głębi kanonicznej do układu metrycznego na podstawie ogniskowej.
5. **StereoSGBM** (`OpenCV`) – wyznaczanie map paralaksy z par obrazów stereo (`left` / `right`) oraz przeliczenie na głębię zgodnie ze wzorem $d = f \cdot \frac{\text{Base}}{p}$.
6. **Liniowa korekcja skali MDE** – kalibracja predykcji sieci neuronowych (`slope`, `intercept`) metodą odpornej regresji liniowej względem pomiarów z metody StereoSGBM.

---

## Struktura projektu

```text
├── 01_input/                                       # Dane wejściowe (pobierane lokalnie, poza repozytorium)
│   ├── ground_truth/                               # Referencyjne mapy głębi (.tif)
│   ├── ground_truth_point_cloud.las                # Referencyjna chmura punktów ze skanera laserowego
│   ├── images/                                     # Obrazy stereo z systemu SLAM (left_*.png, right_*.png)
│   ├── models/                                     # Wagi modeli w formacie ONNX
│   ├── transformation_to_ground_truth/             # Pozy kamery w układzie zewnętrznym
│   └── camera_data_for_stereorectified_images.yaml # Parametry kalibracji kamery (fx, fy, cx, cy, Base)
├── 02_src/                                         # Kod źródłowy
│   ├── 01_generate_depth_maps.py                   # Inferencja 4 modeli ONNX i zapis map .tif
│   ├── 02_evaluate_vs_ground_truth.py              # Ewaluacja 2D predykcji względem Ground Truth
│   ├── 03_sgbm_and_linear_correction.py            # StereoSGBM, korekcja liniowa MDE oraz wizualizacje
│   └── 04_tsdf_fusion_and_c2c_eval.py              # Fuzja TSDF (.ply) i analiza 3D Cloud-to-Cloud (.las)
├── 03_output/                                      # Wygenerowane wyniki (tworzone automatycznie)
│   ├── depth_maps/                                 # Mapy głębi MDE, SGBM oraz po korekcji
│   ├── tsdf_meshes/                                # Siatki trójkątów 3D (.ply)
│   ├── point_clouds_c2c/                           # Chmury 3D pokolorowane błędem C2C (.ply)
│   └── evaluation/                                 # Zbiorcze tabele CSV oraz wykresy ECDF
├── requirements.txt                                # Zależności środowiska Python
└── readme.md