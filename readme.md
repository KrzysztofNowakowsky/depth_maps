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
* **Fuzja TSDF** (`Open3D`) – integracja sekwencji map głębi oraz pozycji kamery w tensorowym `VoxelBlockGrid` (woksel 2 cm, obcięcie SDF 8 cm) w celu wygenerowania spójnej siatki trójkątów 3D (`.ply`). Stare API `ScalableTSDFVolume` w Open3D 0.20 zwracało puste siatki.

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
│   ├── 04_tsdf_fusion_and_c2c_eval.py              # Fuzja TSDF (.ply) oraz analiza 3D Cloud-to-Cloud (.las)
│   └── 05_time_vs_accuracy.py                      # Wykres czas przetwarzania vs dokładność C2C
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
python 02_src/05_time_vs_accuracy.py
```

Kroki 01–04 można też uruchomić jedną komendą: `python run_gpu.py` (sprawdza dane wejściowe i dostępność CUDA, a na końcu pakuje wyniki do zip).

Wszystkie wygenerowane mapy głębi, modele 3D (`.ply`), raporty statystyczne (`.csv`) oraz wykresy (`.png`) zostaną automatycznie zapisane w katalogu `03_output/`.

---

## Wyniki

Wszystkie liczby pochodzą z plików w `03_output/evaluation/`. Obliczenia wykonano na CPU (Apple M4). UniDepth v2, Depth Anything V2, Metric3D i StereoSGBM policzono na wszystkich 258 klatkach z 4 sekwencji, Depth Pro na 130 klatkach (co druga klatka, ok. 1,5 min na klatkę na CPU).

### Realizacja kamieni milowych

| Kamień milowy | Zakres | Skrypt |
|---|---|---|
| 1–2 | Inferencja 4 modeli MDE (ONNX), skalowanie do metrów, zapis map `.tif` | `01_generate_depth_maps.py` |
| A1–A2, B | Ewaluacja 2D względem map GT (MAE, RMSE, AbsRel, δ, ECDF) | `02_evaluate_vs_ground_truth.py` |
| 3 | Mapy głębi ze stereo (StereoSGBM) | `03_sgbm_and_linear_correction.py` |
| 4 | Korekcja skali MDE względem SGBM (odporna regresja liniowa) | `03_sgbm_and_linear_correction.py` |
| 5, A3 | Fuzja TSDF i ewaluacja 3D Cloud-to-Cloud względem skanu `.las` | `04_tsdf_fusion_and_c2c_eval.py` |
| dodatkowe | Benchmark czasu, wykres czas vs dokładność, mapy błędu 2D i 3D | `01_…`, `05_…` |

### Porównanie map głębi

![Porównanie map głębi](03_output/evaluation/visual_comparison_sample.png)

### Ewaluacja 2D względem map Ground Truth

Źródło: `metrics_sgbm_and_correction.csv`. Metryki liczone w ROI, dla pikseli GT w zakresie 0,4–7 m.

| Metoda | Klatki | MAE [m] | RMSE [m] | AbsRel | Mediana błędu [m] | δ < 1.25 [%] |
|---|---:|---:|---:|---:|---:|---:|
| StereoSGBM (OpenCV) | 258 | 0.121 | 0.298 | 0.046 | 0.030 | 96.02 |
| UniDepth v2 (surowy) | 258 | 0.179 | 0.203 | 0.071 | 0.098 | 93.90 |
| **UniDepth v2 (po korekcji)** | 258 | **0.049** | **0.075** | **0.020** | 0.034 | **99.82** |
| Depth Anything V2 (surowy) | 258 | 0.148 | 0.188 | 0.051 | 0.114 | 99.80 |
| Depth Anything V2 (po korekcji) | 258 | 0.072 | 0.099 | 0.028 | 0.053 | 99.81 |
| Depth Pro (surowy) | 130 | 0.292 | 0.314 | 0.108 | 0.197 | 90.25 |
| Depth Pro (po korekcji) | 130 | 0.056 | 0.080 | 0.023 | 0.042 | 99.81 |
| Metric3D (surowy) | 258 | 0.314 | 0.350 | 0.114 | 0.290 | 91.05 |
| Metric3D (po korekcji) | 258 | 0.091 | 0.130 | 0.037 | 0.066 | 99.37 |

![ECDF 2D przed i po korekcji](03_output/evaluation/ecdf_2d_before_after_correction.png)

### Ewaluacja 3D (Cloud-to-Cloud względem skanu `.las`)

Źródło: `c2c_3d_summary.csv`. Mapy głębi rzutowane do układu Ground Truth z wykorzystaniem póz kamery; dla każdego punktu liczona odległość do najbliższego punktu skanu referencyjnego.

| Metoda | Klatki | MAE [m] | RMSE [m] | Mediana [cm] | P90 [cm] | < 5 cm [%] | < 10 cm [%] |
|---|---:|---:|---:|---:|---:|---:|---:|
| StereoSGBM (OpenCV) | 258 | 0.056 | 0.153 | **1.3** | 12.4 | 77.5 | 87.8 |
| UniDepth v2 (surowy) | 258 | 0.134 | 0.243 | 5.8 | 35.9 | 45.9 | 64.9 |
| **UniDepth v2 (po korekcji)** | 258 | **0.032** | **0.057** | 2.1 | **6.9** | **81.6** | **95.6** |
| Depth Anything V2 (surowy) | 258 | 0.097 | 0.131 | 7.7 | 20.7 | 34.2 | 62.1 |
| Depth Anything V2 (po korekcji) | 258 | 0.050 | 0.081 | 3.2 | 11.8 | 65.2 | 86.1 |
| Depth Pro (surowy) | 130 | 0.211 | 0.333 | 12.8 | 53.1 | 24.0 | 42.2 |
| Depth Pro (po korekcji) | 130 | 0.038 | 0.062 | 2.7 | 8.5 | 73.4 | 93.5 |
| Metric3D (surowy) | 258 | 0.218 | 0.275 | 19.4 | 44.6 | 16.8 | 29.9 |
| Metric3D (po korekcji) | 258 | 0.059 | 0.095 | 4.1 | 12.5 | 57.4 | 84.2 |

![ECDF C2C 3D](03_output/evaluation/ecdf_c2c_3d.png)

### Czas przetwarzania a dokładność

Źródło: `benchmark.csv` (mediana czasu inferencji na klatkę, CPU Apple M4, ONNX Runtime) oraz `c2c_3d_summary.csv`. Wykres generuje `05_time_vs_accuracy.py`.

| Model | Rozdzielczość wejścia | Czas na klatkę [s] | FPS | RAM procesu [MB] |
|---|---|---:|---:|---:|
| Metric3D ConvNeXt-Large | 544×1216 | 2.56 | 0.39 | 3202 |
| UniDepth v2 | 462×616 | 2.95 | 0.33 | 1162 |
| Depth Anything V2 (ViT-L) | 518×686 | 3.60 | 0.27 | 4822 |
| Depth Pro (FP16) | 1536×1536 | 91.19 | 0.01 | 2209 |

![Czas vs dokładność](03_output/evaluation/time_vs_accuracy.png)

### Mapy błędu 2D i 3D

Mapa |pred − GT| dla dwóch przykładowych klatek (sekwencje 14_24_55 i 14_27_44), dla modeli po korekcji skali, we wspólnej skali 0–30 cm. Kolor biały oznacza brak danych.

![Mapy błędu |pred − GT|](03_output/evaluation/error_maps_2d.png)

* **StereoSGBM** (MAE na tych klatkach: 12,6 i 10,6 cm) nie ma danych na ścianach i suficie bez tekstury. Tam, gdzie dopasowanie się udało, pojawiają się rozrzucone duże błędy.
* **Sieci MDE** dają gęste mapy. Błąd skupia się na cienkich krawędziach (półki regału, nogi krzeseł) i na bliskich obiektach o nieregularnym kształcie (pufy). Metric3D ma dodatkowo większy błąd przy suficie i podłodze w drugiej klatce.
* **UniDepth v2** ma najmniejszy błąd na obu klatkach (MAE 3,0 i 3,9 cm). Za nim są Depth Pro (4,5 i 6,0 cm), Depth Anything V2 (6,0 i 7,7 cm) i Metric3D (6,3 i 8,3 cm).

Chmura punktów UniDepth v2 na tle skanu laserowego (sekwencja 14_27_44, widok z góry, kolor = odległość C2C):

![Błąd C2C 3D UniDepth v2](03_output/evaluation/c2c_error_3d_unidepth.png)

Surowy model „rozpycha” pomieszczenie: daleka ściana ląduje kilkadziesiąt centymetrów za skanem. Po korekcji skali ściany pokrywają się ze skanem, a większość punktów ma błąd poniżej 10 cm.

### Wnioski

1. **Korekcja skali względem stereo jest kluczowa.** Surowe modele MDE mają systematyczny błąd skali (AbsRel 5–11%), który w 3D daje medianę błędu 6–19 cm. Po dopasowaniu liniowym do SGBM mediana C2C spada do 2–4 cm (2,4–4,8 razy mniej), a δ < 1.25 w 2D rośnie do ponad 99% dla wszystkich modeli.
2. **Najlepszy model: UniDepth v2 po korekcji.** Ma najniższe MAE i RMSE w 2D i 3D, 95,6% punktów chmury bliżej niż 10 cm od skanu i P90 równe 6,9 cm. Jest przy tym jednym z najszybszych modeli (ok. 3 s na klatkę na CPU).
3. **Depth Pro jest dokładny, ale nieopłacalny czasowo.** Po korekcji jest drugi (2,7 cm, 93,5% < 10 cm), ale liczy się ok. 31 razy dłużej niż UniDepth, więc na CPU nie nadaje się do pracy na bieżąco.
4. **SGBM ma najlepszą medianę, ale ciężkie ogony błędu.** Tam, gdzie dopasowanie stereo się udaje, jest najdokładniejszy (mediana 1,3 cm w 3D), ale na powierzchniach bez tekstury i przy okluzjach daje dziury i duże błędy (RMSE 2D 0,30 m, tylko 87,8% punktów < 10 cm). MDE po korekcji daje gęste, gładkie mapy z mniejszą liczbą dużych błędów, dlatego najlepiej sprawdza się połączenie obu metod: stereo wyznacza skalę, a sieć – gęstą geometrię.
5. **Wydajność.** Na CPU żaden model nie zbliża się do czasu rzeczywistego (0,01–0,39 FPS). Do zastosowań w nawigacji robota potrzebne jest GPU (`onnxruntime-gpu`) albo lżejsze warianty modeli. Wtedy UniDepth v2 jest najlepszym kompromisem między czasem a dokładnością.
6. **Ograniczenia.** Korekcja wymaga drugiej kamery (pary stereo), więc w czysto monokularnym układzie obowiązują wyniki „surowe”. Depth Pro oceniono na co drugiej klatce (130 zamiast 258). Plik `metrics_summary.csv` pochodzi z wcześniejszego, testowego przebiegu (Depth Pro na 12 klatkach). Aktualne wyniki 2D są w `metrics_sgbm_and_correction.csv`.
