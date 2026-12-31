# V2 ana deney raporu

Tamamlanan koşu sayısı: **440**; yöntem sayısı: **11**.

Aşağıdaki değerler veri kümesi içindeki tohum medyanlarının yöntemler üzerinden ortalamasıdır; ham koşu sonuçları `../raw/runs.csv` içindedir.

| Yöntem | Test R² | Eğitim-test farkı | Ortak Jensen açığı | Süre (s) |
|---|---:|---:|---:|---:|
| DSA | 0.613752 | 0.247076 | 0.255419 | 35.7122 |
| DTS | 0.613612 | 0.252585 | 0.263147 | 34.4676 |
| DepthLimit | 0.596161 | 0.284299 | 0.361238 | 42.816 |
| PAP | 0.637112 | 0.206056 | 0.220304 | 26.9378 |
| RidgeCV | 0.418889 | 0.104295 | 4.4411e-32 | 0.22164 |
| SHM-GP | 0.612217 | 0.262579 | 0.251188 | 74.5643 |
| TS-S | 0.624462 | 0.209315 | 0.185904 | 77.5361 |
| Tarpeian | 0.607518 | 0.262329 | 0.311298 | 38.0176 |
| VJM-GP | 0.67275 | 0.116825 | 0.0290536 | 47.3438 |
| VJM-GP+Cache | 0.67275 | 0.116825 | 0.0290536 | 37.3323 |
| alpha-MOGP | 0.607048 | 0.292371 | 0.331938 | 54.2994 |

## Friedman testleri

| Ölçüt | GP yöntemi | χ² | p | Kendall W | Durum |
|---|---:|---:|---:|---:|---|
| test_r2 | 10 | 23.5701 | 0.00503526 | 0.327363 | ok |
| avg_tree_size | 10 | 47.4771 | 3.19795e-07 | 0.659404 | ok |
| common_jensen_gap | 10 | 43.0244 | 2.1335e-06 | 0.597561 | ok |
| time_s | 10 | 67.2545 | 5.24576e-11 | 0.934091 | ok |

## GP kesitinde ortalama sıralar

| Ölçüt | Yöntem | Ortalama sıra |
|---|---|---:|
| test_r2 | SHM-GP | 6.5 |
| test_r2 | DepthLimit | 6.25 |
| test_r2 | DTS | 7.625 |
| test_r2 | Tarpeian | 7.125 |
| test_r2 | PAP | 4.875 |
| test_r2 | alpha-MOGP | 6.5 |
| test_r2 | TS-S | 5.125 |
| test_r2 | DSA | 5.75 |
| test_r2 | VJM-GP | 2.625 |
| test_r2 | VJM-GP+Cache | 2.625 |
| avg_tree_size | SHM-GP | 2.375 |
| avg_tree_size | DepthLimit | 8.375 |
| avg_tree_size | DTS | 5.3125 |
| avg_tree_size | Tarpeian | 6.75 |
| avg_tree_size | PAP | 2 |
| avg_tree_size | alpha-MOGP | 8.625 |
| avg_tree_size | TS-S | 3 |
| avg_tree_size | DSA | 4.4375 |
| avg_tree_size | VJM-GP | 7.0625 |
| avg_tree_size | VJM-GP+Cache | 7.0625 |
| common_jensen_gap | SHM-GP | 5.875 |
| common_jensen_gap | DepthLimit | 7 |
| common_jensen_gap | DTS | 6.875 |
| common_jensen_gap | Tarpeian | 8.25 |
| common_jensen_gap | PAP | 5.625 |
| common_jensen_gap | alpha-MOGP | 7 |
| common_jensen_gap | TS-S | 4.5 |
| common_jensen_gap | DSA | 6.875 |
| common_jensen_gap | VJM-GP | 1.5 |
| common_jensen_gap | VJM-GP+Cache | 1.5 |
| time_s | SHM-GP | 9.5 |
| time_s | DepthLimit | 6.25 |
| time_s | DTS | 3 |
| time_s | Tarpeian | 4.375 |
| time_s | PAP | 1 |
| time_s | alpha-MOGP | 7.875 |
| time_s | TS-S | 9.5 |
| time_s | DSA | 2.875 |
| time_s | VJM-GP | 6.75 |
| time_s | VJM-GP+Cache | 3.875 |

## Önbellek ve ikili testler

VJM-GP+Cache ortalama ağaç cache isabet oranı: 70.750%; VJM-GP'ye göre ortalama hızlanma: 20.074%.
VJM-GP / VJM-GP+Cache test R² bit-eşitliği: **True**.

Holm düzeltmesinden sonra p < 0,05 olan karşılaştırma sayısı: 1 / 77.
İstatistiksel karşılaştırmalar keşifseldir; anlamlılık yokluğu eşdeğerlik veya genellemenin korunduğu anlamına gelmez.

Tüm tablolar `tables/` altında; tasarım ve sınırlılıklar `../docs/PROTOCOL.md` içindedir.
