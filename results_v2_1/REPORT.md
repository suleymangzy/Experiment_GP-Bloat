# V2.1 analiz raporu

Analiz kodu commit kimliği: `2e58c1bc3e10fe5be996fe51a3d6590bca244804`.

Tamamlanan koşu sayısı: **440**; yöntem sayısı: **11**.

Tablodaki ölçümler, her veri kümesindeki beş tohumun medyanlarının sekiz veri kümesi üzerinden ortalamasıdır. `VJM-GP+Cache` aynı modeli ürettiğinden performans sıralamalarına ve performans testlerine katılmamıştır; bağımsız Jensen değeri bu yöntem için hesaplanmamıştır.

| Yöntem | Test R² | R² sırası | Eğitim-test farkı | Ortak Jensen | Bağımsız Jensen | Ağaç boyutu | Boyut sırası | Süre (s) | Tepe bellek (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DSA | 0.613752 | 4.875 | 0.247076 | 0.255419 | 1.49783 | 6.925 | 4.1875 | 35.7122 | 155.277 |
| DTS | 0.613612 | 6.75 | 0.252585 | 0.263147 | 1.55845 | 7.9375 | 5.0625 | 34.4676 | 154.822 |
| DepthLimit | 0.596161 | 5.5 | 0.284299 | 0.361238 | 1.58552 | 13.225 | 7.875 | 42.816 | 157.288 |
| PAP | 0.637112 | 4.125 | 0.206056 | 0.220304 | 1.44491 | 4.7625 | 1.9375 | 26.9378 | 153.132 |
| RidgeCV | 0.418889 | — | 0.104295 | 4.4411e-32 | 5.79928e-31 | — | — | 0.22164 | 135.79 |
| SHM-GP | 0.612217 | 5.625 | 0.262579 | 0.251188 | 1.49778 | 3.61806 | 2.125 | 74.5643 | 151.961 |
| TS-S | 0.624462 | 4.375 | 0.209315 | 0.185904 | 1.39133 | 5.2875 | 2.875 | 77.5361 | 152.718 |
| Tarpeian | 0.607518 | 6.125 | 0.262329 | 0.311298 | 1.53169 | 9.775 | 6.375 | 38.0176 | 155.465 |
| VJM-GP | 0.67275 | 2.125 | 0.116825 | 0.0290536 | 0.973992 | 10.6625 | 6.5625 | 47.3438 | 153.025 |
| VJM-GP+Cache | 0.67275 | — | 0.116825 | 0.0290536 | — | 10.6625 | — | 37.3323 | 511.573 |
| alpha-MOGP | 0.607048 | 5.5 | 0.292371 | 0.331938 | 1.63004 | 13.025 | 8 | 54.2994 | 157.041 |

## SHM-GP ve VJM-GP: veri kümesi bazında

| Veri kümesi | Test R² (SHM−VJM) | Eğitim-test farkı (SHM−VJM) | Ağaç boyutu (SHM−VJM) | Ortak Jensen (SHM−VJM) | Bağımsız Jensen (SHM−VJM) |
|---|---:|---:|---:|---:|---:|
| 1028_SWD | -0.0770605 | 0.233116 | 0.3 | 0.296611 | 0.285983 |
| 197_cpu_act | -0.121492 | 0.121334 | -5.9 | 0.0591607 | 1.23002 |
| 201_pol | -0.0218359 | 0.0403241 | -11.1 | 0.129379 | 0.641703 |
| 294_satellite_image | -0.00387831 | 0.026552 | -7.2 | 0.197208 | 0.189223 |
| 547_no2 | -0.157508 | 0.206315 | -5.1 | 0.483646 | 0.597637 |
| 574_house_16H | -0.102705 | 0.541216 | 0.7 | 0.602786 | 0.781705 |
| first_principles_supernovae_zr | -0.000628401 | 0.000424868 | -14.6 | 0.00153446 | 0.433282 |
| nikuradse_2 | 0.000842625 | -0.00325043 | -13.4556 | 0.00674942 | 0.0307161 |

## SHM-GP - VJM-GP Wilcoxon karşılaştırmaları

Aşağıdaki p değerleri sekiz veri kümesinin tohum medyanları üzerinden hesaplandı. Her ölçütün Holm ailesi, SHM-GP'nin önbellekli kopya hariç diğer sekiz GP yöntemiyle karşılaştırmalarını içerir.

| Ölçüt | Veri kümesi sayısı | Ham p | Holm p |
|---|---:|---:|---:|
| Test R² | 8 | 0.0234375 | 0.1875 |
| Eğitim-test farkı | 8 | 0.0234375 | 0.1875 |
| Ağaç boyutu | 8 | 0.0390625 | 0.117188 |
| Ortak Jensen | 8 | 0.0078125 | 0.0625 |
| Bağımsız Jensen | 8 | 0.0078125 | 0.0625 |

## Friedman testleri ve ortalama sıralar

| Ölçüt | GP yöntemi sayısı | χ² | p | Kendall W | Durum |
|---|---:|---:|---:|---:|---|
| test_r2 | 9 | 15.6333 | 0.0479392 | 0.244271 | ok |
| train_test_gap | 9 | 25.2667 | 0.00140074 | 0.394792 | ok |
| avg_tree_size | 9 | 47.4823 | 1.24064e-07 | 0.74191 | ok |
| common_jensen_gap | 9 | 28.8 | 0.000343767 | 0.45 | ok |
| independent_jensen_gap | 9 | 25.5333 | 0.0012618 | 0.398958 | ok |
| time_s | 10 | 67.2545 | 5.24576e-11 | 0.934091 | ok |
| peak_mb | 10 | 63.1636 | 3.27946e-10 | 0.877273 | ok |

| Ölçüt | Yöntem | Ortalama sıra |
|---|---|---:|
| test_r2 | SHM-GP | 5.625 |
| test_r2 | DepthLimit | 5.5 |
| test_r2 | DTS | 6.75 |
| test_r2 | Tarpeian | 6.125 |
| test_r2 | PAP | 4.125 |
| test_r2 | alpha-MOGP | 5.5 |
| test_r2 | TS-S | 4.375 |
| test_r2 | DSA | 4.875 |
| test_r2 | VJM-GP | 2.125 |
| train_test_gap | SHM-GP | 5.5 |
| train_test_gap | DepthLimit | 6.125 |
| train_test_gap | DTS | 6.125 |
| train_test_gap | Tarpeian | 6.875 |
| train_test_gap | PAP | 2.75 |
| train_test_gap | alpha-MOGP | 6.875 |
| train_test_gap | TS-S | 4 |
| train_test_gap | DSA | 4.5 |
| train_test_gap | VJM-GP | 2.25 |
| avg_tree_size | SHM-GP | 2.125 |
| avg_tree_size | DepthLimit | 7.875 |
| avg_tree_size | DTS | 5.0625 |
| avg_tree_size | Tarpeian | 6.375 |
| avg_tree_size | PAP | 1.9375 |
| avg_tree_size | alpha-MOGP | 8 |
| avg_tree_size | TS-S | 2.875 |
| avg_tree_size | DSA | 4.1875 |
| avg_tree_size | VJM-GP | 6.5625 |
| common_jensen_gap | SHM-GP | 4.875 |
| common_jensen_gap | DepthLimit | 6 |
| common_jensen_gap | DTS | 5.875 |
| common_jensen_gap | Tarpeian | 7.25 |
| common_jensen_gap | PAP | 4.625 |
| common_jensen_gap | alpha-MOGP | 6 |
| common_jensen_gap | TS-S | 3.5 |
| common_jensen_gap | DSA | 5.875 |
| common_jensen_gap | VJM-GP | 1 |
| independent_jensen_gap | SHM-GP | 5.25 |
| independent_jensen_gap | DepthLimit | 6.875 |
| independent_jensen_gap | DTS | 5.75 |
| independent_jensen_gap | Tarpeian | 5.875 |
| independent_jensen_gap | PAP | 4.75 |
| independent_jensen_gap | alpha-MOGP | 6.875 |
| independent_jensen_gap | TS-S | 4 |
| independent_jensen_gap | DSA | 4.375 |
| independent_jensen_gap | VJM-GP | 1.25 |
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
| peak_mb | SHM-GP | 1.875 |
| peak_mb | DepthLimit | 8.625 |
| peak_mb | DTS | 5.5 |
| peak_mb | Tarpeian | 6 |
| peak_mb | PAP | 3.25 |
| peak_mb | alpha-MOGP | 8 |
| peak_mb | TS-S | 2.375 |
| peak_mb | DSA | 6.5 |
| peak_mb | VJM-GP | 2.875 |
| peak_mb | VJM-GP+Cache | 10 |

## Süre, bellek ve eşleşmiş önbellek karşılaştırması

40 eşleşmiş koşunun süre ve bellek değerleri betimseldir; Wilcoxon testleri her veri kümesindeki beş tohumun medyanları üzerinden sekiz eşleşmeyle yapılır.

| 40 koşunun betimsel ortalaması | VJM-GP | VJM-GP+Cache |
|---|---:|---:|
| Süre (s) | 47.6166 | 37.7229 |
| Tepe bellek (MB) | 153.058 | 509.832 |

40 koşudaki betimsel ortalama süre azalışı `100 × (1 − t_cache / t_vjm)` = 20.074%; hız oranı `t_vjm / t_cache` = 1.253.
40 eşleşmede test R² bit-eşitliği: **True**.

Süre ve tepe bellek için VJM-GP ile VJM-GP+Cache eşleştirilmiş Wilcoxon-Holm sonuçları (sekiz veri kümesi medyanı):

| Ölçüt | Veri kümesi sayısı | Ham p | Holm p |
|---|---:|---:|---:|
| time_s | 8 | 0.0078125 | 0.0078125 |
| peak_mb | 8 | 0.0078125 | 0.0078125 |

## Sınırlılıklar

- Hipotez, aynı kümelerdeki önceki sonuçlar görüldükten sonra kuruldu.
- Doğrusal olmayan kümeler pilot deneyde taramayla seçildi; pilot süreleri bu deneyin süre sonuçlarına katılmadı.
- Ablasyon olmadığı için gözlenen farklar Jensen terimine bağlanamaz.
- SHM+VJM hibrit yöntemi sınanmadı.
- Sekiz veri kümesiyle istatistiksel güç düşüktür; testler keşifseldir.
- İstatistiksel bulgular nedensellik veya Jensen açığının kapandığı sonucunu göstermez.

Tablolar `tables/`, şekiller `figures/` altındadır. Tasarım ve sonuçlar görüldükten sonra eklenen değişiklikler `../docs/PROTOCOL.md` içinde açıklanmıştır.
