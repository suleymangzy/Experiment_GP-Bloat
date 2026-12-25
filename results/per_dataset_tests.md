# Veri kümesi içinde tohum eşleştirmeli karşılaştırmalar

Referans: Standard-GP. Her veri kümesinde 15 tohum eşleştirilir (iki taraflı Wilcoxon);
Holm düzeltmesi her ölçüt içindeki tüm (veri kümesi, yöntem) karşılaştırmalarına uygulanır.
`+`: referanstan anlamlı biçimde iyi, `−`: anlamlı biçimde kötü, `≈`: α=0.05 düzeyinde fark yok.
Tohumlar aynı veri kümesinin örtüşen yeniden bölmeleri olduğundan p-değerleri yalnızca o veri
kümesine koşullu, betimleyici kanıttır; yeni veri kümelerine genellenmez.

## Test R2 (`test_r2`)

Hücre: sonuç işareti (A12)

| Veri kümesi | Raw-Ridge | DepthLimit-GP | CPP-GP | NSGA2-GP | SHM-GP |
|---|:---:|:---:|:---:|:---:|:---:|
| 192_vineyard | ≈ (0.76) | ≈ (0.45) | ≈ (0.65) | ≈ (0.48) | ≈ (0.42) |
| 210_cloud | + (0.70) | ≈ (0.54) | ≈ (0.44) | ≈ (0.43) | ≈ (0.46) |
| 228_elusage | + (0.89) | ≈ (0.42) | ≈ (0.69) | ≈ (0.54) | ≈ (0.58) |
| 505_tecator | ≈ (0.37) | ≈ (0.41) | ≈ (0.37) | ≈ (0.32) | ≈ (0.40) |
| 547_no2 | ≈ (0.47) | ≈ (0.52) | ≈ (0.53) | ≈ (0.50) | ≈ (0.52) |
| 666_rmftsa_ladata | ≈ (0.38) | ≈ (0.59) | ≈ (0.64) | ≈ (0.67) | ≈ (0.54) |
| 1027_ESL | ≈ (0.70) | ≈ (0.56) | ≈ (0.59) | ≈ (0.61) | ≈ (0.50) |
| 1028_SWD | ≈ (0.37) | ≈ (0.46) | ≈ (0.41) | ≈ (0.45) | ≈ (0.50) |
| **+ / ≈ / −** | 2/6/0 | 0/8/0 | 0/8/0 | 0/8/0 | 0/8/0 |

## Aşırı Uyum Farkı (`overfit_gap`)

Hücre: sonuç işareti (A12)

| Veri kümesi | Raw-Ridge | DepthLimit-GP | CPP-GP | NSGA2-GP | SHM-GP |
|---|:---:|:---:|:---:|:---:|:---:|
| 192_vineyard | + (0.12) | ≈ (0.54) | ≈ (0.31) | ≈ (0.50) | ≈ (0.59) |
| 210_cloud | + (0.19) | ≈ (0.46) | ≈ (0.52) | ≈ (0.54) | ≈ (0.54) |
| 228_elusage | + (0.04) | ≈ (0.58) | ≈ (0.26) | ≈ (0.44) | ≈ (0.41) |
| 505_tecator | ≈ (0.50) | ≈ (0.55) | ≈ (0.50) | ≈ (0.47) | ≈ (0.57) |
| 547_no2 | + (0.13) | ≈ (0.45) | + (0.28) | + (0.32) | ≈ (0.49) |
| 666_rmftsa_ladata | + (0.25) | ≈ (0.43) | + (0.26) | + (0.28) | ≈ (0.48) |
| 1027_ESL | + (0.13) | ≈ (0.42) | + (0.35) | + (0.31) | ≈ (0.51) |
| 1028_SWD | + (0.24) | ≈ (0.53) | ≈ (0.42) | + (0.30) | ≈ (0.49) |
| **+ / ≈ / −** | 7/1/0 | 0/8/0 | 3/5/0 | 4/4/0 | 0/8/0 |

## Toplam Düğüm (`total_nodes`)

Hücre: sonuç işareti (A12)

| Veri kümesi | DepthLimit-GP | CPP-GP | NSGA2-GP | SHM-GP |
|---|:---:|:---:|:---:|:---:|
| 192_vineyard | + (0.17) | + (0.00) | + (0.06) | ≈ (0.38) |
| 210_cloud | ≈ (0.22) | + (0.03) | + (0.01) | ≈ (0.58) |
| 228_elusage | + (0.08) | + (0.02) | + (0.00) | ≈ (0.44) |
| 505_tecator | ≈ (0.29) | + (0.07) | + (0.00) | ≈ (0.34) |
| 547_no2 | + (0.28) | + (0.00) | + (0.00) | ≈ (0.55) |
| 666_rmftsa_ladata | ≈ (0.30) | + (0.00) | + (0.00) | ≈ (0.51) |
| 1027_ESL | + (0.14) | + (0.03) | + (0.00) | ≈ (0.46) |
| 1028_SWD | + (0.28) | + (0.03) | + (0.00) | ≈ (0.57) |
| **+ / ≈ / −** | 5/3/0 | 8/0/0 | 8/0/0 | 0/8/0 |
