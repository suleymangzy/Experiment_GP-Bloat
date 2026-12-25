# Eşleştirilmiş veri kümesi-blok istatistiksel testleri

Bağımsız bloklar veri kümesi medyanlarıdır. Holm düzeltmesi her ölçüt için ayrı ayrı
uygulanır. Sıralamalar: en yüksek test R2 en iyidir; diğer tüm ölçütlerde en düşük değer
en iyidir. A12 = P(ilk > ikinci) + 0.5 P(beraberlik); tüm bloklar arası çiftler kullanılır.
Raw-Ridge'in bloat indeksi yoktur ve bu ölçütün dışında tutulur.

## Test R2 (`test_r2`)

Blok sayısı: 2; Friedman ki-kare: 9.63768115942; p-değeri: 0.0861769581488

| Yöntem | Ortalama sıra |
|---|---:|
| Raw-Ridge | 1 |
| Standard-GP | 3.25 |
| DepthLimit-GP | 3.75 |
| CPP-GP | 2 |
| NSGA2-GP | 5.5 |
| SHM-GP | 5.5 |

| İlk yöntem | İkinci yöntem | Wilcoxon p | Holm p | A12 |
|---|---|---:|---:|---:|
| Raw-Ridge | Standard-GP | 0.5 | 1 | 0.75 |
| Raw-Ridge | DepthLimit-GP | 0.5 | 1 | 0.75 |
| Raw-Ridge | CPP-GP | 0.5 | 1 | 0.75 |
| Raw-Ridge | NSGA2-GP | 0.5 | 1 | 0.75 |
| Raw-Ridge | SHM-GP | 0.5 | 1 | 0.75 |
| Standard-GP | DepthLimit-GP | 0.317310507863 | 1 | 0.625 |
| Standard-GP | CPP-GP | 0.5 | 1 | 0.25 |
| Standard-GP | NSGA2-GP | 0.5 | 1 | 0.75 |
| Standard-GP | SHM-GP | 0.5 | 1 | 0.75 |
| DepthLimit-GP | CPP-GP | 0.5 | 1 | 0.25 |
| DepthLimit-GP | NSGA2-GP | 0.5 | 1 | 0.75 |
| DepthLimit-GP | SHM-GP | 0.5 | 1 | 0.75 |
| CPP-GP | NSGA2-GP | 0.5 | 1 | 0.75 |
| CPP-GP | SHM-GP | 0.5 | 1 | 0.75 |
| NSGA2-GP | SHM-GP | 1 | 1 | 0.5 |

## Toplam Düğüm (`total_nodes`)

Blok sayısı: 2; Friedman ki-kare: 7.60869565217; p-değeri: 0.179160660379

| Yöntem | Ortalama sıra |
|---|---:|
| Raw-Ridge | 1 |
| Standard-GP | 4.75 |
| DepthLimit-GP | 4.25 |
| CPP-GP | 2 |
| NSGA2-GP | 4 |
| SHM-GP | 5 |

| İlk yöntem | İkinci yöntem | Wilcoxon p | Holm p | A12 |
|---|---|---:|---:|---:|
| Raw-Ridge | Standard-GP | 0.5 | 1 | 0 |
| Raw-Ridge | DepthLimit-GP | 0.5 | 1 | 0 |
| Raw-Ridge | CPP-GP | 0.5 | 1 | 0 |
| Raw-Ridge | NSGA2-GP | 0.5 | 1 | 0 |
| Raw-Ridge | SHM-GP | 0.5 | 1 | 0 |
| Standard-GP | DepthLimit-GP | 0.317310507863 | 1 | 0.625 |
| Standard-GP | CPP-GP | 0.5 | 1 | 0.75 |
| Standard-GP | NSGA2-GP | 1 | 1 | 0.5 |
| Standard-GP | SHM-GP | 1 | 1 | 0.5 |
| DepthLimit-GP | CPP-GP | 0.5 | 1 | 0.75 |
| DepthLimit-GP | NSGA2-GP | 1 | 1 | 0.5 |
| DepthLimit-GP | SHM-GP | 1 | 1 | 0.5 |
| CPP-GP | NSGA2-GP | 0.5 | 1 | 0.25 |
| CPP-GP | SHM-GP | 0.5 | 1 | 0.25 |
| NSGA2-GP | SHM-GP | 0.5 | 1 | 0.25 |

## Vanneschi Bloat İndeksi (`bloat_index_final`)

Blok sayısı: 2; Friedman ki-kare: 6.8; p-değeri: 0.146842387825

| Yöntem | Ortalama sıra |
|---|---:|
| Standard-GP | 3.5 |
| DepthLimit-GP | 2.5 |
| CPP-GP | 3 |
| NSGA2-GP | 1 |
| SHM-GP | 5 |

| İlk yöntem | İkinci yöntem | Wilcoxon p | Holm p | A12 |
|---|---|---:|---:|---:|
| Standard-GP | DepthLimit-GP | 0.5 | 1 | 0.75 |
| Standard-GP | CPP-GP | 1 | 1 | 0.5 |
| Standard-GP | NSGA2-GP | 0.5 | 1 | 1 |
| Standard-GP | SHM-GP | 0.5 | 1 | 0.25 |
| DepthLimit-GP | CPP-GP | 1 | 1 | 0.5 |
| DepthLimit-GP | NSGA2-GP | 0.5 | 1 | 1 |
| DepthLimit-GP | SHM-GP | 0.5 | 1 | 0.25 |
| CPP-GP | NSGA2-GP | 0.5 | 1 | 1 |
| CPP-GP | SHM-GP | 0.5 | 1 | 0.25 |
| NSGA2-GP | SHM-GP | 0.5 | 1 | 0 |

## Aşırı Uyum Farkı (`overfit_gap`)

Blok sayısı: 2; Friedman ki-kare: 9.92753623188; p-değeri: 0.0773147060679

| Yöntem | Ortalama sıra |
|---|---:|
| Raw-Ridge | 1 |
| Standard-GP | 3.25 |
| DepthLimit-GP | 3.75 |
| CPP-GP | 2 |
| NSGA2-GP | 5 |
| SHM-GP | 6 |

| İlk yöntem | İkinci yöntem | Wilcoxon p | Holm p | A12 |
|---|---|---:|---:|---:|
| Raw-Ridge | Standard-GP | 0.5 | 1 | 0.25 |
| Raw-Ridge | DepthLimit-GP | 0.5 | 1 | 0.25 |
| Raw-Ridge | CPP-GP | 0.5 | 1 | 0.25 |
| Raw-Ridge | NSGA2-GP | 0.5 | 1 | 0.25 |
| Raw-Ridge | SHM-GP | 0.5 | 1 | 0.25 |
| Standard-GP | DepthLimit-GP | 0.317310507863 | 1 | 0.375 |
| Standard-GP | CPP-GP | 0.5 | 1 | 0.75 |
| Standard-GP | NSGA2-GP | 0.5 | 1 | 0.25 |
| Standard-GP | SHM-GP | 0.5 | 1 | 0.25 |
| DepthLimit-GP | CPP-GP | 0.5 | 1 | 0.75 |
| DepthLimit-GP | NSGA2-GP | 0.5 | 1 | 0.25 |
| DepthLimit-GP | SHM-GP | 0.5 | 1 | 0.25 |
| CPP-GP | NSGA2-GP | 0.5 | 1 | 0.25 |
| CPP-GP | SHM-GP | 0.5 | 1 | 0.25 |
| NSGA2-GP | SHM-GP | 0.5 | 1 | 0.25 |

## Çalışma Süresi (sn) (`runtime_sec`)

Blok sayısı: 2; Friedman ki-kare: 9.71428571429; p-değeri: 0.0837476427218

| Yöntem | Ortalama sıra |
|---|---:|
| Raw-Ridge | 1 |
| Standard-GP | 5 |
| DepthLimit-GP | 3.5 |
| CPP-GP | 3.5 |
| NSGA2-GP | 2 |
| SHM-GP | 6 |

| İlk yöntem | İkinci yöntem | Wilcoxon p | Holm p | A12 |
|---|---|---:|---:|---:|
| Raw-Ridge | Standard-GP | 0.5 | 1 | 0 |
| Raw-Ridge | DepthLimit-GP | 0.5 | 1 | 0 |
| Raw-Ridge | CPP-GP | 0.5 | 1 | 0 |
| Raw-Ridge | NSGA2-GP | 0.5 | 1 | 0 |
| Raw-Ridge | SHM-GP | 0.5 | 1 | 0 |
| Standard-GP | DepthLimit-GP | 0.5 | 1 | 1 |
| Standard-GP | CPP-GP | 0.5 | 1 | 1 |
| Standard-GP | NSGA2-GP | 0.5 | 1 | 1 |
| Standard-GP | SHM-GP | 0.5 | 1 | 0 |
| DepthLimit-GP | CPP-GP | 1 | 1 | 0.5 |
| DepthLimit-GP | NSGA2-GP | 0.5 | 1 | 1 |
| DepthLimit-GP | SHM-GP | 0.5 | 1 | 0 |
| CPP-GP | NSGA2-GP | 0.5 | 1 | 1 |
| CPP-GP | SHM-GP | 0.5 | 1 | 0 |
| NSGA2-GP | SHM-GP | 0.5 | 1 | 0 |
