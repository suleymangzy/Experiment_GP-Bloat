# Eşleştirilmiş veri kümesi-blok istatistiksel testleri

Bağımsız bloklar veri kümesi medyanlarıdır. Holm düzeltmesi her ölçüt için ayrı ayrı
uygulanır. Sıralamalar: en yüksek test R2 en iyidir; diğer tüm ölçütlerde en düşük değer
en iyidir. A12 = P(ilk > ikinci) + 0.5 P(beraberlik); tüm bloklar arası çiftler kullanılır.
Raw-Ridge'in bloat indeksi yoktur ve bu ölçütün dışında tutulur.

## Test R2 (`test_r2`)

Blok sayısı: 8; Friedman ki-kare: 4.57142857143; p-değeri: 0.470383793003

| Yöntem | Ortalama sıra |
|---|---:|
| Raw-Ridge | 3.125 |
| Standard-GP | 2.5 |
| DepthLimit-GP | 4.25 |
| CPP-GP | 3.875 |
| NSGA2-GP | 3.375 |
| SHM-GP | 3.875 |

| İlk yöntem | İkinci yöntem | Wilcoxon p | Holm p | A12 |
|---|---|---:|---:|---:|
| Raw-Ridge | Standard-GP | 0.4609375 | 1 | 0.546875 |
| Raw-Ridge | DepthLimit-GP | 0.3828125 | 1 | 0.609375 |
| Raw-Ridge | CPP-GP | 0.4609375 | 1 | 0.609375 |
| Raw-Ridge | NSGA2-GP | 0.4609375 | 1 | 0.609375 |
| Raw-Ridge | SHM-GP | 0.25 | 1 | 0.5625 |
| Standard-GP | DepthLimit-GP | 0.109375 | 1 | 0.578125 |
| Standard-GP | CPP-GP | 0.109375 | 1 | 0.5625 |
| Standard-GP | NSGA2-GP | 0.84375 | 1 | 0.53125 |
| Standard-GP | SHM-GP | 0.546875 | 1 | 0.515625 |
| DepthLimit-GP | CPP-GP | 0.3828125 | 1 | 0.484375 |
| DepthLimit-GP | NSGA2-GP | 0.1484375 | 1 | 0.46875 |
| DepthLimit-GP | SHM-GP | 0.3828125 | 1 | 0.484375 |
| CPP-GP | NSGA2-GP | 0.4609375 | 1 | 0.5 |
| CPP-GP | SHM-GP | 0.7421875 | 1 | 0.46875 |
| NSGA2-GP | SHM-GP | 0.84375 | 1 | 0.46875 |

## Toplam Düğüm (`total_nodes`)

Blok sayısı: 8; Friedman ki-kare: 34.8571428571; p-değeri: 1.60672011332e-06

| Yöntem | Ortalama sıra |
|---|---:|
| Raw-Ridge | 1 |
| Standard-GP | 5.375 |
| DepthLimit-GP | 3.75 |
| CPP-GP | 3.375 |
| NSGA2-GP | 2.125 |
| SHM-GP | 5.375 |

| İlk yöntem | İkinci yöntem | Wilcoxon p | Holm p | A12 |
|---|---|---:|---:|---:|
| Raw-Ridge | Standard-GP | 0.0078125 | 0.1171875 | 0 |
| Raw-Ridge | DepthLimit-GP | 0.0078125 | 0.1171875 | 0 |
| Raw-Ridge | CPP-GP | 0.0078125 | 0.1171875 | 0 |
| Raw-Ridge | NSGA2-GP | 0.0078125 | 0.1171875 | 0 |
| Raw-Ridge | SHM-GP | 0.0078125 | 0.1171875 | 0 |
| Standard-GP | DepthLimit-GP | 0.0078125 | 0.1171875 | 0.7578125 |
| Standard-GP | CPP-GP | 0.0078125 | 0.1171875 | 0.75 |
| Standard-GP | NSGA2-GP | 0.0078125 | 0.1171875 | 1 |
| Standard-GP | SHM-GP | 1 | 1 | 0.46875 |
| DepthLimit-GP | CPP-GP | 0.7421875 | 1 | 0.640625 |
| DepthLimit-GP | NSGA2-GP | 0.0078125 | 0.1171875 | 1 |
| DepthLimit-GP | SHM-GP | 0.015625 | 0.1171875 | 0.1875 |
| CPP-GP | NSGA2-GP | 0.0234375 | 0.1171875 | 0.796875 |
| CPP-GP | SHM-GP | 0.078125 | 0.234375 | 0.28125 |
| NSGA2-GP | SHM-GP | 0.0078125 | 0.1171875 | 0 |

## Azami Derinlik (`max_depth`)

Blok sayısı: 8; Friedman ki-kare: 34.8913043478; p-değeri: 1.5817025277e-06

| Yöntem | Ortalama sıra |
|---|---:|
| Raw-Ridge | 1 |
| Standard-GP | 5.3125 |
| DepthLimit-GP | 3.1875 |
| CPP-GP | 3.8125 |
| NSGA2-GP | 2.25 |
| SHM-GP | 5.4375 |

| İlk yöntem | İkinci yöntem | Wilcoxon p | Holm p | A12 |
|---|---|---:|---:|---:|
| Raw-Ridge | Standard-GP | 0.0078125 | 0.1171875 | 0 |
| Raw-Ridge | DepthLimit-GP | 0.0078125 | 0.1171875 | 0 |
| Raw-Ridge | CPP-GP | 0.0078125 | 0.1171875 | 0 |
| Raw-Ridge | NSGA2-GP | 0.0078125 | 0.1171875 | 0 |
| Raw-Ridge | SHM-GP | 0.0078125 | 0.1171875 | 0 |
| Standard-GP | DepthLimit-GP | 0.0078125 | 0.1171875 | 1 |
| Standard-GP | CPP-GP | 0.0390625 | 0.15625 | 0.734375 |
| Standard-GP | NSGA2-GP | 0.0078125 | 0.1171875 | 0.9921875 |
| Standard-GP | SHM-GP | 0.527089256866 | 0.614027796068 | 0.453125 |
| DepthLimit-GP | CPP-GP | 0.307013898034 | 0.614027796068 | 0.3125 |
| DepthLimit-GP | NSGA2-GP | 0.0234375 | 0.140625 | 0.875 |
| DepthLimit-GP | SHM-GP | 0.0078125 | 0.1171875 | 0 |
| CPP-GP | NSGA2-GP | 0.0272811714776 | 0.140625 | 0.7890625 |
| CPP-GP | SHM-GP | 0.0546875 | 0.1640625 | 0.234375 |
| NSGA2-GP | SHM-GP | 0.0078125 | 0.1171875 | 0 |

## Vanneschi Bloat İndeksi (`bloat_index_final`)

Blok sayısı: 8; Friedman ki-kare: 26; p-değeri: 3.16446116977e-05

| Yöntem | Ortalama sıra |
|---|---:|
| Standard-GP | 4.5 |
| DepthLimit-GP | 2.75 |
| CPP-GP | 2.5 |
| NSGA2-GP | 1 |
| SHM-GP | 4.25 |

| İlk yöntem | İkinci yöntem | Wilcoxon p | Holm p | A12 |
|---|---|---:|---:|---:|
| Standard-GP | DepthLimit-GP | 0.0078125 | 0.078125 | 0.765625 |
| Standard-GP | CPP-GP | 0.0078125 | 0.078125 | 0.703125 |
| Standard-GP | NSGA2-GP | 0.0078125 | 0.078125 | 1 |
| Standard-GP | SHM-GP | 0.84375 | 1 | 0.515625 |
| DepthLimit-GP | CPP-GP | 0.9453125 | 1 | 0.53125 |
| DepthLimit-GP | NSGA2-GP | 0.0078125 | 0.078125 | 1 |
| DepthLimit-GP | SHM-GP | 0.015625 | 0.078125 | 0.21875 |
| CPP-GP | NSGA2-GP | 0.0078125 | 0.078125 | 1 |
| CPP-GP | SHM-GP | 0.0234375 | 0.078125 | 0.328125 |
| NSGA2-GP | SHM-GP | 0.0078125 | 0.078125 | 0 |

## Aşırı Uyum Farkı (`overfit_gap`)

Blok sayısı: 8; Friedman ki-kare: 21.0714285714; p-değeri: 0.000785270218716

| Yöntem | Ortalama sıra |
|---|---:|
| Raw-Ridge | 1.25 |
| Standard-GP | 3.75 |
| DepthLimit-GP | 4.625 |
| CPP-GP | 3.625 |
| NSGA2-GP | 2.75 |
| SHM-GP | 5 |

| İlk yöntem | İkinci yöntem | Wilcoxon p | Holm p | A12 |
|---|---|---:|---:|---:|
| Raw-Ridge | Standard-GP | 0.0078125 | 0.1171875 | 0.1875 |
| Raw-Ridge | DepthLimit-GP | 0.0078125 | 0.1171875 | 0.171875 |
| Raw-Ridge | CPP-GP | 0.015625 | 0.1875 | 0.21875 |
| Raw-Ridge | NSGA2-GP | 0.015625 | 0.1875 | 0.3125 |
| Raw-Ridge | SHM-GP | 0.0078125 | 0.1171875 | 0.15625 |
| Standard-GP | DepthLimit-GP | 0.25 | 1 | 0.46875 |
| Standard-GP | CPP-GP | 0.546875 | 1 | 0.515625 |
| Standard-GP | NSGA2-GP | 0.4609375 | 1 | 0.578125 |
| Standard-GP | SHM-GP | 0.25 | 1 | 0.453125 |
| DepthLimit-GP | CPP-GP | 0.25 | 1 | 0.546875 |
| DepthLimit-GP | NSGA2-GP | 0.109375 | 0.984375 | 0.578125 |
| DepthLimit-GP | SHM-GP | 0.3125 | 1 | 0.4375 |
| CPP-GP | NSGA2-GP | 0.0390625 | 0.390625 | 0.546875 |
| CPP-GP | SHM-GP | 0.3828125 | 1 | 0.4375 |
| NSGA2-GP | SHM-GP | 0.3828125 | 1 | 0.4375 |

## Çalışma Süresi (sn) (`runtime_sec`)

Blok sayısı: 8; Friedman ki-kare: 36.7857142857; p-değeri: 6.61204961642e-07

| Yöntem | Ortalama sıra |
|---|---:|
| Raw-Ridge | 1 |
| Standard-GP | 5.25 |
| DepthLimit-GP | 3.5 |
| CPP-GP | 3.625 |
| NSGA2-GP | 2 |
| SHM-GP | 5.625 |

| İlk yöntem | İkinci yöntem | Wilcoxon p | Holm p | A12 |
|---|---|---:|---:|---:|
| Raw-Ridge | Standard-GP | 0.0078125 | 0.1171875 | 0 |
| Raw-Ridge | DepthLimit-GP | 0.0078125 | 0.1171875 | 0 |
| Raw-Ridge | CPP-GP | 0.0078125 | 0.1171875 | 0 |
| Raw-Ridge | NSGA2-GP | 0.0078125 | 0.1171875 | 0 |
| Raw-Ridge | SHM-GP | 0.0078125 | 0.1171875 | 0 |
| Standard-GP | DepthLimit-GP | 0.0078125 | 0.1171875 | 0.875 |
| Standard-GP | CPP-GP | 0.0078125 | 0.1171875 | 0.6875 |
| Standard-GP | NSGA2-GP | 0.0078125 | 0.1171875 | 1 |
| Standard-GP | SHM-GP | 0.1484375 | 0.296875 | 0.359375 |
| DepthLimit-GP | CPP-GP | 0.640625 | 0.640625 | 0.421875 |
| DepthLimit-GP | NSGA2-GP | 0.0078125 | 0.1171875 | 1 |
| DepthLimit-GP | SHM-GP | 0.0078125 | 0.1171875 | 0.109375 |
| CPP-GP | NSGA2-GP | 0.0078125 | 0.1171875 | 1 |
| CPP-GP | SHM-GP | 0.015625 | 0.1171875 | 0.25 |
| NSGA2-GP | SHM-GP | 0.0078125 | 0.1171875 | 0 |
