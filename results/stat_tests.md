# Veri kümesi bloklu eşleştirilmiş istatistiksel testler

Bağımsız bloklar veri kümeleridir; her hücre 15 tohumun medyanıdır. Holm düzeltmesi her
ölçüt içinde tüm yöntem çiftlerine uygulanır. Test R2 için büyük, diğer ölçütler için küçük
değer daha iyi sıralanır. A12 = P(ilk > ikinci) + 0.5 P(beraberlik). Raw-Ridge ağaç
kullanmadığından yapısal ölçütlerin karşılaştırmasına dahil edilmez.

## Test R2 (`test_r2`)

Blok sayısı: 8; Friedman ki-kare: 4.35714285714; p-değeri: 0.499221615641

8 blokla erişilebilecek en küçük Holm düzeltmeli ikili p-değeri 0.1172'dir; hiçbir çift α=0.05 düzeyine ulaşamaz.

| Yöntem | Ortalama sıra |
|---|---:|
| Raw-Ridge | 3 |
| Standard-GP | 3 |
| DepthLimit-GP | 4.25 |
| CPP-GP | 2.875 |
| NSGA2-GP | 3.75 |
| SHM-GP | 4.125 |

| İlk yöntem | İkinci yöntem | Wilcoxon p | Holm p | A12 |
|---|---|---:|---:|---:|
| Raw-Ridge | Standard-GP | 0.4609375 | 1 | 0.546875 |
| Raw-Ridge | DepthLimit-GP | 0.3828125 | 1 | 0.609375 |
| Raw-Ridge | CPP-GP | 0.4609375 | 1 | 0.546875 |
| Raw-Ridge | NSGA2-GP | 0.4609375 | 1 | 0.609375 |
| Raw-Ridge | SHM-GP | 0.25 | 1 | 0.5625 |
| Standard-GP | DepthLimit-GP | 0.109375 | 1 | 0.578125 |
| Standard-GP | CPP-GP | 0.3828125 | 1 | 0.453125 |
| Standard-GP | NSGA2-GP | 0.84375 | 1 | 0.53125 |
| Standard-GP | SHM-GP | 0.546875 | 1 | 0.515625 |
| DepthLimit-GP | CPP-GP | 0.546875 | 1 | 0.4375 |
| DepthLimit-GP | NSGA2-GP | 0.1484375 | 1 | 0.46875 |
| DepthLimit-GP | SHM-GP | 0.3828125 | 1 | 0.484375 |
| CPP-GP | NSGA2-GP | 0.25 | 1 | 0.5625 |
| CPP-GP | SHM-GP | 0.0546875 | 0.8203125 | 0.53125 |
| NSGA2-GP | SHM-GP | 0.84375 | 1 | 0.46875 |

## Aşırı Uyum Farkı (`overfit_gap`)

Blok sayısı: 8; Friedman ki-kare: 26.4285714286; p-değeri: 7.36797872013e-05

8 blokla erişilebilecek en küçük Holm düzeltmeli ikili p-değeri 0.1172'dir; hiçbir çift α=0.05 düzeyine ulaşamaz.

| Yöntem | Ortalama sıra |
|---|---:|
| Raw-Ridge | 1.125 |
| Standard-GP | 4.125 |
| DepthLimit-GP | 4.75 |
| CPP-GP | 2.625 |
| NSGA2-GP | 3.125 |
| SHM-GP | 5.25 |

| İlk yöntem | İkinci yöntem | Wilcoxon p | Holm p | A12 |
|---|---|---:|---:|---:|
| Raw-Ridge | Standard-GP | 0.0078125 | 0.1171875 | 0.1875 |
| Raw-Ridge | DepthLimit-GP | 0.0078125 | 0.1171875 | 0.171875 |
| Raw-Ridge | CPP-GP | 0.0078125 | 0.1171875 | 0.265625 |
| Raw-Ridge | NSGA2-GP | 0.015625 | 0.15625 | 0.3125 |
| Raw-Ridge | SHM-GP | 0.0078125 | 0.1171875 | 0.15625 |
| Standard-GP | DepthLimit-GP | 0.25 | 1 | 0.46875 |
| Standard-GP | CPP-GP | 0.0546875 | 0.4921875 | 0.609375 |
| Standard-GP | NSGA2-GP | 0.4609375 | 1 | 0.578125 |
| Standard-GP | SHM-GP | 0.25 | 1 | 0.453125 |
| DepthLimit-GP | CPP-GP | 0.0546875 | 0.4921875 | 0.59375 |
| DepthLimit-GP | NSGA2-GP | 0.109375 | 0.765625 | 0.578125 |
| DepthLimit-GP | SHM-GP | 0.3125 | 1 | 0.4375 |
| CPP-GP | NSGA2-GP | 0.1953125 | 1 | 0.453125 |
| CPP-GP | SHM-GP | 0.0078125 | 0.1171875 | 0.375 |
| NSGA2-GP | SHM-GP | 0.3828125 | 1 | 0.4375 |

## Toplam Düğüm (`total_nodes`)

Blok sayısı: 8; Friedman ki-kare: 27.8993710692; p-değeri: 1.30725588451e-05

8 blokla erişilebilecek en küçük Holm düzeltmeli ikili p-değeri 0.07812'dir; hiçbir çift α=0.05 düzeyine ulaşamaz.

| Yöntem | Ortalama sıra |
|---|---:|
| Standard-GP | 4.375 |
| DepthLimit-GP | 3.125 |
| CPP-GP | 1.5625 |
| NSGA2-GP | 1.4375 |
| SHM-GP | 4.5 |

| İlk yöntem | İkinci yöntem | Wilcoxon p | Holm p | A12 |
|---|---|---:|---:|---:|
| Standard-GP | DepthLimit-GP | 0.0078125 | 0.078125 | 0.7578125 |
| Standard-GP | CPP-GP | 0.0078125 | 0.078125 | 1 |
| Standard-GP | NSGA2-GP | 0.0078125 | 0.078125 | 1 |
| Standard-GP | SHM-GP | 1 | 1 | 0.46875 |
| DepthLimit-GP | CPP-GP | 0.0078125 | 0.078125 | 0.9921875 |
| DepthLimit-GP | NSGA2-GP | 0.0078125 | 0.078125 | 1 |
| DepthLimit-GP | SHM-GP | 0.015625 | 0.078125 | 0.1875 |
| CPP-GP | NSGA2-GP | 0.498194056584 | 0.996388113168 | 0.5078125 |
| CPP-GP | SHM-GP | 0.0078125 | 0.078125 | 0.0234375 |
| NSGA2-GP | SHM-GP | 0.0078125 | 0.078125 | 0 |

## Azami Derinlik (`max_depth`)

Blok sayısı: 8; Friedman ki-kare: 26.8903225806; p-değeri: 2.09200654405e-05

8 blokla erişilebilecek en küçük Holm düzeltmeli ikili p-değeri 0.07812'dir; hiçbir çift α=0.05 düzeyine ulaşamaz.

| Yöntem | Ortalama sıra |
|---|---:|
| Standard-GP | 4.4375 |
| DepthLimit-GP | 2.5625 |
| CPP-GP | 2 |
| NSGA2-GP | 1.4375 |
| SHM-GP | 4.5625 |

| İlk yöntem | İkinci yöntem | Wilcoxon p | Holm p | A12 |
|---|---|---:|---:|---:|
| Standard-GP | DepthLimit-GP | 0.0078125 | 0.078125 | 1 |
| Standard-GP | CPP-GP | 0.0078125 | 0.078125 | 0.9609375 |
| Standard-GP | NSGA2-GP | 0.0078125 | 0.078125 | 0.9921875 |
| Standard-GP | SHM-GP | 0.527089256866 | 0.828432356485 | 0.453125 |
| DepthLimit-GP | CPP-GP | 0.200825122695 | 0.602475368085 | 0.6875 |
| DepthLimit-GP | NSGA2-GP | 0.0234375 | 0.09375 | 0.875 |
| DepthLimit-GP | SHM-GP | 0.0078125 | 0.078125 | 0 |
| CPP-GP | NSGA2-GP | 0.414216178243 | 0.828432356485 | 0.5546875 |
| CPP-GP | SHM-GP | 0.0078125 | 0.078125 | 0.0390625 |
| NSGA2-GP | SHM-GP | 0.0078125 | 0.078125 | 0 |

## Vanneschi Bloat İndeksi (`bloat_index_final`)

Blok sayısı: 8; Friedman ki-kare: 29.3; p-değeri: 6.79360327739e-06

8 blokla erişilebilecek en küçük Holm düzeltmeli ikili p-değeri 0.07812'dir; hiçbir çift α=0.05 düzeyine ulaşamaz.

| Yöntem | Ortalama sıra |
|---|---:|
| Standard-GP | 4.5 |
| DepthLimit-GP | 3.125 |
| CPP-GP | 2 |
| NSGA2-GP | 1 |
| SHM-GP | 4.375 |

| İlk yöntem | İkinci yöntem | Wilcoxon p | Holm p | A12 |
|---|---|---:|---:|---:|
| Standard-GP | DepthLimit-GP | 0.0078125 | 0.078125 | 0.765625 |
| Standard-GP | CPP-GP | 0.0078125 | 0.078125 | 1 |
| Standard-GP | NSGA2-GP | 0.0078125 | 0.078125 | 1 |
| Standard-GP | SHM-GP | 0.84375 | 0.84375 | 0.515625 |
| DepthLimit-GP | CPP-GP | 0.0078125 | 0.078125 | 0.96875 |
| DepthLimit-GP | NSGA2-GP | 0.0078125 | 0.078125 | 1 |
| DepthLimit-GP | SHM-GP | 0.015625 | 0.078125 | 0.21875 |
| CPP-GP | NSGA2-GP | 0.0078125 | 0.078125 | 0.75 |
| CPP-GP | SHM-GP | 0.0078125 | 0.078125 | 0.03125 |
| NSGA2-GP | SHM-GP | 0.0078125 | 0.078125 | 0 |

## Çalışma Süresi (sn) (`runtime_sec`)

Blok sayısı: 8; Friedman ki-kare: 38.6428571429; p-değeri: 2.80216403046e-07

8 blokla erişilebilecek en küçük Holm düzeltmeli ikili p-değeri 0.1172'dir; hiçbir çift α=0.05 düzeyine ulaşamaz.

| Yöntem | Ortalama sıra |
|---|---:|
| Raw-Ridge | 1 |
| Standard-GP | 5.125 |
| DepthLimit-GP | 4 |
| CPP-GP | 2.75 |
| NSGA2-GP | 2.25 |
| SHM-GP | 5.875 |

| İlk yöntem | İkinci yöntem | Wilcoxon p | Holm p | A12 |
|---|---|---:|---:|---:|
| Raw-Ridge | Standard-GP | 0.0078125 | 0.1171875 | 0 |
| Raw-Ridge | DepthLimit-GP | 0.0078125 | 0.1171875 | 0 |
| Raw-Ridge | CPP-GP | 0.0078125 | 0.1171875 | 0 |
| Raw-Ridge | NSGA2-GP | 0.0078125 | 0.1171875 | 0 |
| Raw-Ridge | SHM-GP | 0.0078125 | 0.1171875 | 0 |
| Standard-GP | DepthLimit-GP | 0.0078125 | 0.1171875 | 0.796875 |
| Standard-GP | CPP-GP | 0.0078125 | 0.1171875 | 0.890625 |
| Standard-GP | NSGA2-GP | 0.0078125 | 0.1171875 | 1 |
| Standard-GP | SHM-GP | 0.015625 | 0.1171875 | 0.328125 |
| DepthLimit-GP | CPP-GP | 0.0078125 | 0.1171875 | 0.796875 |
| DepthLimit-GP | NSGA2-GP | 0.0078125 | 0.1171875 | 1 |
| DepthLimit-GP | SHM-GP | 0.0078125 | 0.1171875 | 0.171875 |
| CPP-GP | NSGA2-GP | 0.0390625 | 0.1171875 | 0.78125 |
| CPP-GP | SHM-GP | 0.0078125 | 0.1171875 | 0.0625 |
| NSGA2-GP | SHM-GP | 0.0078125 | 0.1171875 | 0 |
