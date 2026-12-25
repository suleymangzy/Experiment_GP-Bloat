# Doğrulama raporu

Raw-Ridge bloat indeksi tanımsızdır; 120 eksik değeri izin verilen tek eksik sayısal değer grubudur.

| Kontrol | Sonuç | Kanıt |
|---|---|---|
| Bütünlük | PASS | Tam bütçeli 720 benzersiz satır; en büyük fark hatası 0; temel yöntemin 120 bloat değeri beklendiği gibi tanımsız. |
| Bölme adaleti | PASS | 120 veri kümesi/tohum grubu; her birinde altı yöntem ve bağımsız olarak yeniden hesaplanan tek bölme özeti var. |
| Sızıntı A: kanarya değişikliği | PASS | Bölmeden önce bozulan test satırları eğitim matrisini değiştirmedi; altı yöntemin modeli, eğitim R2'si ve nesil eğrileri birebir aynı. |
| Sızıntı B: hedef permütasyonu | PASS | En yüksek test R2=-0.0575119; puanlar={'Raw-Ridge': -0.05751188346565361, 'Standard-GP': -0.1424480655429312, 'DepthLimit-GP': -0.1424480655429312, 'CPP-GP': -0.11274321363204964, 'NSGA2-GP': -0.10578057379554306, 'SHM-GP': -0.09273472513086167} |
| Uygulama tutarlılığı: sentetik veri | PASS | En düşük test R2=1; puanlar={'Standard-GP': 0.9999999999993601, 'DepthLimit-GP': 0.9999999999993601, 'CPP-GP': 0.9999999999934639, 'NSGA2-GP': 0.9999999999963799, 'SHM-GP': 0.9999999999994698} |
| Yöntem ayrışması ve sayaçlar | PASS | 120 derinlik sınırlı koşu, ihlal=0; tam bütçeli 120/120 çift ayrıştı; sayaç toplamları={'cpp_positive_generations': 7168, 'pareto_multiple_generations': 12120, 'hoist_count': 217293, 'dedup_count': 208982}. |
| Bit düzeyinde determinizm | PASS | İki tam koşu ['1027_ESL/SHM-GP/11', '1027_ESL/CPP-GP/1']; en büyük fark=0. |
| Bağımsız istatistiksel denetim | PASS | 270 Friedman, sıra, Wilcoxon, Holm ve A12 karşılaştırması; en büyük mutlak fark=4.52e-11. |

**8/8 PASS**
