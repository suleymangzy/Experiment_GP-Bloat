# Genetik Programlama ile Öznitelik İnşasında Şişme (Bloat) Kontrolü: Kontrollü Bir Karşılaştırma

## Özet

Genetik programlamada (GP) programlar, uygunlukta karşılığı olmayan bir büyüme eğilimi gösterir (*bloat*). Bu çalışma, GP tabanlı regresyon öznitelik inşasında dört şişme kontrol yaklaşımını (derinlik sınırı, kovaryant cimrilik baskısı, NSGA-II, anlamsal hoist mutasyonu), kontrolsüz GP'yi ve GP'siz Ridge regresyonunu aynı koşullarda karşılaştırır. Deney 8 PMLB veri kümesi × 6 yöntem × 15 tohum = **720 koşudan** oluşur.

Temel bulgular:

* CPP-GP ve NSGA2-GP, toplam düğüm sayısını Standard-GP'ye göre medyanda yaklaşık **dörtte bire** indirdi (8/8 veri kümesinde anlamlı).
* Hiçbir GP yöntemi, hiçbir veri kümesinde test R² bakımından Standard-GP'den anlamlı biçimde ayrışmadı. Bu, eşdeğerlik kanıtı değildir.
* GP'siz Raw-Ridge güçlü bir referanstır: aşırı uyum farkı 7/8 veri kümesinde Standard-GP'den anlamlı biçimde küçüktür.

Çalıştırılmış tablolar, testler ve şekiller [`GP_Bloat_Experiment.ipynb`](GP_Bloat_Experiment.ipynb) dosyasındadır.

## 1. Araştırma soruları

* **AS1 (yapı):** Kontrol yöntemleri, kontrolsüz GP'ye göre model boyutunu ne ölçüde azaltır?
* **AS2 (genelleme):** Boyut kontrolü test başarımını ve aşırı uyumu nasıl etkiler?
* **AS3 (maliyet):** Yöntemlerin hesaplama süresi nasıl farklılaşır?

## 2. İlgili çalışmalar

Şişme, GP'nin temel sorunlarından biridir [1, 2]. Başlıca önlemler arasında derinlik sınırları [1, 3], cimrilik baskısı [4], boyutu ikinci amaç olarak ele alan çok amaçlı seçilim [5] ve özel varyasyon operatörleri bulunur. Luke ve Panait [6] farklı kontrol yöntemlerini deneysel olarak karşılaştırmıştır. Zhang ve arkadaşları [7], öznitelik inşası için anlamsal hoist mutasyonunu önermiştir. Bu depo, söz konusu ailelerden birer temsilciyi ortak temsil, bütçe ve veri bölmeleriyle karşılaştırır.

## 3. Yöntem

### 3.1 Temsil ve ortak evrimsel döngü

Her birey 1–10 ifade ağacından oluşur; her ağaç bir öznitelik üretir. Öznitelikler eğitim istatistikleriyle standartlaştırılır ve Ridge regresyonuna verilir. Uygunluk, eğitim RMSE'sidir.

| Bileşen | Ayar |
|---|---|
| Popülasyon / nesil | 200 / 100 |
| Başlatma | Rampalı yarı-yarıya, derinlik 2–6 (yaprak derinliği 1); ağaç sayısı düzgün dağılımla 1–10 |
| Fonksiyon kümesi | `+`, `−`, `×`, analitik bölüm AQ(a,b)=a/√(1+b²) [8], `sin`, `cos`, √\|a\|, `neg` |
| Terminaller | Standartlaştırılmış girdi sütunları |
| Sayısal koruma | Düğüm çıktıları [−10⁶, 10⁶] aralığına kırpılır |
| Seçilim | 7'li turnuva |
| Varyasyon | 0,8 olasılıkla alt ağaç çaprazlaması, aksi durumda mutasyon |
| Elitizm | 2 birey (NSGA2-GP dışında) |
| Derinlik sınırı | 17; DepthLimit-GP için 6. Sınırı aşan yavru yerine ebeveyn kullanılır |
| Ridge | α ∈ `logspace(-3, 2, 6)`, leave-one-out seçimi |

### 3.2 Karşılaştırılan yöntemler

| Yöntem | Şişme kontrolü | Nihai modelin seçimi |
|---|---|---|
| Raw-Ridge | GP yok; özgün özniteliklerle RidgeCV | – |
| Standard-GP | Yalnızca gevşek güvenlik sınırı (17) | En düşük eğitim RMSE |
| DepthLimit-GP | Ağaç başına derinlik ≤ 6 | En düşük eğitim RMSE |
| CPP-GP | Kovaryant cimrilik baskısı [4] | En düşük cezalı uygunluk |
| NSGA2-GP | (RMSE, düğüm sayısı) için baskın olmayan sıralama ve kalabalık mesafesi [5] | İlk cephede en düşük RMSE |
| SHM-GP | Anlamsal hoist mutasyonu ve yinelenen öznitelik eleme [7] | En düşük eğitim RMSE |

**CPP-GP.** Her nesilde f = −RMSE ve ℓ = toplam düğüm sayısı ile

```
c = max(0, Cov(ℓ, f) / Var(ℓ))      cezalı uygunluk (en küçüklenir) = RMSE + c·ℓ
```

hesaplanır. Özgün yöntemden farklı olarak negatif katsayı sıfıra kırpılır (büyüme ödüllendirilmez). Özgün türetim uygunlukla orantılı seçilimi varsaydığından, turnuva seçiliminde ortalama boyutun sabit kalacağı garanti edilmez.

**NSGA2-GP.** Ebeveyn ve yavrulardan (μ+λ) çevresel seçim yapılır; ikili yerine 7'li turnuva kullanılır.

**SHM-GP.** Mutasyon noktasındaki alt ağaç, çıktısı merkezlenmiş hedefle mutlak kosinüs benzerliği en yüksek olan alt düğümüne taşınır; nokta yapraksa standart alt ağaç mutasyonu uygulanır. Eğitim çıktısı birebir aynı olan öznitelikler elenir. Bu, [7]'deki operatörün **basitleştirilmiş bir uygulamasıdır**; bulgular özgün yönteme genellenmemelidir.

### 3.3 Veri ve deney protokolü

Veriler PMLB'den alınmıştır [9].

| Veri kümesi | Örnek | Öznitelik |
|---|---:|---:|
| 192_vineyard | 52 | 2 |
| 210_cloud | 108 | 5 |
| 228_elusage | 55 | 2 |
| 505_tecator | 240 | 124 |
| 547_no2 | 500 | 7 |
| 666_rmftsa_ladata | 508 | 10 |
| 1027_ESL | 488 | 4 |
| 1028_SWD | 1000 | 10 |

Her tohum (0–14) karıştırılmış bir 80:20 eğitim/test bölmesi üretir; altı yöntem aynı bölmeyi kullanır. Standartlaştırma ve model seçimi yalnızca eğitim verisiyle yapılır. Test verisi evrim tamamlandıktan sonra değerlendirilir.

### 3.4 Ölçütler

* **Test R²** ve **aşırı uyum farkı** = eğitim R² − test R².
* **Toplam düğüm** ve **azami derinlik** (nihai birey).
* **Bloat indeksi** [10]: (ortalama boyuttaki göreli değişim) / (ortalama eğitim RMSE'sindeki göreli iyileşme). Paydanın alt sınırı 10⁻⁶'dır. Negatif değer, ortalama uygunluk iyileşirken popülasyonun küçüldüğünü gösterir.
* **Çalışma süresi:** evrim ve model uydurma süresi.

Raw-Ridge ağaç içermediğinden yapısal ölçütlerin karşılaştırmasına girmez.

### 3.5 İstatistiksel analiz

* **Veri kümeleri arası** [11]: veri kümesi başına tohum medyanları üzerinde Friedman testi [12]; tüm yöntem çiftleri için Wilcoxon işaretli sıra testi [13], Holm düzeltmesi [14] ve Vargha–Delaney A12 etki büyüklüğü [15].
* **Veri kümesi içi:** Standard-GP'ye karşı tohum eşleştirmeli Wilcoxon testi; Holm düzeltmesi ölçüt başına tüm (veri kümesi, yöntem) karşılaştırmalarına uygulanır.

Anlamlılık düzeyi α = 0,05'tir.

## 4. Bulgular

### 4.1 Genel görünüm

Koşu düzeyinde medyanlar; düğüm oranı, aynı veri kümesi ve tohumda Standard-GP'ye göre eşleştirilmiştir.

| Yöntem | Test R² | Aşırı uyum farkı | Toplam düğüm | Azami derinlik | Bloat indeksi | Süre (sn) | Düğüm oranı |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw-Ridge | 0,647 | 0,013 | – | – | – | 0,003 | – |
| Standard-GP | 0,583 | 0,141 | 102 | 11 | 4,18 | 16,6 | 1,00 |
| DepthLimit-GP | 0,591 | 0,104 | 72 | 6 | 2,17 | 13,8 | 0,71 |
| CPP-GP | 0,651 | 0,081 | 26 | 5 | −0,70 | 10,0 | 0,25 |
| NSGA2-GP | 0,571 | 0,100 | 27 | 4 | −1,88 | 6,8 | 0,25 |
| SHM-GP | 0,582 | 0,120 | 101,5 | 11 | 4,27 | 17,9 | 0,95 |

### 4.2 Veri kümeleri arası sıralama

Ortalama Friedman sırası (küçük daha iyi):

| Yöntem | Test R² | Aşırı uyum farkı | Toplam düğüm | Bloat indeksi | Süre |
|---|---:|---:|---:|---:|---:|
| Raw-Ridge | 3,00 | 1,13 | – | – | 1,00 |
| Standard-GP | 3,00 | 4,13 | 4,38 | 4,50 | 5,13 |
| DepthLimit-GP | 4,25 | 4,75 | 3,13 | 3,13 | 4,00 |
| CPP-GP | 2,88 | 2,63 | 1,56 | 2,00 | 2,75 |
| NSGA2-GP | 3,75 | 3,13 | 1,44 | 1,00 | 2,25 |
| SHM-GP | 4,13 | 5,25 | 4,50 | 4,38 | 5,88 |
| **Friedman p** | 0,499 | 7,4·10⁻⁵ | 1,3·10⁻⁵ | 6,8·10⁻⁶ | 2,8·10⁻⁷ |

İkili karşılaştırmaların hiçbiri Holm düzeltmesi sonrasında anlamlı değildir. Bu, sekiz blokla kaçınılmazdır: erişilebilecek en küçük düzeltilmiş p-değeri 15 çift için 0,117, 10 çift için 0,078'dir.

### 4.3 Veri kümesi içi karşılaştırmalar

Standard-GP'ye göre anlamlı biçimde iyi / farksız / kötü olan veri kümesi sayısı:

| Yöntem | Test R² | Aşırı uyum farkı | Toplam düğüm |
|---|:---:|:---:|:---:|
| Raw-Ridge | 2/6/0 | 7/1/0 | – |
| DepthLimit-GP | 0/8/0 | 0/8/0 | 5/3/0 |
| CPP-GP | 0/8/0 | 3/5/0 | 8/0/0 |
| NSGA2-GP | 0/8/0 | 4/4/0 | 8/0/0 |
| SHM-GP | 0/8/0 | 0/8/0 | 0/8/0 |

![Test R² ve model boyutu ödünleşimi](results/figures/fig3_accuracy_vs_size_pareto.png)

*Veri kümesi başına medyan ve çeyrekler arası aralık; kesikli çizgi Raw-Ridge'in medyan test R² değeridir.*

## 5. Tartışma

* **AS1:** Boyutu doğrudan cezalandıran (CPP) veya amaç olarak ele alan (NSGA2) yöntemler en güçlü küçülmeyi sağladı. Derinlik sınırı kısmi etki gösterdi; yalnızca ağaç derinliğini kısıtlar, ağaç sayısını değil. SHM-GP boyutu anlamlı biçimde azaltmadı. Olası bir açıklama, hoist'in yalnızca mutasyonda devreye girmesi ve büyümenin çaprazlamayla sürmesidir; bu varsayım ayrıca sınanmadı.
* **AS2:** Küçülmeye eşlik eden bir test R² kaybı saptanmadı. CPP-GP ve NSGA2-GP bazı veri kümelerinde aşırı uyumu azalttı. GP'nin Raw-Ridge'e genel bir üstünlüğü ise görülmedi; Standard-GP iki veri kümesinde anlamlı biçimde geride kaldı.
* **AS3:** GP yöntemleri arasında medyan süre NSGA2-GP'de en düşük, SHM-GP'de en yüksektir. Daha küçük ağaçların daha ucuz değerlendirilmesi bununla tutarlıdır.

## 6. Geçerliliğe yönelik tehditler

* **İç geçerlilik:** Model seçimi için ayrı doğrulama kümesi yoktur. Nihai model seçim kuralı yöntemler arasında farklıdır (§3.2). CPP ve SHM, §3.2'de belirtilen uyarlamaları içerir.
* **Dış geçerlilik:** En çok 1000 örnekli sekiz veri kümesi, tek bir aşağı akış öğrenicisi (Ridge) ve ayarlanmamış sabit hiperparametreler kullanıldı.
* **Yapı geçerliliği:** Düğüm sayısı işlevsel karmaşıklığı ölçmez. Bloat indeksi, iyileşme sıfıra yakınken aşırı büyür; bu nedenle medyanlar raporlanır.
* **Sonuç geçerliliği:** Sekiz blok ikili testlerin gücünü sınırlar. Tohumlar aynı verinin örtüşen bölmeleri olduğundan veri kümesi içi p-değerleri betimleyicidir.
* **Küçük örneklem:** 192_vineyard ve 228_elusage test kümeleri 11 örneklidir; R² çok değişkendir ve negatif olabilir. 505_tecator'da ise tüm yöntemlerin medyan R² değeri 0,99'un üzerindedir (tavan etkisi).
* **Süre ölçümü:** Süreler 12 mantıksal işlemcide paralel yük altında ölçülmüştür; donanıma bağlıdır.

## 7. Sonuç ve gelecek çalışmalar

Bu deney koşullarında kovaryant cimrilik baskısı ve NSGA-II, saptanabilir bir test başarımı kaybı olmadan belirgin biçimde daha küçük modeller üretti. Daha güçlü çıkarım için daha çok ve daha büyük veri kümesi, doğrulama tabanlı model seçimi, hiperparametre duyarlılık analizi, eşdeğerlik testleri ve SHM'nin özgün biçiminin uygulanması gerekir.

## 8. Yeniden üretilebilirlik

### Kurulum ve çalıştırma

Windows PowerShell ve Python 3.10:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:OMP_NUM_THREADS="1"; $env:OPENBLAS_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"
.\.venv\Scripts\python.exe src\run_experiment.py --n-jobs -1   # koşular, CSV ve raporlar
.\.venv\Scripts\python.exe src\verify_results.py               # 8 doğrulama denetimi
.\.venv\Scripts\python.exe src\plot_results.py                 # 5 şekil
.\.venv\Scripts\python.exe src\report.py                       # yalnızca raporları yeniler
.\.venv\Scripts\python.exe -m unittest discover -s src -p "test_*.py"
.\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace GP_Bloat_Experiment.ipynb --ExecutePreprocessor.timeout=1800
```

Depodaki checkpoint'ler sayesinde `run_experiment.py` tamamlanmış koşuları yeniden hesaplamaz. `data.py`, `gp_core.py`, `methods.py`, `metrics.py` veya `run_experiment.py` değişirse kod özeti uyuşmaz ve betik hata verir; yeni bir tam koşu için `results\checkpoints` dizinini taşıyın. Kayıtlı tam koşu 12 mantıksal işlemcide yaklaşık 704 saniye sürmüştür ([`run_metadata.json`](results/run_metadata.json)).

`--smoke` seçeneği küçük bir deneme koşusunu `results\smoke` dizinine yazar. `--seeds`, `--pop-size` ve `--generations` bütçeyi değiştirir.

### Doğrulama denetimleri

| Denetim | Sınanan özellik |
|---|---|
| Bütünlük | 720 benzersiz satır, tam bütçe, beklenmeyen NaN/Inf yok |
| Bölme adaleti | Aynı veri kümesi ve tohumda altı yöntem aynı bölmeyi kullanır |
| Kanarya değişikliği | Test satırlarını bozmak eğitilen modeli değiştirmez |
| Hedef permütasyonu | Karıştırılmış eğitim hedefiyle test R² ≤ 0,10 |
| Sentetik veri | Bilinen işlevde tüm GP yöntemleri test R² ≥ 0,90 |
| Yöntem ayrışması | Derinlik ihlali yok; CPP, NSGA-II ve SHM mekanizmaları etkin |
| Determinizm | Aynı ortamda yinelenen iki tam koşu kayıtla örtüşür (≤ 10⁻¹²) |
| İstatistik denetimi | Test sonuçları bağımsız olarak yeniden hesaplanır |

Son sonuç: [**8/8 PASS**](results/verification_report.md). Sızıntı ve sentetik veri denetimleri sabit tohumlu ampirik kontrollerdir, matematiksel kanıt değildir. Farklı platformlarda bit düzeyinde eşitlik garanti edilmez.

### Çıktılar

| Dosya (`results\`) | İçerik |
|---|---|
| `raw_results.csv` | Koşu başına tüm ölçütler |
| `generation_curves.csv` | Nesil başına eğriler |
| `summary_table.md`, `.tex` | Medyan [Q1, Q3] özet tabloları |
| `stat_tests.md` | Friedman, ikili Wilcoxon–Holm, A12 |
| `per_dataset_tests.md` | Veri kümesi içi testler |
| `verification_report.md` | Doğrulama kanıtları |
| `figures\` | Beş gri tonlamalı 300 DPI şekil |
| `checkpoints\` | Koşu başına veri, kod ve bütçe özetli kayıtlar |

```
src\
  data.py             veri yükleme ve bölme
  gp_core.py          ifade ağaçları ve Ridge değerlendirmesi
  methods.py          altı yöntem
  metrics.py          yapısal ölçütler ve bloat indeksi
  run_experiment.py   paralel, sürdürülebilir deney yürütücüsü
  report.py           özet tablolar ve istatistikler
  verify_results.py   doğrulama denetimleri
  plot_results.py     şekiller
  test_gp_core.py     birim testleri
```

## Kaynakça

1. Koza, J. R. (1992). *Genetic Programming: On the Programming of Computers by Means of Natural Selection*. MIT Press.
2. Langdon, W. B., & Poli, R. (1998). Fitness causes bloat. *Soft Computing in Engineering Design and Manufacturing*, 13–22. [doi](https://doi.org/10.1007/978-1-4471-0427-8_2)
3. Silva, S., & Costa, E. (2009). Dynamic limits for bloat control in genetic programming and a review of past and current bloat theories. *Genetic Programming and Evolvable Machines*, 10(2), 141–179. [doi](https://doi.org/10.1007/s10710-008-9075-9)
4. Poli, R., & McPhee, N. F. (2008). Parsimony pressure made easy. *GECCO '08*, 1267–1274. [doi](https://doi.org/10.1145/1389095.1389340)
5. Deb, K., Pratap, A., Agarwal, S., & Meyarivan, T. (2002). A fast and elitist multiobjective genetic algorithm: NSGA-II. *IEEE Transactions on Evolutionary Computation*, 6(2), 182–197. [doi](https://doi.org/10.1109/4235.996017)
6. Luke, S., & Panait, L. (2006). A comparison of bloat control methods for genetic programming. *Evolutionary Computation*, 14(3), 309–344. [doi](https://doi.org/10.1162/evco.2006.14.3.309)
7. Zhang, H., Chen, Q., Xue, B., Banzhaf, W., & Zhang, M. (2024). A semantic-based hoist mutation operator for evolutionary feature construction in regression. *IEEE Transactions on Evolutionary Computation*, 28(6), 1689–1703. [doi](https://doi.org/10.1109/TEVC.2023.3331234)
8. Ni, J., Drieberg, R. H., & Rockett, P. I. (2013). The use of an analytic quotient operator in genetic programming. *IEEE Transactions on Evolutionary Computation*, 17(1), 146–152. [doi](https://doi.org/10.1109/TEVC.2012.2195319)
9. Romano, J. D., et al. (2021). PMLB v1.0: an open-source dataset collection for benchmarking machine learning methods. *Bioinformatics*, 38(3), 878–880. [doi](https://doi.org/10.1093/bioinformatics/btab727)
10. Vanneschi, L., Castelli, M., & Silva, S. (2010). Measuring bloat, overfitting and functional complexity in genetic programming. *GECCO '10*, 877–884. [doi](https://doi.org/10.1145/1830483.1830643)
11. Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *Journal of Machine Learning Research*, 7, 1–30.
12. Friedman, M. (1937). The use of ranks to avoid the assumption of normality implicit in the analysis of variance. *Journal of the American Statistical Association*, 32(200), 675–701. [doi](https://doi.org/10.1080/01621459.1937.10503522)
13. Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics Bulletin*, 1(6), 80–83. [doi](https://doi.org/10.2307/3001968)
14. Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
15. Vargha, A., & Delaney, H. D. (2000). A critique and improvement of the CL common language effect size statistics of McGraw and Wong. *Journal of Educational and Behavioral Statistics*, 25(2), 101–132. [doi](https://doi.org/10.3102/10769986025002101)
