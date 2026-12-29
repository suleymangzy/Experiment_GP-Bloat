# Tez Bölüm 3 — veri seçimi

PMLB kataloğunu ve bağımlılıklarını kurmak için:

```powershell
.\.venv\Scripts\python.exe -m pip install -r shm_repro\requirements.txt
```

Katalogdaki regresyon veri kümelerinden 2000'den az örnekli olanları seçmek
ve kök dizindeki `datasets.csv` dosyasını oluşturmak için:

```powershell
.\.venv\Scripts\python.exe -m shm_repro.datasets
.\.venv\Scripts\python.exe -m unittest shm_repro.test_datasets
```

Kayıt sayısı 98 değilse komut filtrelenmiş listeyi kaydeder, hata koduyla
durur ve listeyi elle düzeltmez. Seçim ve sınırlamaları için
`docs\DEVIATIONS.md` dosyasına bakın. Metaveri kaynağı `config.yaml` içinde
değiştirilebilir; varsayılan paketle gelen dosyadır.

## Temsil ve operatörler

`shm_repro.trees`, değişmez ifade ağaçları, vektörel işleçler, rampalı
yarı-yarıya başlatma ve çok ağaçlı çaprazlama/mutasyon içerir. Derinlik
kenar sayısıdır: tek yapraklı ağacın kökü **0**, çocuğu **1** derinliğindedir.
Temsil ayarları `config.yaml` içindedir; tezde belirtilmeyen seçimlerin
gerekçeleri `docs\DEVIATIONS.md` dosyasındadır.

```powershell
.\.venv\Scripts\python.exe -m unittest shm_repro.test_datasets shm_repro.test_trees
```

## Ridge ve LOOCV

`shm_repro.ridge.fit_individual`, yalnızca dış eğitim verisini alarak girdi,
hedef ve oluşturulmuş özellik ölçekleyicilerini fit eder. Ridge için α
değerleri `config.yaml` içindedir; örnek başına LOOCV kare hataları
standartlaştırılmış hedef ölçeğindedir. Tahminler özgün hedef ölçeğine
döndürülür. Sabit ön işleme ile LOOCV arasındaki sınırlama için
`docs\DEVIATIONS.md` dosyasına bakın.

```powershell
.\.venv\Scripts\python.exe -m unittest shm_repro.test_datasets shm_repro.test_trees shm_repro.test_ridge
```

## SHM ve entegrasyon pilotu

`shm_repro.semantic`, eğitim verisi üzerinde hoist, hash, budamalar ve
epsilon-lexicase uygular; değişen bireyler seçimden önce yeniden
değerlendirilir. Aşama 4 testleri:

```powershell
.\.venv\Scripts\python.exe -m unittest shm_repro.test_datasets shm_repro.test_trees shm_repro.test_ridge shm_repro.test_semantic
```

Küçük bütçeli bir pilot için yerel PMLB önbelleği gereklidir:

```powershell
.\.venv\Scripts\python.exe -m shm_repro.pilot --dataset 192_vineyard --population 12 --generations 3 --seed 0 --elites 2
```

Çıktılar `results_thesis\pilot_stage4` içindedir; mevcut pilot dosyaları
üzerine yazılmaz. Bu deney tezin yeniden üretildiğini iddia etmez.

## DepthLimit ve checkpoint'li süre ölçümü

Seçilen veri kümelerinin PMLB dosyalarını `results_thesis\datasets_cache`
altında bulundurun; bu üç dosya aşağıdaki komutla indirilebilir. Uzak veri
kaynağı değişebilir; kullanılan yerel dosyaların özetleri
`results_thesis\timing_profile\datasets.md` içindedir. Her koşu kendi
dizinine atomik `checkpoint.json` yazar; aynı komutla devam edilir. Aynı
çıktı dizinine eşzamanlı iki süreç başlatılmamalıdır. Kod, veri, yapılandırma
veya parametreler farklıysa devam reddedilir. Önbellek belleğini
`--cache-entries` ile ayarlayın; `0` önbelleği kapatır. BLAS tek iş
parçacığıyla çalıştırılır.

```powershell
.\.venv\Scripts\python.exe -c "from pmlb import fetch_data; [fetch_data(n,local_cache_dir='results_thesis\datasets_cache',dropna=False) for n in ('1089_USCrime','556_analcatdata_apnea2','4544_GeographicalOriginalofMusic')]"
.\.venv\Scripts\python.exe -m unittest shm_repro.test_datasets shm_repro.test_trees shm_repro.test_ridge shm_repro.test_semantic shm_repro.test_benchmark
.\.venv\Scripts\python.exe -m shm_repro.benchmark --dataset 1089_USCrime --method SHM-GP --seed 0
.\.venv\Scripts\python.exe -m shm_repro.benchmark --dataset 1089_USCrime --method DepthLimit --seed 0
```

Varsayılan bütçe 1000 birey, 100 yavru üretim turu ve 10 elittir; başlangıçla
birlikte 101 popülasyon değerlendirilir. `summary.json` ve
`generation_curves.csv` koşu bitince yazılır. 100 turdan az bütçeler yalnız
pilot olarak kullanılmalıdır ve tez deneyi değildir.

## Küçültülmüş tekrar

Seçim ve önceden kaydedilmiş analiz planı
`results_thesis\reduced_replication` içindedir. Önce belirtilen PMLB dosyaları
aynı dizindeki `datasets_cache` altına alınır. Tam bütçeli sekiz yürütmeyle
seri/paralel hız ve süreç belleği ölçülür:

```powershell
.\.venv\Scripts\python.exe -m shm_repro.speed_probe
.\.venv\Scripts\python.exe -m shm_repro.reduced_experiment
```

İkinci komut yalnız tamamlanmış ve eşitliği doğrulanmış ön ölçümden sonra
çalışır. Seçilen süreç sayısı ve süre tahmini ön ölçüm dosyasındadır.
Her koşu kendi checkpoint'inden devam eder; farklı kod, yapılandırma veya veri
reddedilir. Başarısızlık günlükleri ve checkpoint'ler silinmez.
