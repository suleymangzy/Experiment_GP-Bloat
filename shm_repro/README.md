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
