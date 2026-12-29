# SHM-GP karşılaştırma deneyi

Bu depo, az eğitim örnekli koşullarda SHM-GP ile yedi bloat kontrol yöntemini
karşılaştırır. RidgeCV ayrı bir referanstır. Deney ve keşifsel analiz planı
`docs\PROTOCOL.md`, uygulama seçimleri `docs\DEVIATIONS.md` içindedir.

## Ana deney sonuçları

320 GP ve 40 RidgeCV koşusu tamamlanmıştır. Bulgular, doğrulama ve
sınırlılıklar [REPORT.md](REPORT.md) içindedir. SHM-GP'nin boyutu küçültürken
genellemeyi koruduğu hipotezi bu deneyde desteklenmemiştir.

Yedi özet tablo `results\tables\`, üç şekil `results\figures\` dizinindedir.
Yayımlanan türetilmiş çıktılar Git'te bulunur; ham sonuçlar ve günlükler
Git'e eklenmez.

## Kurulum ve test

Python 3.10 ile depo kökünde:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
```

Pilotla sekiz veri kümesi ve beş tohumun eşitliğini sınamak için pilot deposunu
ayrı bir dizine alıp aşağıdaki sabit commit'e geçin:

```powershell
git clone https://github.com/suleymangzy/vjm-gp-pilot.git "$env:TEMP\vjm-pilot-reference"
git -C "$env:TEMP\vjm-pilot-reference" checkout --detach a61f9f6761acc51781b513010abe5a512cd19b76
$env:VJM_PILOT_REFERENCE = "$env:TEMP\vjm-pilot-reference"
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_data.py"
```

Bu değişken olmadan pilotla karşılaştırma testi atlanır; diğer testler çalışır.
Karşılaştırma testi veri kümelerini ağdan indirir.

## Deneyi çalıştırma

Analiz planı commit edildikten ve süre ölçümü onaylandıktan sonra:

```powershell
.\.venv\Scripts\python.exe -m shm_gp.runner --workers 1
.\.venv\Scripts\python.exe -m shm_gp.analysis
```

Koşucu eksik koşuları checkpoint'ten sürdürür; hata günlüklerini korur.
`--workers` süreç sayısı süre ve bellek ön ölçümüne göre seçilmelidir.
Analiz eksik koşularda durur. Ham veriler ve koşu sonuçları Git'e eklenmez.
Analiz komutu ayrıca `results\raw\runs.csv` dosyasını yeniden yazar.
Tam yerel ham sonuçlar ve bu dosya mevcutken şekilleri yeniden üretmek için:

```powershell
.\.venv\Scripts\python.exe scripts\make_figures.py
```

## Dizinler

- `shm_gp\`: veri, GP, koşu ve analiz kodu.
- `tests\`: birim ve entegrasyon testleri.
- `configs\`: mevcut yapılandırma.
- `results\`: oluşturulacak ham sonuçlar, tablolar, şekiller ve günlükler.
- `docs\`: protokol durumu ve tezden sapmalar. Yerel tez PDF'i Git dışında kalır.
