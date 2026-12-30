# SHM-GP ve VJM-GP karşılaştırma deneyi

Bu depo, az eğitim örnekli koşullarda sekiz mevcut GP yöntemini, VJM-GP'nin
önbelleksiz ve ağaç önbellekli sürümlerini ve RidgeCV'yi karşılaştırır.
Güncel deney 8 veri kümesi, 5 tohum ve 11 yöntemle 440 koşudan oluşur.
Deney planı `docs\PROTOCOL.md`, uygulama seçimleri `docs\DEVIATIONS.md`
içindedir.

## Önceki deney sonuçları

`results\` ve [REPORT.md](REPORT.md), önceki 8 GP yöntemi ve RidgeCV ile
tamamlanan 360 koşunun tarihsel sonuçlarıdır; yeni deney bunları değiştirmez.

Yeni 440 koşunun çıktıları yalnızca `results_v2\` altına yazılır. Bu sürümün
sonuçları üretilip doğrulandıktan sonra `results_v2\REPORT_V2.md` oluşturulur.

## Kurulum ve test

Python 3.10 ile depo kökünde:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
```

VJM-GP bileşenleri `shm_gp\` içinde uygulanır; çalışma sırasında pilot deposu
çağrılmaz.

## Deneyi çalıştırma

V2 analiz planı commit edildikten ve duman testi onaylandıktan sonra:

```powershell
.\.venv\Scripts\python.exe -m shm_gp.runner --workers 1
.\.venv\Scripts\python.exe -m shm_gp.analysis
```

Koşucu eksik koşuları checkpoint'ten sürdürür; hata günlüklerini korur.
`--workers` süreç sayısı süre ve bellek ön ölçümüne göre seçilmelidir.
Analiz eksik koşularda durur. Ham veriler ve koşu sonuçları Git'e eklenmez.
Analiz çıktıları, `results_v2\raw\runs.csv`, `results_v2\tables\` ve
`results_v2\REPORT_V2.md` altındadır. Eski şekil üretim betiği kullanılmaz;
`results\` bu deney boyunca salt okunur kalır.

## Dizinler

- `shm_gp\`: veri, GP, koşu ve analiz kodu.
- `tests\`: birim ve entegrasyon testleri.
- `configs\`: mevcut yapılandırma.
- `results\`: önceki deneyin salt okunur sonuç arşivi.
- `results_v2\`: yeni 440 koşu, tablolar ve günlükler.
- `docs\`: protokol durumu ve tezden sapmalar. Yerel tez PDF'i Git dışında kalır.
