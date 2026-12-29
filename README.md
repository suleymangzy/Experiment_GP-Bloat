# SHM-GP karşılaştırma deneyi

Bu depo, az eğitim örnekli koşullarda SHM-GP ile bloat kontrol yöntemlerini
karşılaştırmak için hazırlanıyor. Yeni deney protokolü ve yöntemlerin tamamı
henüz uygulanmadı; mevcut kod önceki çoğaltma çalışmasından taşınmıştır.
Mevcut koşu araçları yeni deneyin sonuçlarını üretmek için kullanılmamalıdır.

## Kurulum ve test

Python 3.10 ile depo kökünde:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
```

`configs\experiment.yaml` planlanan sekiz kümeli karşılaştırmayı tanımlar.
Veri hazırlama, yöntemler ve koşu aracı henüz yeni protokole uyarlanmamıştır;
deney komutları uygulama tamamlandığında belgelenecektir.

## Dizinler

- `shm_gp\`: taşınan GP ve koşu altyapısı.
- `tests\`: birim ve entegrasyon testleri.
- `configs\`: mevcut yapılandırma.
- `results\`: oluşturulacak ham sonuçlar, tablolar, şekiller ve günlükler.
- `docs\`: protokol durumu ve tezden sapmalar. Yerel tez PDF'i Git dışında kalır.
