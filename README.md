# Genetik programlama deneyleri: bloat ve VJM-GP

Bu depo, küçük eğitim örnekleriyle kurulan regresyon modellerinde ağaç
büyüklüğünü sınırlama yöntemlerini ve vicinal Jensen modellemesi kullanan
VJM-GP'yi karşılaştırır. Araştırma sorusu, VJM-GP'nin tahmin başarısı,
genelleme farkı, ağaç boyutu ve Jensen açığı bakımından mevcut yöntemlerden
nasıl ayrıştığı ve ağaç önbelleğinin çalışma zamanı/bellek ölçümleriyle nasıl
ilişkili olduğudur. Bulgular keşifseldir; nedensel sonuç olarak yorumlanmaz.
Protokol ve uygulama tercihleri [`docs/PROTOCOL.md`](docs/PROTOCOL.md) ile
[`docs/DEVIATIONS.md`](docs/DEVIATIONS.md) içindedir.

## Deneyler ve güncel sonuçlar

| Deney | Tasarım | Sonuç konumu | Durum |
|---|---|---|---|
| İlk boyut-kontrol deneyi | 8 GP yöntemi ve RidgeCV; 8 küme × 5 tohum = 360 koşu | [`results/size_control/`](results/size_control/) | Tarihsel tablolar, şekiller ve rapor |
| İlk Jensen incelemesi | İlk deneyin 8 GP yöntemi ve 320 model kontrol noktası | [`results/jensen_posthoc/`](results/jensen_posthoc/) | Keşifsel, yerel ham verilere bağlı |
| VJM karşılaştırması | 11 yöntem; 8 küme × 5 tohum = 440 koşu | [`results/vjm_comparison/REPORT.md`](results/vjm_comparison/REPORT.md) | **Güncel analiz ve rapor** |

VJM karşılaştırmasının güncel tabloları `results/vjm_comparison/tables/`,
şekilleri `results/vjm_comparison/figures/` altındadır. V2 düzeltmeleri
öncesindeki tablolar ve rapor `results/vjm_comparison/original_tables/`
altında tarihsel kayıt olarak tutulur; güncel sonuç olarak kullanılmamalıdır.
İlk deneyin raporu [`results/size_control/REPORT.md`](results/size_control/REPORT.md)
altındadır.

## Dizin haritası

- `gpfc/core/`: veri, ağaç, Ridge ve seçim altyapısı.
- `gpfc/methods/`: boyut-kontrol yöntemleri, VJM-GP ve vicinal veri üretimi.
- `gpfc/experiment/`: tek koşu, toplu çalıştırma, zamanlayıcı ve pilot uyumluluk kodu.
- `gpfc/analysis/`: istatistik, ortak/bağımsız Jensen, şekiller ve ilk Jensen incelemesi.
- `configs/main.yaml`: deney yapılandırması.
- `tests/`: kaynak paketlerini yansıtan birim ve entegrasyon testleri.
- `results/size_control/`: ilk deneyin izlenen tabloları, şekilleri ve raporu.
- `results/jensen_posthoc/`: ilk deney için izlenen keşifsel Jensen çıktıları.
- `results/vjm_comparison/`: VJM ham koşu verisi ve güncel analiz çıktıları.
- `docs/`: protokol, sapmalar, yapı haritası ve değişiklik günlüğü.

İlk deneyin `results/raw/` ham verisi ve `results/logs/` günlükleri Git'te
izlenmez; bunlar yalnızca mevcut yerel çalışma kopyasında bulunur.
`results/size_control/raw/` işaretçisi ham veriyi içermez. Temiz bir klonda ilk
deneyin ham koşuları bulunmayacağından `gpfc.analysis.jensen_posthoc` bu yerel
verilere erişmeden yeniden çalıştırılamaz. VJM karşılaştırmasının ham verisi ise
`results/vjm_comparison/raw/` altındadır ve depoda izlenir.

Terminalden deney başlatma ve ilerlemeyi izleme için kullanılan kolaylık
betikleri kaldırıldı. Deney ve analiz işlevleri `gpfc.experiment` ve
`gpfc.analysis` Python modülleri üzerinden README'deki komutlarla çalıştırılır;
bu kaldırma deney davranışını veya kayıtlı sonuçları değiştirmez.

## Kurulum ve testler

Python 3.10 ile depo kökünde PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
git clone https://github.com/suleymangzy/vjm-gp-pilot.git ..\vjm-gp-pilot
git -C ..\vjm-gp-pilot checkout --detach a61f9f6761acc51781b513010abe5a512cd19b76
$env:VJM_PILOT_REFERENCE = (Resolve-Path ..\vjm-gp-pilot).Path
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
```

Pilot referansı yalnız regresyon testlerinde kullanılır; deney çalıştırıcısı
çalışma sırasında pilot deposunu çağırmaz.

Temiz klonda küçük bir duman koşusu için tek veri kümesi, tohum ve yöntem
seçilebilir:

```powershell
$smokeResults = Join-Path $env:TEMP ("gp-bloat-smoke-" + [guid]::NewGuid().ToString("N"))
.\.venv\Scripts\python.exe -m gpfc.experiment.run_all --dataset 547_no2 --seed 0 --method DSA --results $smokeResults
```

## Yeniden üretme

VJM deneyini yeni ve boş bir sonuç klasöründe çalıştırmak için, protokol
değişikliklerinin commit edilmiş olduğundan emin olduktan sonra:

```powershell
$results = Join-Path $env:TEMP "gp-bloat-vjm-reproduction"
.\.venv\Scripts\python.exe -m gpfc.experiment.run_all --workers 1 --results $results
.\.venv\Scripts\python.exe -m gpfc.analysis.statistics --results $results --output $results
.\.venv\Scripts\python.exe -m gpfc.analysis.figures --results $results
```

Klasör mevcut deney ham verisini içermemelidir. Bu komut tüm 440 koşuyu
çalıştırır; bu yeniden düzenleme sırasında deney yeniden koşturulmadı. Kaynak
dosyalarının ve yapılandırma yolunun yeniden adlandırılması koşu parmak izini
değiştirir; eski V2 koşu kontrol noktaları yeni kodla parmak izi
doğrulamasından geçmez; vicinal önbellek dosyalarının parmak izleri de yeni
yol/kod düzeniyle eşleşmez. Doğrulama gevşetilmemiştir. Eski kaynak düzeni ve
sonuçlarla birlikte `v2.1-original-layout` etiketi `b5725dc` commit'ini
işaret eder; bu etiketin uzak depoda bulunması için ayrıca gönderilmesi gerekir.

## Mevcut V2.1 tablolarını yeniden türetme

Yeniden düzenlenmiş kaynak kodunun parmak izleri eski ham koşu kontrol
noktalarıyla eşleşmediğinden, tam ham-koşu analizini yeniden üretmek için
`v2.1-original-layout` etiketindeki kod kullanılmalıdır. Yeniden düzenlenmiş
depodaki `results/vjm_comparison/tables/run_level_metrics.csv` ise kaydedilmiş
40 × 11 koşunun metriklerini içerir ve yedi özet tablosunu yeniden türetmeye
yeterlidir; ham model çıktısını okumaz ve parmak izlerini yeniden doğrulamaz.
Aşağıdaki işlem, bu yedi tabloyu geçici bir klasöre yazar:

```powershell
@'
import tempfile
from pathlib import Path

import pandas as pd
from gpfc.analysis.statistics import (
    DEFAULT_CONFIG, _append_cache_metrics, load_config, save_table, summarize,
)

result_root = Path("results") / "vjm_comparison"
run_level = pd.read_csv(result_root / "tables" / "run_level_metrics.csv")
tables = summarize(_append_cache_metrics(run_level), load_config(DEFAULT_CONFIG))
names = (
    "dataset_summary", "paired_differences", "group_descriptive",
    "friedman", "ranks", "wilcoxon_holm", "ridge_comparison",
)
output = Path(tempfile.mkdtemp(prefix="gp-bloat-v21-derived-")) / "tables"
output.mkdir()
for name, table in zip(names, tables):
    save_table(output / f"{name}.csv", table)
print(output)
'@ | .\.venv\Scripts\python.exe -
```

Bu yedi tablo, mevcut V2.1 tablolarıyla `atol=1e-12, rtol=0` toleransında
karşılaştırılarak doğrulanmıştır. Bu işlem yeni bir deney veya bağımsız
ham-koşu yeniden analizi değildir.

## Sınırlılıklar

Hipotez, aynı kümelerdeki önceki sonuçlar görüldükten sonra kuruldu; doğrusal
olmayan kümeler pilotta taramayla seçildi. Ablasyon olmadığı için gözlenen
farklar Jensen terimine bağlanamaz. SHM+VJM hibrit yöntemi sınanmadı. Sekiz
veri kümesi istatistiksel güç açısından sınırlıdır; sonuçlar keşifseldir ve
“kanıtlandı” ya da “açığı kapattı” gibi nedensel ifadeleri desteklemez.

## Eski düzen ve parmak izleri

`v2.1-original-layout` etiketi, dosya düzenlemesi öncesindeki duruma erişim
sağlar. Yeniden adlandırma eski koşu parmak izlerini yeni kodla geçerli
kılmaz; tarihsel koşuları doğrulamak veya sürdürmek için etiketteki kod
kullanılmalıdır. PDF tez dosyaları depoya eklenmez.
