# Değişiklik günlüğü

## V1 — İlk boyut-kontrol deneyi

- Sekiz GP yöntemi ve RidgeCV, sekiz veri kümesi ve beş tohumla karşılaştırıldı.
- Tablolar, şekiller ve rapor `results/size_control/` altında korunur.
- İlk deneyin ham koşuları ve günlükleri Git'te izlenmez; yerel çalışma
  kopyalarında bulunabilir.

## V2 — VJM karşılaştırması

- VJM-GP ve ağaç önbellekli VJM-GP+Cache, önceki sekiz GP yöntemi ve RidgeCV'ye
  eklendi; tasarım 440 koşu içerir.
- Ham koşu verisi `results/vjm_comparison/raw/` altında tutulur.
- Sonuçlar görüldükten sonra eklenen analiz düzeltmelerinden önceki rapor ve
  tablolar `results/vjm_comparison/original_tables/` altında arşivlenir.

## V2.1 — Düzeltilmiş analiz

- Kopya yöntemin performans istatistiklerinden çıkarılması, bellek ve
  hızlanma tanımları ile bağımsız Jensen analizi eklendi.
- Güncel analiz tabloları, şekilleri ve raporu
  `results/vjm_comparison/` altında korunur.

## Dosya düzeninin yeniden yapılandırılması

- Kod `gpfc/` paketine, yapılandırma `configs/main.yaml` dosyasına, testler
  kaynak paketlerini yansıtan alt dizinlere taşındı.
- Sonuç klasörleri deney adına göre düzenlendi; içerik ve raporlanan sayılar
  değiştirilmedi, deney yeniden koşturulmadı.
- Kaynak yolları değiştiği için eski koşu parmak izleri yeni kodla
  doğrulanmaz. Eski düzen `v2.1-original-layout` etiketiyle saklanır.

## Terminal yardımcılarının kaldırılması

- İlk deney ve VJM karşılaştırması için terminal ilerleme monitörleri ile
  `run.sh` kolaylık başlatıcısı kaldırıldı. Bunlar boş dosyalar değildi;
  yalnızca koşu başlatma ve gözlemleme kolaylığı sağlıyordu.
- Deney ve analiz Python modülleri, ayarlar, ham veriler ve raporlanan
  sonuçlar değiştirilmedi.
