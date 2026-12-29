# Tezden sapmalar ve belirsizlikler

## PDF sayfa numaraları

- **Tez:** Kullanılan `thesis_access (1).pdf` dosyasında Bölüm 3, 1'den
  başlayan PDF sayfa sırasıyla 93–128 (basılı 65–100) arasındadır.
  Bölüm 4, PDF sayfa 129'da (basılı 101) başlar; PDF sayfa 130 basılı 102'dir.
- **İstemle fark:** Bölüm 3'ün PDF 93–129 ve Bölüm 4'ün PDF 130'da başladığı
  belirtilmiştir; dosyanın gerçek sayfa sınırı esas alınmıştır.

## Veri kataloğu — Aşama 1

- **Tez:** Bölüm 3.3.1 (PDF sayfa 106), 2000'den az örnekli 98 regresyon
  veri kümesi ve genişletilmiş karşılaştırmada toplam 120 PMLB kümesi bildirir.
  Sürüm ve 98 kümenin listesi bölümde belirtilmez; ayrıntılar ek materyale
  yönlendirilir.
- **Seçim:** Mevcut projenin sabitlediği `pmlb==1.0.1.post3` paketindeki
  `regression_dataset_names` listesi ve aynı paketteki
  `all_summary_stats.tsv` metaverisi kullanılır. Eşik katı biçimde
  `n_instances < 2000` olarak uygulanır. Katalog 122 regresyon kümesi içerir;
  filtre 98 küme verir. Sayıların eşitliği, seçilen küme adlarının tezdeki
  listeyle aynı olduğunu kanıtlamaz.
- **Yapılandırma:** `config.yaml` içindeki `datasets.metadata_path` varsayılan
  olarak `null` olup paket metaverisini seçer. Aynı alan alternatif bir TSV
  yolu gösterebilir; bu durumda seçilen dosya aynı regresyon adları ve sütun
  doğrulamalarına tabi tutulur. PMLB sürümü ve 98 küme denetimi değişmez.
- **Gerekçe:** Paketle birlikte sürümlenen katalog, güncel uzak veri kaynağından
  bağımsız, tekrar edilebilir bir ilk seçim sağlar. Farklı PMLB sürümleri
  denenip sonuç 98'e ayarlanmamıştır.
- **Sınırlama:** Metaverideki örnek sayıları veri dosyaları indirilerek henüz
  doğrulanmadı. PMLB'nin uzak veri dosyaları paket sürümüyle sabitlenmiş
  değildir; deney öncesinde veri kaynağı ve içerik özetleri ayrıca
  sabitlenmeli ve dosya satır sayıları metaveriyle karşılaştırılmalıdır.
