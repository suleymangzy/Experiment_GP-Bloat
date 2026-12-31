# Ana deney protokolü (V2)

Bu protokol yeni ana deney için sonuçlar incelenmeden önce sabitlenir. Önceki
8 GP yöntemli deneyin tarihsel çıktıları `results\size_control\` ve
`results\size_control\REPORT.md` içinde kalır; V2 koşuları
`results\vjm_comparison\` altına yazılır.

## Tasarım ve ortak GP bütçesi

`configs\main.yaml` içindeki sekiz PMLB veri kümesi, tohumlar `0–4` ve
11 yöntem 440 koşu oluşturur: `SHM-GP`, `DepthLimit`, `DTS`, `Tarpeian`, `PAP`,
`alpha-MOGP`, `TS-S`, `DSA`, `VJM-GP`, `VJM-GP+Cache` ve doğrusal referans
`RidgeCV`. Hibrit SHM+VJM yöntemi yoktur.

Her veri kümesi/tohum için aynı dış bölme kullanılır: en az 200 örnek varsa
100 eğitim örneği, değilse örneklerin yarısı eğitim içindir; bölme
`train_test_split` ve `random_state=seed` ile yapılır. Girdi ve hedef
ölçekleyicileri yalnız dış eğitim örneklerinde fit edilir. Test R² için
tahminler hedefin eğitim min–maks aralığına kırpılır. Test satırları eğitim,
özellik seçimi, VJM üretimi veya model seçimine girmez.

10 GP yönteminin tamamında aynı fonksiyon kümesi, mutasyon/çaprazlama,
olasılıklar, `initial_min_depth=0`, `initial_max_depth=6`,
`trees_per_individual=10`, `max_depth=10`, `population_size=200`,
`generations=100`, `automatic_epsilon_lexicase`, Ridge alpha kümesi
`[0.1, 1.0, 10.0]` ve LOOCV kullanılır. Mevcut sekiz yöntem kendi kayıtlı
çevresel seçim/elitleme davranışlarını korur. VJM yöntemlerinde popülasyon
seçimi aşağıdaki NSGA-II kuralıdır; iki elit ayarı bu yöntemlere uygulanmaz.
Mevcut 2048 kapasiteli birey-evaluation LRU bütün GP yöntemlerinde korunur.

## VJM verisi, amaçları ve seçim

Her (veri kümesi, tohum) için dış eğitim kümesinden tek bir vicinal veri kümesi
üretilir ve iki VJM yöntemiyle ortak Jensen analizi bunu paylaşır. Üretim
`K=10`, `Beta(10,10)` ve etiket uzaklığı çekirdeği `gamma=0.5` kullanır.
Üretim RNG'si tohuma bağlı ve evrim RNG'sinden bağımsızdır. Extra Trees 5-katlı
CV'de ölçekleyici her katın eğitim bölümünde fit edilir. Pilotun etiket-tabanlı
manifold kabul kuralı ve `tau`/`mu` eşiği olduğu gibi uygulanır.

Her bireyin `O1` değeri LOOCV karesel hatalarının ortalamasıdır; `O2`, her
eğitim örneği için K ara noktadaki en büyük karesel sapmanın ortalamasıdır.
`O2` için dış eğitimde fit edilen özellik ölçekleyicisi ve Ridge katsayıları
sabit tutulur; tahminler standartlaştırılmış hedef ölçeğinde ve kırpmasızdır.
Her nesilde 200 ebeveyn ve 200 yavru birlikte `(O1, O2)` üzerinden NSGA-II ile
seçilir. Nesiller boyunca harici Pareto arşivi tutulur; nihai model arşivden
en küçük `O1 + tau * O2` ile seçilir.

`VJM-GP` ağaç değerlendirme önbelleği kullanmaz. `VJM-GP+Cache` yalnızca
eğitim ve vicinal semantik dizilerini içeren ağaç LRU'sunu açar; kapasitesi
32768 ağaçtır ve koşu bitince temizlenir. Bu önbellek ortak 2048 birey LRU'suna
eklenir. İki yöntem aynı evrim RNG'sini, vicinal veriyi ve birey LRU'sunu
kullanır; cache erişimleri RNG akışını değiştirmez. Karşılaştırılabilir
`time_s` için bir defa üretilen vicinal hazırlama süresi her iki VJM koşusunun
süresine eklenir.

## Ölçümler ve analiz

Her koşuda `test_r2`, `train_r2`, `train_test_gap`, `time_s`, `avg_tree_size`
ve `total_nodes` kaydedilir; ağaç ölçümleri RidgeCV için uygulanmaz.
`VJM-GP+Cache` için ağaç cache isabet oranı ve VJM-GP'ye göre hızlanma yüzdesi
de kaydedilir. Her veri kümesi/tohum için aynı vicinal noktalar üzerinde 11
yöntemin nihai modellerinden `common_jensen_gap` hesaplanır; ölçekleyici ve
Ridge fitleri sabittir, Jensen tahminleri standartlaştırılmış hedef ölçeğinde
ve kırpmasızdır.

`dataset_summary.csv` veri kümesi/yöntem başına tohumların medyan, minimum ve
maksimum değerlerini; `group_descriptive.csv` grup/yöntem betimlemelerini
verir. 10 GP yöntemi test R², ortalama ağaç boyutu, ortak Jensen farkı ve
süre için veri kümesi medyanları üzerinden sıralanır; Friedman testi ve
ortalama sıralar raporlanır.

İki yönlü Wilcoxon işaretli sıra testleri ve Holm düzeltmesi her karşılaştırma
ailesi/ölçüt için ayrı uygulanır. Aileler: VJM-GP'nin diğer 9 GP yöntemi ve
RidgeCV ile karşılaştırması (boyut yalnız GP'lerde); SHM-GP'nin diğer dokuz GP
yöntemiyle referans karşılaştırması; VJM-GP ile VJM-GP+Cache'in süre ve test
R² karşılaştırması. Son çift için 40 eşleşmenin test R² değerlerinin bit
eşitliği ayrıca doğrulanır. Sıfır farklar ve tümü bağlı testler açıkça
tanımlanır; eşdeğerlik sonucu çıkarılmaz. İstatistiksel sonuçlar keşifseldir.

Eksik veya başarısız koşular tam analiz üretmez. Veri kümesi, tohum, yöntem,
ayar ve ölçütler sonuçlara bakılarak değiştirilmez. Ham veriler, tablolar,
günlükler ve son rapor `results\vjm_comparison\` altındadır.

## Sonradan eklenen değişiklikler

Bu bölüm, V2 sonuçları görüldükten sonra analiz ve raporlama eksiklerini
gidermek için eklenmiştir. Aşağıdaki değişiklikler deney koşularını, ham
sonuçları veya model seçimini değiştirmez; doğrulayıcı analiz ve raporlama
kurallarını önceden kaydedilmiş deneyden ayrı, keşifsel düzeltmeler olarak
tanımlar.

- `VJM-GP+Cache` ve `VJM-GP` aynı modeli ve test R² değerlerini ürettiğinden,
  model performansı, eğitim-test farkı, ağaç boyutu ve Jensen sırası ile
  Friedman ve Wilcoxon-Holm hesaplarında yalnızca `VJM-GP` sayılır. 40
  eşleşmedeki test R² eşitliği ayrıca doğrulanır. Süre ve bellek analizlerinde
  iki yöntem de tutulur; böylece önbellek maliyetinin karşılaştırması korunur.
  VJM-GP karşılaştırma ailesi diğer sekiz GP yöntemi ve `RidgeCV`'yi kapsar;
  ağaç boyutu için `RidgeCV` kapsam dışıdır. `SHM-GP` ailesi önbellekli kopyayı
  içermez. Bu düzeltme, aynı modeli iki bağımsız yöntemmiş gibi saymanın
  istatistiksel sıralamaları ve testleri etkilemesini önlemek için yapılır.
- `peak_mb` için betimsel özetler, sıralamalar ve eşleşmiş
  `VJM-GP`–`VJM-GP+Cache` karşılaştırması raporlanır. Süre azalması yüzdesi
  `100 * (1 - t_cache / t_vjm)`, hız oranı ise `t_vjm / t_cache` olarak ayrı
  gösterilir; bu farklı nicelikler aynı “hızlanma” etiketiyle sunulmaz.
  Pilot süreleri ana deney süreleriyle birleştirilmez.
- Bağımsız Jensen analizi her küme/tohumda dış eğitim girdilerinden,
  `default_rng(12345 + seed)` ile üretilen ortak, etiket ve test verisinden
  bağımsız mixup noktalarını kullanır. Her örneğin 10 karesel farkının
  maksimumu alınır ve bu değer örnekler üzerinden ortalanır. Tahminler
  kırpılmaz ve eğitim hedefinin `ddof=0` standart sapmasıyla ölçeklenir.
  Yeniden kurulan her modelin train ve test R² değerleri kayıtlı değerlerle
  `1e-10` mutlak tolerans içinde uyuşmalıdır. Bu ölçüm, VJM-GP'nin kendi
  optimizasyon noktalarıyla ortak Jensen ölçümüne olan bağımlılığı incelemek
  için eklenir; önceden belirlenmiş ortak Jensen sonucunun yerine geçmez.
- Mevcut yöntemlerin RNG ve sonuç gerileme testinde kayan nokta değerleri
  `atol=1e-12, rtol=0` ile karşılaştırılır; seçilmiş ağaçlar ve sayaçlar
  birebir aynı kalır. Ayrıca kopya yöntemin performans istatistiklerinden
  çıkarılması, Holm düzeltmesi için elle hesaplanmış örnek ve bağımsız
  Jensen'in determinizmi/test verisinden etkilenmemesi sınanır.
- Düzeltilmiş analiz, tablo, şekil ve rapor çıktıları
  `results\vjm_comparison\` altına yazılır; V2 ham koşuları korunur, önceki
  tablolar ve rapor `results\vjm_comparison\original_tables\` altındadır. Yeni rapor tek
  tabloda 11 yöntemi, küme bazında SHM-GP/VJM-GP karşılaştırmasını ve istenen
  şekilleri sunar. Hipotezlerin sonuçlar görüldükten sonra kurulduğu,
  doğrusal olmayan kümelerin pilot taramasıyla seçildiği, ablasyon ve hibrit
  yöntem olmadığı ve sekiz kümeyle istatistiksel gücün düşük olduğu açıkça
  belirtilir. Rapor nedensel kanıt veya Jensen açığının kapandığı iddiasında
  bulunmaz.
- Sonraki rapor düzeltmesinde `VJM-GP`–`VJM-GP+Cache` süre ve tepe bellek
  Wilcoxon testleri, tohumların veri kümesi içi medyanları üzerinden sekiz
  eşleşmeyle yapılır. 40 koşuluk eşleşmeler yalnızca betimsel süre/bellek
  karşılaştırmalarında kullanılır; test R² bit-eşitliği 40 koşunun tamamında
  ayrıca doğrulanır.
- `SHM-GP`–`VJM-GP` için test R², eğitim-test farkı, ağaç boyutu, ortak Jensen
  ve bağımsız Jensen Wilcoxon sonuçları ham p ve Holm p değerleriyle raporlanır.
  Her ölçütte Holm ailesi, `SHM-GP`'nin diğer sekiz farklı GP yöntemiyle
  karşılaştırmalarından oluşur; `VJM-GP+Cache` bu aileye alınmaz.
