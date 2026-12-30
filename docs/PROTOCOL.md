# Ana deney protokolü (V2)

Bu protokol yeni ana deney için sonuçlar incelenmeden önce sabitlenir. Önceki
8 GP yöntemli deneyin tarihsel çıktıları `results\` ve `REPORT.md` içinde
kalır; V2 koşuları yalnızca `results_v2\` altına yazılır.

## Tasarım ve ortak GP bütçesi

`configs\experiment.yaml` içindeki sekiz PMLB veri kümesi, tohumlar `0–4` ve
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
günlükler ve son rapor `results_v2\` altındadır.
