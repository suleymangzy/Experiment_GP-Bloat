# SHM-GP karşılaştırma protokolü

Bu plan ana deneyden önce kaydedilir. Hipotez, SHM-GP'nin model boyutunu
küçültürken test R² ve eğitim-test farkı bakımından genellemeyi korumasıdır;
sonuç önceden varsayılmaz.

## Tasarım

`configs/experiment.yaml` içindeki sekiz küme, beş tohum ve sekiz GP yöntemi
320 GP koşusu oluşturur. RidgeCV aynı bölmelerde ayrı bir referanstır; bloat
kontrol yöntemi olarak sıralanmaz. Dört kümelik grup etiketleri pilotun
etiketleridir, doğrusallık kanıtı değildir. Veri hazırlama pilot kodunun
`a61f9f6761acc51781b513010abe5a512cd19b76` sürümünü izler. Tezden ve
kaynak uygulamalardan yapılan seçimler `DEVIATIONS.md` içindedir.

Her GP koşusu 200 birey, 100 yavru üretim nesli ve iki elit kullanır;
başlangıç popülasyonu nesil 0'dır ve nesil 100 ayrıca değerlendirilir.
Yöntem, veri kümesi ve tohum sırası önceden belirlenir; önce tüm küme ve
yöntemlerde tohum 0, sonra sırasıyla 1–4 çalıştırılır.

## Ölçümler ve analiz

Koşu başına eğitim ve test R², eğitim eksi test R² farkı, seçilen modeldeki
ortalama ağaç boyutu ve toplam düğüm, süre, süreç tepe belleği ve nesil
eğrileri kaydedilir. RidgeCV için düğüm ölçümleri uygulanmaz. Tahminler
eğitim hedef aralığına kırpılır. Boyut fonksiyonel karmaşıklık değildir.

- Her küme ve yöntem için beş tohumun medyanı, en küçüğü ve en büyüğü
  raporlanır. Tohumlar eşleştirilerek yöntem eksi SHM-GP farkları hesaplanır.
- Sekiz GP yönteminin sekiz kümedeki **test R² ve ortalama ağaç boyutu
  medyanları** için ayrı Friedman testleri ve ortalama sıralamalar hesaplanır;
  büyük R² ve küçük boyut daha iyi sıradır. Etki büyüklüğü Kendall W =
  Friedman istatistiği / (8 × 7)'dir. Her kümede bütün yöntemler bağlanırsa
  Friedman ve W tanımsız olarak raporlanır.
- SHM-GP, her iki ölçütte diğer yedi GP yöntemiyle küme medyanları üzerinden iki yönlü
  Wilcoxon işaretli sıra testiyle karşılaştırılır. SciPy `zero_method=wilcox`,
  `correction=False`, `method=auto` kullanılır; bütün farklar sıfırsa p=1
  ve sıra-çift serisi etkisi 0'dır. Her ölçütün yedi p değerine ayrı Holm
  düzeltmesi uygulanır; ölçütler arası düzeltme yapılmaz. Etkinin yönü yöntem
  eksi SHM-GP farkına göredir.
- İki dört kümelik grup için yalnız betimleyici sonuçlar verilir. RidgeCV ile
  farklar aynı küme ve tohumda eşleştirilerek ayrıca betimlenir.

Sekiz küme ve yedi karşılaştırma ile istatistiksel güç çok düşüktür; sıfır
ve bağ olmayan sekiz eşleşmede en küçük iki yönlü Wilcoxon p değeri 0,0078125,
ilk Holm düzeltmesinden sonra yaklaşık 0,0547'dir. Bulgular **keşifseldir**;
anlamlılık yokluğu eşdeğerlik olarak yorumlanmaz.

Başarısız veya eksik koşular silinmez. Tamamlanmamış tasarım üzerinde
planlanan tam-karşılaştırma testi veya başarı raporu üretilmez. Ara sonuçlara
göre küme, tohum, yöntem veya ayarlar değiştirilmez.
