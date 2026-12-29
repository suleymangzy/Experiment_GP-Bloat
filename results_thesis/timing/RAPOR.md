# Tam bütçeli süre ölçümleri

Her satır tek tohum (0), 1000 birey, 10 elit ve 100 yavru üretim turudur.
Başlangıç dahil 101 popülasyon değerlendirilmiştir. SHM-GP ve DepthLimit
aynı veri kümesinde aynı eğitim/test bölmesini kullanır; GSG ikisinde de
kapalıdır. Bunlar üç kümede yapılan ölçümlerdir, tezin tam tekrarı değildir.

| Veri kümesi | Örnek | Yöntem | Süre (sn) | Süreç tepe belleği (MiB) |
|---|---:|---|---:|---:|
| 1089_USCrime | 47 | SHM-GP | 298,27 | 140,40 |
| 1089_USCrime | 47 | DepthLimit | 193,96 | 145,91 |
| 556_analcatdata_apnea2 | 475 | SHM-GP | 638,95 | 153,11 |
| 556_analcatdata_apnea2 | 475 | DepthLimit | 263,08 | 161,91 |
| 4544_GeographicalOriginalofMusic | 1059 | SHM-GP | 511,71 | 204,89 |
| 4544_GeographicalOriginalofMusic | 1059 | DepthLimit | 283,31 | 377,86 |

Ölçümler Intel Core i5-13420H üzerinde, koşular sırayla ve BLAS tek iş
parçacığıyla yapılmıştır. Süre veri yüklemesinden sonraki evrimi ve checkpoint
yazımını kapsar. Bellek sistem toplamı değil, süreç başına Windows tepe
working-set değeridir. Ham sonuç ve nesil eğrileri ilgili küme/yöntem
dizinlerindedir; profil ve veri özetleri `..\timing_profile` altındadır.

## 98 küme × 30 tohum için yaklaşık maliyet

Her katalog kümesi yalnız **örnek sayısına göre** en yakın ölçülmüş kümeye
atanır: 47, 27 ve 24 küme sırasıyla 47, 475 ve 1059 örnekli ölçümlere.
Her atanan kümenin 30 koşusu aynı süreyi alıyor ve koşular seri yürütülüyor
varsayımıyla:

- SHM-GP + DepthLimit: **554,75 saat ≈ 23,12 gün**.
- Sekiz yöntem: **2219,00 saat ≈ 92,46 gün**. Bu, ölçülmemiş altı yöntemin
  ortalama maliyetinin ölçülmüş iki yöntemin ortalamasına eşit olduğu
  **varsayımına** dayanan dört katı tahmindir.

Bu kaba tahmin üç küme ve tek tohuma dayanır; özellik sayısını, ağaç
karmaşıklığını, tohumlar arası farkları, donanım yükünü veya paralel çalışma
verimini modellemez. Orta kümenin SHM süresinin büyük kümeden uzun olması da
örnek sayısının tek başına yeterli bir maliyet açıklayıcısı olmadığını
gösterir. Tam deney çalıştırılmamıştır.
