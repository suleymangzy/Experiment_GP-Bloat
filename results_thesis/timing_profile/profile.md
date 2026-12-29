# Profil: küçük entegrasyon pilotu

`192_vineyard`, tohum 0, 24 birey, 3 yavru üretim turu ve 2 elit;
bu **pilot**, tez deneyi değildir. Python `cProfile` kullanıldı.
İlk ölçüm Aşama 4 commit'indeki pilotu, ikinci ölçüm önbellekli ortak
motoru ve checkpoint yazımını içerir. Bunlar kontrollü toplam süre ölçümü
değildir; başlangıç maliyetleri ve checkpoint yükü farklıdır.

| İşlev | Önce | Sonra |
|---|---:|---:|
| Hoist kümülatif süre | 0,270 s / 96 çağrı | 0,213 s / 95 çağrı |
| Alt ağaç yönü hesabı | 5.823 çağrı | 2.846 çağrı |
| Budama kümülatif süre | 0,251 s / 958 ağaç | 0,241 s / 948 ağaç |

Pilotun tüm nesil eğrileri ve sayaçları birebir eşleşti. Ayrıca testlerde
önbelleksiz hoist/budama ve eski pilot akışı; önbellekli ortak motorun
seçimleri, hata vektörleri, tahminleri, eğrileri ve sayaçlarıyla karşılaştırıldı.
Önbellekli seçim ve devam etme testleri de her iki yöntem için geçmiştir.
