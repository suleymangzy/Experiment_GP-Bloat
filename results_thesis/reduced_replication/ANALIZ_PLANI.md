# Küçültülmüş tekrar: önceden belirlenmiş analiz planı

## Veri seçimi

Kök `datasets.csv`, `n_instances` ve ardından `dataset` adına göre sıralanır.
98 satır `numpy.array_split` ile sırayla 25, 25, 24 ve 24 satırlık dört
katmana ayrılır; sınırda eşit örnek sayıları varsa ad sırası belirleyicidir.
Her katmandan NumPy `default_rng(0)` ile geri koymadan beş küme seçilir.
Kod `shm_repro\select_reduced.py`, seçilen liste bu dizindeki `datasets.csv`
dosyasıdır. Seçim ve plan sonuçlara bakılmadan koşulardan önce commit edilir.

## Koşular ve ön ölçüm

20 küme × 10 tohum (`0`–`9`) × iki yöntem = 400 farklı koşu. Her koşu 1000
birey, 100 yavru üretim turu ve 10 elit kullanır; başlangıçla birlikte 101
popülasyon değerlendirilir. Aynı küme ve tohum için iki yöntemin bölmesi
aynıdır. GSG kapalıdır. Her süreçte BLAS iş parçacığı sayısı 1'dir.
Checkpoint'ler korunur; başarısız koşular silinmez ve raporlanır.

İlk ve son katmandaki seçilmiş en küçük örnek sayılı kümenin her birinde,
iki yöntem ve tohum 0 ile dört tam bütçeli koşu önce seri yürütülür. Aynı
dört koşu ayrı dizinlerde paralel tekrarlanır: toplam sekiz yürütme.
Böylece hızlanma, aynı dört iş yükünün seri ve paralel duvar sürelerinin
oranıdır; çıktıların eşitliği de kontrol edilir. Seri koşular 400 koşuya
dahildir; paralel tekrarlar yalnız hız ölçümüdür. Her iki grupta süreç
ağacının eşzamanlı toplam working-set belleği düzenli örneklenir.

Paralel bölüm başlarken kullanılabilir bellek %20'nin altındaysa kullanıcı
talebiyle dört iş iki süreçte, aksi halde dört süreçte yürütülür. Ölçülen
süreç sayısı yalnız ön ölçümde hızlanma en az 1,20 ise, eşzamanlı toplam süreç
belleği fiziksel belleğin %50'sini aşmadıysa, ölçüm sırasında kullanılabilir
sistem belleği %20'nin altına düşmediyse ve dört koşu hatasız/eşitse seçilir;
aksi halde bir süreç kullanılır. Eksik/başarısız ön ölçüm hızlanma olarak
sunulmaz ve ana koşu başlatılmaz. Yaklaşık toplam duvar süresi 400 koşu için
ön ölçümdeki seri iş başına ortalama süre ve seçilen süreç sayısındaki
ölçülmüş hızlanmadan hesaplanır; veri boyutu ve tohum farkları nedeniyle kaba
bir tahmindir. Yeni ön ölçüm önceki başarısız denemeden ayrı bir dizinde
baştan yapılır. Ana deney ancak kullanıcının sonraki onayından sonra başlar.

## İstatistik ve çıktılar

Her kümede 10 tohum eşleştirilir; yalnız her iki yöntemi de tamamlanmış ve
aynı bölme özeti doğrulanmış çiftler kullanılır. Tam 10 çift yoksa o kümenin
anlamlılık sonucu hesaplanmaz ve eksik koşular açıkça raporlanır. Test R²
için fark `SHM - DepthLimit`, ortalama ağaç boyutu için
`DepthLimit - SHM`'dir; her ikisinde pozitif SHM lehinedir.

İki yönlü Wilcoxon işaretli sıra testi `alpha=0,05`, `zero_method=wilcox`,
`method=auto` ile uygulanır. Bütün farklar sıfırsa `p=1`, etki `0` kabul
edilir. `p < 0,05` ve etki pozitifse `+`, negatifse `-`; aksi halde `~`
verilir. Çoklu karşılaştırma düzeltmesi uygulanmaz; 20 kümedeki testler
keşifseldir.

Genel testte her küme ve yöntemin 10 tohumluk medyanı alınır ve bu 20
eşleştirilmiş medyan farkına aynı Wilcoxon testi uygulanır. Etki büyüklüğü
sıra-çift serisi korelasyonudur: sıfır olmayan mutlak farkların ortalama
sıralarıyla `(W+ - W-) / (W+ + W-)`. Pozitif değer SHM lehinedir.
Eksik çiftli kümeler genel testten çıkarılır ve sayı raporlanır.

Her koşunun ham ölçüleri, küme başına `+ / ~ / -` tabloları, genel test ve
etki büyüklüğü, nesil başına boyut eğrileri ve `RAPOR.md` üretilir. Rapor
sonucu **küçültülmüş tekrar** olarak adlandırır; tezdeki sayıları yalnızca
referans verir, eşleşmeye göre ayar yapılmaz.
