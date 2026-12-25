# GP-EFC bloat kıyaslama deneyi

Bu proje, aynı veri bölmeleri ve aşağı akıştaki Ridge öğrenicisi üzerinde altı yöntemi karşılaştırır. Bu bir deneydir; herhangi bir yöntemin üstün olduğunu kanıtlamaz.

## Kurulum ve çalıştırma

Windows PowerShell ve Python 3.10 kullanın:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\run_experiment.py --smoke --n-jobs 4
.\.venv\Scripts\python.exe src\run_experiment.py --n-jobs 4
.\.venv\Scripts\python.exe src\verify_results.py
.\.venv\Scripts\python.exe src\plot_results.py
```

`--seeds`, sıfırdan başlayan ardışık tohumların sayısını belirtir; `--pop-size` ve `--generations`, tam deneyin varsayılan değerleri olan 200 ve 100'ü değiştirir. `--smoke`, ilk iki veri kümesini, 0 ve 1 tohumlarını, 20 bireylik popülasyonu ve 10 nesli kullanır; çıktıları yalnızca `results\smoke` dizinine yazar. Tam kıyaslama 15 tohum, 600 GP koşusu ve 120 ham özellik koşusu içerir; tamamlanması saatler, hatta daha uzun sürebilir. İşçi sayısını kullanılabilir bellek ve işlemci kaynaklarına göre belirleyin.

Her koşu `results\checkpoints` dizinine atomik olarak kaydedilir ve yeniden çalıştırmada kaldığı yerden sürdürülür. Checkpoint'ler veri, kod ve bütçe özetlerini (hash) içerir; uyumsuz checkpoint sessizce yeniden kullanılmak yerine hata oluşturur. Uygulamayı veya bütçeyi bilerek değiştirdiğinizde yeni bir sonuç dizini kullanın. Tüm koşular tamamlanmadan tam deneyin CSV dosyaları ve özetleri üretilmez. PMLB indirmeleri `data_cache` dizininde önbelleğe alınır; tekrarlanabilirlik için bu önbelleği ve sabitlenmiş ortamı koruyun.

## Veri kümeleri

Tüm veri kümeleri PMLB regresyon veri kümeleridir; özellik sayısına hedef değişken dahil değildir. Boyutlar `pmlb==1.0.1.post3` ile gözlemlenmiştir:

| Veri kümesi | Örnek sayısı | Özellik sayısı |
|---|---:|---:|
| 192_vineyard | 52 | 2 |
| 210_cloud | 108 | 5 |
| 228_elusage | 55 | 2 |
| 505_tecator | 240 | 124 |
| 547_no2 | 500 | 7 |
| 666_rmftsa_ladata | 508 | 10 |
| 1027_ESL | 488 | 4 |
| 1028_SWD | 1000 | 10 |

Veri kümesi değiştirme gerekmedi. 2000'den fazla örnek, eksik hedef veya sonlu olmayan veri bulunursa yükleme hata verir. Her tohum, scikit-learn üzerinden karıştırılmış 80:20 bölme üretir. Bölme özeti (hash), önce eğitim ve test indekslerinin sayıları, ardından sıralı indeksleri little-endian işaretli 64 bit tamsayılar olarak SHA-256 ile özetlenerek hesaplanır. Ham girdiler yalnızca eğitim verisinin istatistikleri kullanılarak standartlaştırılır. Her işçi kendi rastgele sayı üretecini kullanır ve BLAS iş parçacığı sayısı bir ile sınırlandırılır.

## Ortak tasarım

Her birey, 1–10 özellik ağacından oluşan sıralı bir demettir. Başlatma, 2–6 derinliklerinde rampalı yarı-yarıya (ramped half-and-half) yöntemi kullanır; ağaç sayısı 1–10 arasında eşit olasılıkla seçilir. Yaprakların derinliği 1'dir. Terminaller, standartlaştırılmış ham girdi sütunlarıdır. Fonksiyon kümesi `+`, `-`, `*`, `AQ`, `sin`, `cos`, `sqrt_p` ve `neg` işlemlerinden oluşur; burada `AQ(a,b)=a/sqrt(1+b^2)` ve `sqrt_p(a)=sqrt(abs(a))` şeklindedir. Her ağaç düğümünde sonlu olmayan değerler sonlu değerlere dönüştürülür ve çıktı [-1e6, 1e6] aralığına kırpılır. `clip_rate`, evrim sonrası elde tutulan veri kayıtları dahil, kırpılan tüm düğüm çıktılarının oranıdır.

Oluşturulan sütunlar eğitim verisi istatistikleriyle standartlaştırılır; `RidgeCV`, varsayılan leave-one-out seçimiyle `alphas=np.logspace(-3,2,6)` değerlerini kullanır. Eğitim RMSE'si, RidgeCV eğitildikten sonra eğitim verisi üzerinde hesaplanır.

Her nesilde, 0,8 olasılıkla (%80) alt ağaç çaprazlaması; aksi durumda mutasyon uygulanır. İlgili derinlik sınırını aşan yavrular reddedilir ve seçilen ebeveyn kullanılır. Tek amaçlı yöntemlerde turnuva boyutu 7'dir ve iki elit korunur. Standard-GP, CPP-GP, NSGA2-GP ve SHM-GP için tek derinlik sınırı, gevşek güvenlik sınırı olan 17'dir. Evrim fonksiyonu test verisine erişmez. Nesil kazananları tutulur; test kümesinde yalnızca tüm evrim koşusu bittikten sonra değerlendirilir. Bu test değerleri betimleyici niteliktedir ve yöntem seçmek veya ayar yapmak için kullanılmamalıdır.

* **Raw-Ridge:** GP kullanmadan, standartlaştırılmış özgün özelliklerle RidgeCV.
* **Standard-GP:** etkin bloat kontrolü olmadan eğitim RMSE'sine göre seçim.
* **DepthLimit-GP:** sabit maksimum ağaç derinliği 6 olan ortak temel yaklaşım.
* **CPP-GP:** `RMSE + c * nodes` değerini en aza indirerek seçim yapar. `c=max(0,cov(nodes,RMSE)/(var(nodes)+1e-12))` olarak hesaplanır; kovaryans ve varyans popülasyon ortalamalarını kullanır. Katsayı her nesilde yeniden hesaplanır.
* **NSGA2-GP:** eğitim RMSE'si ve toplam düğüm sayısını en aza indirmek için baskın olmayan sıralama ve kalabalık mesafesi kullanır; ardından ebeveyn ve yavrulardan çevresel seçim yapar. Son ilk cephe (first front) seçimi eğitim RMSE'sini en aza indirir; eşitliklerde birey boyutu ve indeks kullanılır.
* **SHM-GP:** mutasyon sırasında rastgele bir alt ağaç, ortalaması çıkarılmış çıktısının ortalaması çıkarılmış eğitim hedefiyle mutlak kosinüs benzerliğini en üst düzeye çıkaran, kendisinden daha aşağıdaki hizalı alt ağaca (proper descendant) taşınır. Puan eşitliğinde daha küçük alt ağaç seçilir. Uygun alt ağaç yoksa standart alt ağaç mutasyonu uygulanır. Bireysel özelliklerin kırpılmış `float64` eğitim çıktılarının tam değerleri SHA-256 ile özetlenir; yinelenen özellikleri beklenen O(1) üyelik denetimiyle bulmak için hash kümesi kullanılır. Bu hash'ler özellikleri değerlendirmeyi gerektirir. Yinelenenler başlatmada ve varyasyon sonrasında kaldırılır; yinelenen bir taşıma (hoist) reddedilir.

Tüm GP yöntemleri aynı fonksiyon kümesini, popülasyon bütçesini, ham veri bölmesini, aşağı akış öğrenicisini ve azami ağaç sayısını kullanır. Etkin kontrol operatörleri ve bunların hesaplama maliyetleri yöntemlerin parçasıdır.

## Ölçütler ve istatistiksel çıkarım

`overfit_gap = train_R2 - test_R2` olarak hesaplanır. Yapısal sayımlar, seçilen son GP bireyine aittir. Ortalama popülasyon boyutu `s_g` ve eğitim RMSE'si `f_g` için kaydedilen bloat indeksi şöyledir:

`((s_g-s_0)/max(s_0,1e-12)) / max((f_0-f_g)/max(abs(f_0),1e-12),1e-6)`.

Popülasyon uygunluğu iyileşmediğinde payda için `1e-6` taban değeri kullanılır. Raw-Ridge'in popülasyonu olmadığından bloat indeksi sıfır değil, **tanımsızdır**: CSV'de değerleri eksiktir ve yalnızca bu ölçütün istatistiksel karşılaştırmasından çıkarılır. Bütünlük denetimi yalnızca bu eksik sayısal değerlere izin verir. Raw-Ridge yapısal sayımları uzlaşım gereği sıfırdır.

Tablolarda tohumlar üzerinden ortalama ve örnek standart sapma, ardından medyan ve birinci/üçüncü çeyrekler raporlanır. Friedman ve iki taraflı eşleştirilmiş Wilcoxon testlerinde bağımsız bloklar veri kümeleridir; tohum medyanları kullanılır. Holm düzeltmesi her ölçütteki tüm çiftlere ayrı ayrı uygulanır. Ortalama sıralar, test R2 dışındaki tüm ölçütlerde küçükten büyüğe; test R2 için büyükten küçüğe hesaplanır. Vargha–Delaney A12, tüm 8x8 veri kümesi-medyanı karşılaştırmalarında `P(A>B) + 0.5*P(A=B)` olarak hesaplanır. Yönü açıkça belirtilir ve doğrudan "daha iyi" anlamına gelmez. Yalnızca sekiz blok içeren testlerin gücü sınırlıdır; hiçbir sonuç üstünlüğü kanıtlamaz. Smoke istatistikleri yalnızca iki blok kullanır; çıkarımsal analiz için değil, işlem hattını denetlemek içindir.

`src\verify_results.py`, bağımsız sıralama ve düzeltilmiş p-değerlerinin yeniden oluşturulması dahil sekiz denetimin tamamını raporlar. Herhangi bir denetim başarısız olursa sıfırdan farklı çıkış kodu döndürür. Permütasyon ve sentetik denetimler sabit tohumlu ampirik kontrollerdir; matematiksel garanti değildir. Determinizm denetimi iki tam GP koşusunu yeniden çalıştırdığı için kayda değer ek hesaplama gerektirir. Süre ölçümü, test verisindeki nesil kaydı hariç, model uydurma ve evrim için geçen süredir; donanıma ve sistem yüküne bağlıdır.
