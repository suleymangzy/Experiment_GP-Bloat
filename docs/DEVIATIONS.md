# Tezden sapmalar ve belirsizlikler

> Aşağıdaki tarihsel kayıtlar önceki çoğaltma çalışmasına aittir; 98 kümelik
> katalog ve bu kayıtların eski yapılandırma yolu artık kullanılmamaktadır.
> Yeni sekiz kümeli karşılaştırmanın uygulaması ve sapma incelemesi tamamlandı;
> ana deney ve sonuçların değerlendirilmesi henüz tamamlanmadı.

## Sekiz kümeli karşılaştırma: uygulama notları

- **Veri:** Pilotun
  [`a61f9f6:vjm_pilot/data.py`](https://github.com/suleymangzy/vjm-gp-pilot/blob/a61f9f6761acc51781b513010abe5a512cd19b76/vjm_pilot/data.py)
  bölmesi, ölçeklemesi ve kırpması izlenir. Genişletilmiş kümeler için
  PMLB `7c1f4bdc00136dc2e55c87fa6b8ba6e8af6d1a68` kullanılır;
  diğer kümeler pilot gibi `pmlb.fetch_data` ile alınır ve içerikleri bu
  işlem tarafından ayrıca sabitlenmez. İndirilen dizi çiftinin yerel önbelleği
  ve SHA-256 özeti koşular boyunca korunur; analiz veri uyuşmazlığında durur.
  Pilot kodu tezin veri protokolü değildir;
  bu veri seçimi kullanıcının karşılaştırılabilirlik talebidir.
- **DTS:** İki adet yedi bireylik uygunluk turnuvasının kazananları arasında
  küçük olan 0,7 olasılıkla seçilir. Eşit boyutta adaylar eşit olasılıklıdır.
  Kaynak: EvolutionaryForest
  [`forest.py:3036-3044`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/evolutionary_forest/forest.py#L3036-L3044).
- **Tarpeian:** Tezin PDF 107–108'deki kötü uygunluk ataması yerine kaynak
  uygulamadaki gibi ortalama boyuttan büyük yavruların %30'u elenir.
  Elenenlerin yerine, nüfus ve iki elit korunacak şekilde yeni yavru üretilir;
  bu tekrar üretimi çok ağaçlı uygulama için bir uyarlamadır. Kaynak:
  [`tarpeian.py:19-29`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/evolutionary_forest/component/bloat_control/tarpeian.py#L19-L29).
- **PAP:** Ebeveyn çifti başına 0,5 olasılıkla kök dışı işlev düğümlerinden biri
  her ağaçta seçilir; alt ağaç yeni bireye taşınır ve eski yerine rastgele
  özellik terminali konur. Kaynağın terminal kümesi uygulamaya bağlı olduğundan
  burada mevcut temsilin özellik terminalleri kullanılır. İki elit ve sabit
  nüfus korunur; tek sayıda yere taşan son yavru alınmaz. Kaynak:
  [`prune_and_plant.py:22-56`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/evolutionary_forest/component/bloat_control/prune_and_plant.py#L22-L56),
  [`forest.py:5304-5312`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/evolutionary_forest/forest.py#L5304-L5312).
- **alpha-MOGP:** Başlangıç alpha 0, uyarlama adımı 90 ve DEAP NSGA-II
  kullanılır. Kaynağın çevresel seçimine ek olarak istenen iki uygunluk eliti
  zorunlu korunur; NSGA-II kalan yerleri doldurur. Tarihsel minimum ve maksimum
  boyut eşitse kaynak formülünün paydası sıfır olur; bu durumda alpha değişmez.
  Kaynak: [`alpha_dominance.py:14-67`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/evolutionary_forest/component/bloat_control/alpha_dominance.py#L14-L67).
- **TS-S:** Her seçimde başlangıç adayından sonra yedi adayla Wilcoxon
  karşılaştırması yapılır. `p < 0,05` ise uygunluk, değilse boyut tercih edilir;
  özdeş hata vektörleri kaynak uygulama gibi değiştirilmez. Durum başına Ridge
  LOOCV karesel hataları kullanılır. Kaynak:
  [`selection.py:1090-1110`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/evolutionary_forest/component/selection.py#L1090-L1110).
- **DSA:** Tezin PDF 108'deki ortalama ağaç boyutunu temel alır; referans
  kodda eşik gen sayılarının ortalaması olarak hesaplanmaktadır. Rastgele
  alt ağacın eğitimdeki semantiği, küçük bir rastgele ağaç ve çarpanla
  yaklaştırılır. Referansın son denemeyi boyut koşulu sağlanmasa da
  kullanabilmesinden farklı olarak 1000 denemede küçük ağaç bulunamazsa veya
  semantik normu sıfırsa ağaç korunur ve uyarı kaydedilir. Derinlik sınırını
  aşan değişiklik de reddedilir. Kaynak:
  [`direct_semantic_approximation.py:20-53`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/evolutionary_forest/component/bloat_control/direct_semantic_approximation.py#L20-L53).
- **Ortak bütçe ve ölçüm:** 200 birey için iki elit, tezdeki %1 elit oranının
  bu bütçeye uygulanmasıdır; sekiz küme, beş tohum, 100 nesil, GSG'nin kapalı
  olması ve Ridge alpha kümesi kullanıcı protokolüdür. Ebeveyn çiftinde on
  çaprazlama denemesi ve her yavruda on mutasyon denemesi bağımsız olasılıklarla
  yapılır. Giriş ve hedef ölçekleyicileri dış eğitim kümesinde, oluşturulmuş
  özelliklerin ölçekleyicisi de aynı eğitim kümesinde fit edilir; Ridge LOOCV
  hesaplanırken bu ölçekleyiciler yeniden fit edilmez. Model süresi veri
  indirme ve yüklemeyi dışlar; tepe bellek koşu başına sürecin tepe değeridir.
- **İşletim ve analiz:** Aynı eğitim bölmesindeki deterministik GP
  değerlendirmeleri için 2048 girdilik LRU önbelleği kullanılır. Dört kümelik
  iki grup pilot etiketleridir ve yalnız betimlenir. Test R² ve ortalama ağaç
  boyutu ayrı keşifsel test aileleridir; her ailede SHM-GP'ye karşı yedi
  Wilcoxon p değerine Holm düzeltmesi uygulanır, aileler arası düzeltme
  yapılmaz. Sıfır farklar ve tümü bağlı Friedman durumu `PROTOCOL.md` içinde
  önceden belirtilmiştir. Bunlar tezin doğruladığı seçimler değil, bu deneyin
  önceden kaydedilmiş analiz tercihleridir.

## PDF sayfa numaraları

- **Tez:** Kullanılan `docs/thesis.pdf` dosyasında Bölüm 3, 1'den
  başlayan PDF sayfa sırasıyla 93–128 (basılı 65–100) arasındadır.
  Bölüm 4, PDF sayfa 129'da (basılı 101) başlar; PDF sayfa 130 basılı 102'dir.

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
- **Eski yapılandırma:** Önceki `config.yaml` içindeki `datasets.metadata_path` varsayılan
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

## Kaynak kodu incelemesi

İncelenen EvolutionaryForest sürümü:
[`d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe`](https://github.com/hengzhe-zhang/EvolutionaryForest/tree/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe)
(2026-06-10). Bu güncel sürümün tez deneyinde kullanılmış sürüm olduğu
kanıtlanmadı. `docs` altında makale PDF'si bulunmadı; tezdeki [266], PDF 280,
SR-Forest makalesidir.

- **SHM:** [`experiment/methods/GP_SHM.py:7-27`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/experiment/methods/GP_SHM.py#L7-L27)
  örneğinde `key_item="String"` seçilir.
  [`semantic_hoist.py:135-162,220-232`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/evolutionary_forest/component/bloat_control/semantic_hoist.py#L135-L162)
  yapısal metni anahtar olarak kullanır; yeterli ağaç yoksa yeni ağaç üretir.
  Son davranış, eksik ağaçla dönebilen tez Algoritma 1 ile çelişir. Hoist
  sonrası yeniden değerlendirme bu kod yolunda açıkça yapılmadan seçime
  geçilir ([`forest.py:4659-4685`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/evolutionary_forest/forest.py#L4659-L4685));
  bu durum tezdeki sıralama ile uyumlu olsa da değiştirilmiş bireyin eski
  uygunluğunun kullanımına yol açabilir. Yeniden değerlendirme sonraki
  aşamada, açık sapma olarak ele alınacaktır.
- **Lexicase:** [`selection.py:224-265`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/evolutionary_forest/component/selection.py#L224-L265)
  MAD'ı her filtrede kalan adaylardan hesaplar ve eşitliği kabul eder. Tezin
  3.1–3.2 denklemlerindeki popülasyon ifadesinin yorumlanması belirsizdir:
  varsayılan yorumda MAD tüm popülasyondan, minimum ise kalan adaylardan
  hesaplanacak ve eşitlik tutulacaktır. `lexicase.mad_scope` ile kaynak
  davranışı olan `candidates` seçilebilecektir. Lexicase henüz uygulanmadı.
- **GSG:** [`GP_SHM.py:16-18`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/experiment/methods/GP_SHM.py#L16-L18)
  `EDA-Terminal-PM` kullanır. [`estimation_of_distribution.py:296-361,379-433,560-584`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/evolutionary_forest/strategies/estimation_of_distribution.py#L296-L361)
  seçilmiş iyi bireylerde terminal tekrarlarını ağaç katsayılarıyla
  ağırlıklandırır; sayaçlar birden başlar ve normalize edilir. Elit seçimi ve
  diğer seçenekler yapılandırmaya bağlıdır; bu güncel örneğin tez deneyinin
  kesin GSG yapılandırması olduğu henüz doğrulanmamıştır.
- **DTS:** [`forest.py:3036-3044`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/evolutionary_forest/forest.py#L3036-L3044)
  DEAP çift turnuvasını `fitness_first=True`, 7 ve 1.4 ile bağlar.
- **Tarpeian:** [`tarpeian.py:18-28`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/evolutionary_forest/component/bloat_control/tarpeian.py#L18-L28)
  büyük bireylerin bir kısmını eler; tez kötü uygunluk verilmesini anlatır.
- **PAP:** [`prune_and_plant.py:20-66`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/evolutionary_forest/component/bloat_control/prune_and_plant.py#L20-L66)
  kök dışı işlev düğümünü seçer, eski alt ağacı kopyaya taşır ve orijinalde
  terminalle değiştirir. [`forest.py:5304-5312`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/evolutionary_forest/forest.py#L5304-L5312)
  olasılığı çağrı düzeyinde uygular; tezin yalnızca 0,5 verdiği ayrıntı
  için özgün kaynak ayrıca incelenmelidir.
- **α-MOGP:** [`alpha_dominance.py:16-60`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/evolutionary_forest/component/bloat_control/alpha_dominance.py#L16-L60)
  NSGA-II ve ön cephenin ortalama boyutuna dayalı α güncellemesi uygular.
- **TS-S:** [`selection.py:1090-1110`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/evolutionary_forest/component/selection.py#L1090-L1110)
  hata vektörlerine Wilcoxon uygular; `p < 0.05` ise uygunluğu iyi olanı,
  değilse küçüğü seçer. Aynı vektörde mevcut adayı korur. Tezin “semantik
  farkı” ifadesinin hata vektörüne indirgenmesi ayrıca doğrulanmalıdır.
- **DSA:** [`direct_semantic_approximation.py:19-49`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/evolutionary_forest/component/bloat_control/direct_semantic_approximation.py#L19-L49)
  ölçeklemeyi sabit çarpanla yapar. Ancak eşik olarak ortalama ağaç düğüm
  sayısı yerine `len(p.gene)` kullanması tezdeki ağaç boyutuyla çelişir;
  bu davranış kopyalanmayacaktır.
- **Budama:** [`evaluation.py:919-922`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/evolutionary_forest/component/evaluation.py#L919-L922)
  eşdeğer düğümler için tam dizi eşitliği kullanır. Sabit düğüm toleransı
  ve diğer yöntemlerin eksik ayrıntıları uygulanmadan önce ayrıca incelenecek.

## Temsil ve varyasyon — Aşama 2

- **Derinlik:** Tez kökün indeksini belirtmez. Kenar sayımı kullanıldı:
  kök/yaprak 0, doğrudan çocuk 1. Bu, kaynak örneğinin DEAP ağaç yüksekliği
  kullanımıyla uyumludur.
- **Başlatma:** Tez minimum derinliği belirtmez. Güncel
  [`GP_SHM.py:14-16`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/experiment/methods/GP_SHM.py#L14-L16)
  `0-6` verdiğinden varsayılan minimum **0** seçildi; kaynak bulunmasaydı
  istenen varsayılan 2 olacaktı. `initial_min_depth` değiştirilebilir.
  Ramped half-and-half katmanları olabildiğince eşit dağıtılır; grow
  düğümünde terminal olasılığı terminal sayısı / tüm sembol sayısıdır;
  `grow_terminal_probability` ile değiştirilebilir.
- **Karekök:** Tez negatif girdiyi açıklamaz. Kaynak
  [`primitive_functions.py:240-241`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/evolutionary_forest/component/primitive_functions.py#L240-L241)
  uyarınca `sqrt(abs(x))` varsayılandır; `sqrt_mode` değiştirilebilir.
- **Derinlik aşımı:** Tezde yok. Varsayılan olarak sınırı aşan yavrunun
  tamamı karşılık gelen orijinal ebeveynle değiştirilir; `depth_limit_policy`
  ile hata verme seçilebilir. Güncel kaynak
  [`multigene_gp.py:1113-1172`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/evolutionary_forest/multigene_gp.py#L1113-L1172)
  bunun yerine aşan ağacı bir ebeveyn ağacıyla değiştirir; varsayılan
  kullanıcı talebini izler ve kaynakla aynı olduğu iddia edilmez.
- **Olasılıklar:** Tez oranların hangi sıklıkta uygulandığını belirtmez.
  `probability_application=per_round` seçimiyle 10 çaprazlama turunun her
  birinde 0,9 ve her yavrunun 10 mutasyon turunun her birinde bağımsız 0,1
  kullanılır. Güncel kaynak [`generation.py:213-275`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/evolutionary_forest/component/generation.py#L213-L275)
  bu sıklığı destekler. Alternatif `per_pair` yapılandırılabilir.
- **Diğer varyasyon ayrıntıları:** Tezde mutasyon alt ağacının başlangıç
  boyutu ve çaprazlama noktasının kökü içerip içermediği yoktur. Güncel
  kaynak varsayılanı mutasyonda `full` 0–2 derinlikli ağaç ve DEAP
  `cxOnePoint` (kök hariç); burada da bunlar kullanıldı. `mutation_method`,
  mutasyon aralığı ve `crossover_include_root` yapılandırılabilir. İşlev
  değerlendirmesinde taşma ve geçersiz sonuçlar
  sessizce kırpılmak yerine hata verir; bu da tezde belirtilmeyen bir seçimdir.

## Ridge ve değerlendirme — Aşama 3

- **α kümesi:** Tez 3.2.1, Ridge ve LOOCV belirtir ancak α değerlerini
  belirtmez. Aynı EvolutionaryForest sürümünde
  [`GP_SHM.py:18-19`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/experiment/methods/GP_SHM.py#L18-L19)
  `RidgeCV` seçer ve özel `ridge_alphas` vermez;
  [`forest.py:2173-2200`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/evolutionary_forest/forest.py#L2173-L2200)
  bu durumda `[0.1, 1, 10]` kullanır. Bu değerler `ridge.alphas` içinde
  değiştirilebilir. Güncel sürümün tez deneyinde kullanıldığı kanıtlanmadı.
- **Ölçekleme:** Ham girdiler, hedef ve varsayılan olarak oluşturulmuş
  özellikler yalnızca dış eğitim kümesinde fit edilen ayrı `StandardScaler`
  nesneleriyle ölçeklenir; test verisi fit işlemlerine girmez. Tez 3.3.2
  standardizasyonun bölmeyle ilişkisini açıkça belirtmez. Oluşturulmuş
  özelliklerin ölçeklenmesi `ridge.standardize_constructed_features` ile
  değiştirilebilir; tahminler hedefin özgün ölçeğine döndürülür.
  Kaynakta [`forest.py:2360-2375`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/evolutionary_forest/forest.py#L2360-L2375)
  oluşturulmuş öznitelikler Ridge'den önce `SafetyScaler` ile işlenir;
  [`SafetyScaler.py:8-46`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/evolutionary_forest/model/SafetyScaler.py#L8-L46)
  bunun `StandardScaler` türevi olduğunu, çok küçük ölçekler ve sonlu
  olmayan değerler için farklı koruma kullandığını gösterir. Burada geçersiz
  ağaç çıktısı sessizce düzeltilmez; açık hata verilir.
- **LOOCV yorumu:** Kapalı form, dış eğitim kümesinde bir kez fit edilmiş
  ölçekleyicileri sabit tutarak Ridge katsayılarını her örnek için dışarıda
  bırakır. Bu nedenle dış test sızıntısı yoktur; fakat iç LOOCV'de dışarıda
  bırakılan eğitim satırı ölçekleyicilerin fit işlemine katılır. Ölçekleyicileri
  her iç katmanda yeniden fit eden uçtan uca LOOCV ile aynı değildir. α,
  aynı LOOCV vektörleri üzerinden seçilir; bu da iç içe α seçimi değildir.
  Hata vektörü standartlaştırılmış hedef ölçeğindedir.
- **Nihai model:** Tez 3.2.1 en düşük ortalama kare hatasını belirtir ancak
  bunun hangi hata olduğu açık değildir. Önceki istem doğrultusunda en düşük
  **ortalama LOOCV kare hatası** seçilir; eşitlikte ilk aday korunur. Bu bir
  yorumdur; model seçimi pilot döngüsüne bağlanmıştır, tam deney henüz yoktur.

## SHM, budama ve lexicase — Aşama 4

- **Hoist:** Tez Algoritma 1 her ağacın kökü dâhil alt ağaçlarını tarar,
  pozitif en büyük merkezlenmiş mutlak kosinüslü ve daha önce seçilmemiş
  ağacı ekler. Varsayılan `shm.hash_mode: structural`, güncel kaynağın metin
  anahtarı seçimiyle uyumludur; `semantic` seçeneği eğitim çıktı baytlarını
  tam karşılaştırır, `check_duplicates: false` kontrolü kapatır. Semantik
  bayt eşitliği yaklaşık eşitlik değildir.
- **Eksik veya boş sonuç:** Tezde bunların sonraki nesilde nasıl işleneceği
  yoktur. `underfilled_policy: keep` ile 10'dan az fakat en az bir ağaçla
  devam edilir; `empty_policy: keep_original` ile hiç ağaç seçilemezse
  orijinal birey korunur. Her ikisi `raise` olarak değiştirilebilir.
  `underfilled` sayacı boş olmayan ve yapılandırılmış ağaç sayısından az
  sonuçları, `empty` ise sıfır sonuçları sayar; birbirlerini kapsamazlar.
  `duplicate_skips`, tarama sırasında atlanan adayları sayar; aynı aday
  yinelemeli taramada birden fazla kez sayılabilir.
  Eksik bireylerin her ebeveyni için de yapılandırılmış 10 varyasyon turu
  kullanılması bir yorumdur.
- **Budamalar:** Tezde sayısal tolerans yoktur. Varsayılan mutlak `1e-8`,
  göreli `0` kullanılır ve ikisi yapılandırılabilir. İki strateji ayrı ayrı
  kapatılabilir. Sabit değer eğitim çıktısının ilk değeridir. Her yerel
  değiştirme, ağaç kökünün *başlangıçtaki* eğitim çıktısına da tolerans
  içinde kalması şartıyla kabul edilir; böylece yerel farkların üst
  düğümlerde büyümesi önlenir. Bu yalnız eğitim kümesindeki davranışı
  korur, görülmemiş girdilerde eşdeğerlik garantisi vermez.
  [`evaluation.py:919-922,965-969`](https://github.com/hengzhe-zhang/EvolutionaryForest/blob/d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe/evolutionary_forest/component/evaluation.py#L919-L922)
  güncel kaynakta eşdeğerlik için tam dizi eşitliği, sabitlik için
  `np.unique` kullanıldığını gösterir; `1e-8` bu kaynaktan farklıdır.
- **İşlem sırası ve değerlendirme:** Tez budamaların hoist'e göre kesin
  zamanını açıklamaz. Varsayılan hoist'ten sonra budamadır;
  `pruning_order: before_hoist` alternatiftir. Birey değiştiğinde seçimden
  önce yeniden değerlendirilmesi kullanıcı talebidir ve tezde açık değildir;
  `reevaluation: always` ile değişmeyenler de yeniden değerlendirilebilir.
  `reevaluations`, bu ek fit işlemlerini sayar.
- **Lexicase:** MAD varsayılan olarak ilk popülasyonun ilgili örneğindeki
  kayıplarından, minimum ise kalan adaylardan hesaplanır; `<=` kullanılır.
  `lexicase.mad_scope: candidates`, güncel EvolutionaryForest'ın kalan
  adaylardan MAD hesaplama davranışını seçer. Her durumda sonlu negatif
  olmayan hata vektörleri gerekir.
- **Pilot:** `gpfc.experiment.pilot` yalnızca küçük entegrasyon denemesi içindir;
  GSG, diğer yöntemler, checkpoint ve tam tez bütçesi henüz yoktur. 80:20
  bölünmüş test verisi yalnızca son model seçildikten sonra kullanılır.

## DepthLimit ve süre ölçümü — Aşama 5 öncesi

- **Karşılaştırma yorumu:** DepthLimit, SHM-GP ile aynı çok ağaçlı gösterimi,
  derinlik sınırını, Ridge değerlendirmesini, epsilon-lexicase seçimini,
  elitizmi, varyasyon bütçesini ve tohuma bağlı 80:20 bölmeyi kullanır.
  Hoist ve iki budama yalnız SHM-GP'de uygulanır; GSG iki yöntemde de yoktur.
  Bu seçim kullanıcının talebidir; karşılaştırma yönteminin bütün uygulama
  ayrıntılarının tez tarafından belirlendiği iddia edilmez.
- **Nesil sayımı:** Mevcut Aşama 4 pilotu gibi başlangıç popülasyonu nesil 0
  olarak değerlendirilir; 100 yavru üretim turunun ardından nesil 100 de
  değerlendirilir. Dolayısıyla 100 tur için 101 popülasyon değerlendirilir.
  Tezde bu indeksleme açık olmadığından bu bir uygulama yorumudur.
- **Performans:** Aynı eğitim bölmesindeki bireylerin deterministik
  değerlendirmeleri sınırlı bir LRU önbellekte saklanır; sayaçlar önbellekten
  yeniden oynatılır. Hoist içinde alt ağaç puanları, tek bir budama sırasında
  alt ağaç çıktıları ve aynı kayıp matrisinin popülasyon MAD'leri saklanır.
  Hesap sayıları değil algoritmik sayaçlar raporlanır. BLAS tek iş parçacığıyla
  çalışır; checkpoint bu seçimi, sürümleri ve ilgili kodun ve verinin özetini
  doğrular. İstenen önbellek büyüklüğü komut satırında ayarlanabilir.
- **Bellek ve süre:** Süre veri yüklemesinden sonraki evrim ve checkpoint
  işlemlerinin birikimli duvar saatidir; süreç yeniden başlarsa yalnız çalışan
  ve checkpoint'e kaydedilen dönemler toplanır. Kesintide son checkpoint
  sonrasında kaybedilen hesap süresi toplama girmez. Windows'ta süreç başına `PeakWorkingSetSize` ölçülür,
  kesintili çalışmada süreçlerin en yüksek değeri raporlanır. Bu değer sistemin
  toplam bellek tüketimi veya çoklu süreç toplamı değildir.
- **Checkpoint yazımı:** Her yazım aynı dizinde ayrı bir geçici dosyaya
  yapılır ve atomik `os.replace` kullanılır. `PermissionError` durumunda dört
  tekrar sırasıyla 0,5, 1, 2 ve 4 saniye bekleyerek günlüğe kaydedilir.
  Beşinci başarısızlıkta hata yükseltilir; önceki checkpoint ve geçici dosya
  korunur. Bu kod değişikliği güvenlik özeti doğrulaması nedeniyle eski kodla
  üretilen checkpoint'lerden yeni kodla devamı engeller; eski dosyalar
  değiştirilmez ve yeni ölçüm yeni bir denemede başlar.

## V2 ana deney: VJM-GP ve VJM-GP+Cache

- **Karşılaştırma kapsamı:** Mevcut sekiz yöntem korunur; VJM-GP ve
  VJM-GP+Cache bağımsız yöntemler olarak eklenir, SHM+VJM hibriti eklenmez.
  V2, 8 veri kümesi × 5 tohum × 11 yöntem = 440 koşudur. V1'in
  `results\size_control\` çıktıları korunur; yeni çıktılar yalnız
  `results\vjm_comparison\` altına yazılır.
- **VJM entegrasyonu:** Pilotun vicinal kabulü ve `tau`/`mu` kuralı, O1/O2
  amaçları, NSGA-II hayatta kalması, harici Pareto arşivi ve arşivden
  `O1 + tau * O2` ile seçim `gpfc\` içinde uygulanır. Tohuma bağlı vicinal
  RNG'si evrim RNG'sinden ayrıdır. Bu, pilotin ortak RNG akışından bilinçli
  farktır ve mevcut sekiz yöntemin akışını değiştirmez.
- **Ortak temsil farkları:** Pilot/tez tercihlerinin yerine ana deneyin
  fonksiyon kümesi, 0–6 başlangıç derinliği, sabit 10 ağaç, azami derinlik
  10 ve Ridge alpha kümesi `[0.1, 1.0, 10.0]` kullanılır. Bu ayarlar VJM ve
  diğer GP yöntemlerinde ortaktır.
- **Hayatta kalma farkı:** Pilotin iki eliti yerine 200 ebeveyn ve 200 yavru
  arasında NSGA-II, harici Pareto arşivi ve tau-ağırlıklı nihai seçim
  kullanılır. VJM'ye yapay iki elit eklenmez; ortak varyasyon ve popülasyon
  bütçesi korunur.
- **Önbellek ve süre:** 2048 girdili birey LRU'su tüm GP yöntemlerinde
  korunur. Yalnız VJM-GP+Cache ayrıca koşu kapsamında en çok 32768 ağaç
  değerlendirme çifti tutan LRU kullanır; VJM-GP'de ağaç cache'i kapalıdır.
  Tek seferlik vicinal hazırlama süresi her iki VJM `time_s` değerine eklenir.
  Ağaç cache isabet oranı ve VJM-GP'ye göre hızlanma kaydedilir.
- **Fonksiyonel karmaşıklık:** V1'in yalnız GP yöntemlerine uygulanan
  keşifsel Jensen incelemesinden farklı olarak V2, 11 yöntemin nihai modelleri
  için aynı vicinal noktalar üzerinde ortak Jensen açığını hesaplar. Eğitimde
  fit edilmiş ölçekleyici ve Ridge katsayıları sabit, tahminler standart
  hedef ölçeğinde ve kırpmasızdır.

## İlk deneyin yerel ham verileri ve yeniden düzenleme

İlk deneyin ham koşu dosyaları `results/raw\`, yerel günlükleri
`results/logs\` altındadır; bu dosyalar `.gitignore` nedeniyle depoda
izlenmez. Mevcut çalışma kopyasında bulunan dosyalar depoya eklenmemiş,
silinmemiş ve yeniden düzenleme sırasında yerinde bırakılmıştır. Temiz bir
klonda bu ham veri ve günlükler bulunmaz; `results/size_control/raw\`
işaretçisi ham veri içermez.

İlk keşifsel Jensen analizi `gpfc.analysis.jensen_posthoc` kodunda eski
`results/raw\` yolundan ham veriyi okur ve sonuçları
`results/jensen_posthoc\` altına yazar. Temiz klonda bu analizi çalıştırmak
için ilk deneyin yerel ham verisinin ayrıca sağlanması gerekir. V1 ve VJM
karşılaştırması için terminal ilerleme monitörleri ve `run.sh` başlatıcısı
yalnızca kolaylık betikleri olduklarından kaldırılmıştır; deney kodu ve
kayıtlı çıktılar bunlara bağlı değildir. İlk deneyin yerel ham verisi,
VJM karşılaştırmasının izlenen `results/vjm_comparison/raw\` verisiyle
karıştırılmamalıdır.
