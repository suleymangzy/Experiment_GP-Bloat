# Keşifsel Jensen analizi

Bu analiz ana deney sonuçlarını değiştirmez ve evrimi yeniden çalıştırmaz.
Yalnız sekiz GP yönteminin 320 son modeli incelenir; RidgeCV dahil değildir.
Analiz tanımı hesaplamadan önce commit edilir.

İlk deneyin ham koşuları `results/raw/` altında yalnız yerel olarak bulunur ve
Git'te izlenmez. Bu nedenle temiz bir klonda analiz girdisi yoktur; burada
listelenen sonuçlar yeniden hesaplanmış değil, arşivlenmiş keşifsel çıktılardır.
Bu aracın varsayılan girdisi `results/raw/`, çıktısı
`results/jensen_posthoc/` konumudur.

## Kaynak ve ölçü

Pilot: [a61f9f6761acc51781b513010abe5a512cd19b76](https://github.com/suleymangzy/vjm-gp-pilot/tree/a61f9f6761acc51781b513010abe5a512cd19b76).
`vjm_pilot/vjm_gp.py:27-38` ölçüyü çağırır; asıl formül
`vjm_pilot/objectives.py:31-36`, K=10 ise `vjm_pilot/config.py:16` içindedir.
Her eğitim örneği için on karışımın karesel Jensen farkının maksimumu alınır;
ölçü bu maksimumların ortalamasıdır.

## Önceden belirlenmiş uygulama

- Checkpoint'teki seçili ağaçlarla Ridge modeli aynı eğitim bölmesinde yeniden
  kurulur. Her 320 modelin hem eğitim hem test R² değeri, kayıtlı değerle
  mutlak 1e-10 toleransında eşleşmeden hiçbir Jensen hesabı yapılmaz.
  Bölme ve veri özetleri ile checkpoint bütünlüğü de doğrulanır.
- Her veri kümesi ve tohum için, yalnız eğitim örneklerinden her örneğe kendisi
  dışında eşit olasılıkla on eş ve bağımsız Beta(10,10) lambda seçilir.
  SHA256 ile küme adı ve tohumdan türetilen RNG, bütün yöntemler için aynı
  eş ve lambdaları üretir. Bu basit örnekleme, pilotun örnekleme sürecinin
  aynısı değildir.
- Mixup ham girdi uzayında yapılır; eğitim bölmesinde öğrenilen afin girdi
  standardizasyonundan sonra mixup ile matematiksel olarak eşdeğerdir. Jensen
  tahminleri eğitim hedefi standart ölçeğindedir ve **kırpılmaz**. R²
  doğrulamasında ise ana deneydeki gibi ham hedef ölçeğinde tahminler eğitim
  hedefinin minimum ve maksimumuna kırpılır.
- Pilotun `vjm_pilot/vicinal.py:46-50` eş seçimi eğitim etiketlerine bağlıdır;
  `:66-70` içindeki sonlu eşikli manifold elemesi de eğitim etiketlerini
  kullanır. Bu analizde ne etiket ağırlıklı eş seçimi ne manifold elemesi
  uygulanır; test verisi çift seçiminde veya Jensen hesabında kullanılmaz.
- Her kümede Jensen ile test R² ve eğitim R² − test R² arasındaki Spearman
  sıra korelasyonları 40 yöntem-tohum gözlemi üzerinden hesaplanır. Bunlar
  bağımlı ve eşleştirilmiş gözlemlerdir; korelasyonlar betimleyicidir, bağımsız
  gözlem varsayımlı p-değerleri verilmez. Sabit değişkenlerde korelasyon
  tanımsızdır.
- Yöntem sıraları küme ve yöntem başına beş tohum medyanından hesaplanır.
  Küçük Jensen ve eğitim-test farkı, büyük test R² daha iyi sıradadır;
  eşitliklerde ortalama sıra kullanılır.

Çalıştırma: `.\.venv\Scripts\python.exe -m gpfc.analysis.jensen_posthoc`.
Çıktılar: `runs.csv`, `correlations.csv`, `method_ranks.csv`.
