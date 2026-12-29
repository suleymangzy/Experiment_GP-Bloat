# Ana deney raporu

## Sonuç

**SHM-GP'nin model boyutunu küçültürken genellemeyi koruduğu hipotezi bu
deneyde desteklenmemiştir.** SHM-GP, beş yönteme karşı sekiz veri kümesinin
tamamında daha küçük medyan ağaçlar üretmiştir; ancak PAP ve TS-S karşısında
bu örüntü tutarlı değildir. Test R² ve eğitim-test farkında da bütün
karşılaştırmalarda genellemenin korunduğu gösterilememiştir. Anlamlı fark
bulunmaması eşdeğerlik veya genellemenin korunduğu anlamına gelmez.

## Tasarım ve doğrulama

Önceden kaydedilmiş [protokol](docs/PROTOCOL.md) ve
[uygulama seçimleri](docs/DEVIATIONS.md) geçerlidir. Sekiz veri kümesi,
beş tohum ve sekiz GP yöntemiyle **320 GP**, aynı bölmelerde ayrı bir referans
olarak **40 RidgeCV** koşusu tamamlanmıştır. GP'de 200 birey ve 100 yavru
üretim turu kullanılmış, nesil 0–100 değerlendirilmiştir.
Her bölmede 100 eğitim örneği kullanılmış; kalan örnekler test için ayrılmıştır.

`results/raw/experiment_commit.txt` içeriği
`004b3a7a24acec45c7701bf319b9d953a63c6520`'dır. Her koşunun checkpoint'i,
özeti, yapılandırması ve veri özeti kontrol edildi; 360 parmak izi kayıtlı
commit'in kaynakları, yerel veri dosyaları, koşu parametreleri ve kaydedilmiş
ortam sürümleriyle yeniden hesaplanan değerlerle eşleşti. Kaynakların commit
ile karşılaştırılmasında Windows satır sonları normalize edildi; parmak izi
hesabında deneyde kullanılan yerel dosya baytları korundu. Her GP eğrisinde
101 nesil vardır. Bu kontrol, ayrı bir koşu başına commit kaydı değil,
kaydedilen parmak izleri ve başlatma günlüğüne dayalı kaynak tutarlılığıdır.

Olay günlüğünde 360 başarılı çıkış ve başarısız çıkış yoktur;
`experiment-errors.log` boştur. `nikuradse_2 / PAP / tohum 1` koşusunda
checkpoint'in atomik değiştirilmesi bir kez engellenmiş ve 0,5 saniye sonra
yeniden denenmiştir; koşu başarıyla tamamlanmıştır. Bu uyarı 360 koşu
günlüğündeki tek hata/uyarı/yeniden deneme kaydıdır.

## Küme başına sonuçlar

Her hücrede SHM-GP için beş tohumun medyanı verilir; test R² yanında
en küçük–en büyük değerler gösterilir. Fark, eğitim R² eksi test R²'dir.
Boyut, seçilen modelde ağaç başına ortalama düğüm sayısıdır. RidgeCV
sıralamaya dahil edilmemiştir.

| Veri kümesi | SHM-GP test R² (aralık) | SHM-GP fark | SHM-GP boyut | RidgeCV test R² medyanı |
|---|---:|---:|---:|---:|
| 547_no2 | 0,2797 (0,2348–0,3480) | 0,4750 | 3,50 | 0,4483 |
| 294_satellite_image | 0,7513 (0,7161–0,7636) | 0,1555 | 2,60 | 0,6923 |
| 1028_SWD | 0,2793 (0,2087–0,3240) | 0,3620 | 3,00 | 0,3683 |
| 574_house_16H | 0,0418 (-0,4010–0,2281) | 0,7684 | 4,00 | 0,1331 |
| 197_cpu_act | 0,8397 (0,6631–0,9571) | 0,1498 | 2,20 | 0,8370 |
| nikuradse_2 | 0,9715 (0,9689–0,9759) | 0,0136 | 4,44 | -0,0258 |
| 201_pol | 0,7364 (0,6789–0,8474) | 0,1754 | 3,80 | 0,4197 |
| first_principles_supernovae_zr | 0,9980 (0,9972–0,9990) | 0,0009 | 5,40 | 0,4782 |

RidgeCV eksi SHM-GP eşleştirilmiş test R² farkının 40 koşudaki medyanı
-0,0485'tir; 16 eşleşmede RidgeCV daha yüksektir. Bu özet, kümeler arası
farklılıkları gizleyebilir. Dört kümelik grup medyanları SHM-GP için sırasıyla
0,2795 ve 0,9056; RidgeCV için 0,4083 ve 0,4489'dur. Grup etiketleri
doğrusallığın kanıtı değildir; bunlar yalnızca betimleyici sonuçlardır.

## Yöntem karşılaştırmaları

Sekiz kümedeki beş tohum medyanlarıyla yapılan Friedman testinde test R²
için χ²(7) = 6,2500, p = 0,5109 ve Kendall W = 0,1116; ortalama ağaç
boyutu için χ²(7) = 48,1237, p = 3,37 × 10⁻⁸ ve W = 0,8594'tür.
SHM-GP'nin ortalama sırası test R²'de 4,75, boyutta 1,875'tir; küçük sıra
daha iyidir. PAP da boyutta 1,875 ortalama sıraya sahiptir.

SHM-GP'nin medyan ağaç boyutu DepthLimit, DTS, Tarpeian, alpha-MOGP ve
DSA'dan sekiz kümenin sekizinde daha küçüktür; PAP'a karşı dördünde,
TS-S'e karşı beşindedir. PAP'ın test R² medyanı altı kümede daha yüksektir;
eğitim-test farkı yedi kümede daha küçüktür. Bu sayımlar betimleyicidir.
Yedi ikili karşılaştırmaya her ölçütte ayrı uygulanan Holm düzeltmesinden
sonra hiçbir Wilcoxon karşılaştırması 0,05 düzeyinde anlamlı değildir:
en küçük düzeltilmiş p, boyutta 0,0547; test R²'de 0,7656'dır.

Yalnız sekiz küme olduğundan ikili testlerin gücü düşüktür. Wilcoxon ve
Friedman sonuçları keşifseldir; çoklu karşılaştırma, küçük örneklem ve
eşdeğerlik testi yapılmaması güçlü genelleme iddialarını sınırlar. Test
R² tahminleri eğitim hedef aralığına kırpılmıştır. Düğüm sayısı işlevsel
karmaşıklıkla aynı değildir; çalışma süresi ve tepe bellek ölçümlerinin
tanımları [sapmalar belgesindedir](docs/DEVIATIONS.md).

## Tablolar ve şekiller

- [Küme ve yöntem özetleri](results/tables/dataset_summary.csv):
  bütün ölçütler için beş tohumun medyanı, en küçüğü ve en büyüğü.
- [Eşleştirilmiş farklar](results/tables/paired_differences.csv) ve
  [RidgeCV karşılaştırması](results/tables/ridge_comparison.csv):
  aynı küme ve tohumda yöntem eksi SHM-GP.
- [Grup betimlemeleri](results/tables/group_descriptive.csv),
  [Friedman](results/tables/friedman.csv),
  [ortalama sıralar](results/tables/ranks.csv) ve
  [Wilcoxon–Holm](results/tables/wilcoxon_holm.csv).

İlk iki şekilde seçilen modeller, son şekilde ise her neslin popülasyonundaki
ortalama ağaç boyutlarının tohum medyanları gösterilir.

![Test R² medyanları ve tohum aralıkları](results/figures/test_r2.png)

![Ağaç boyutu ve test R²](results/figures/size_vs_test_r2.png)

![Nesillere göre popülasyon ağaç boyutu](results/figures/tree_size_by_generation.png)
