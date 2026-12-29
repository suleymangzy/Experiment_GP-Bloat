# Süre ölçümü verileri

`pmlb==1.0.1.post3` ile alınan bu üç kümenin satır ve özellik sayıları
paketin seçilmiş metaverisiyle doğrulandı. Kullanılan yerel TSV.GZ
dosyalarının SHA-256 özetleri aşağıdadır. Paket sürümünün sabitlenmesi,
uzak PMLB veri deposunun içeriğinin de sabitlendiği anlamına gelmez.

| Küme | Örnek | Özellik | Yerel dosya SHA-256 |
|---|---:|---:|---|
| 1089_USCrime | 47 | 13 | `87e72c4ff87a260c5a418af937b27f4b5212c8ff9453c444b7a561cdd9805440` |
| 556_analcatdata_apnea2 | 475 | 3 | `8252bbd3dd02772b41b363bba60cbf2bbb26e3d0117c61dc83493949bec6565a` |
| 4544_GeographicalOriginalofMusic | 1059 | 117 | `4f691d118fed8dba985cdd71f035a7009763906edde8c2e1fa105c6f5afbf7b9` |

CPU: Intel Core i5-13420H, 8 çekirdek ve 12 mantıksal işlemci. Koşular
tek tek ve tek BLAS iş parçacığıyla yapılır.
