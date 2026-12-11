# Final Model Kararlılık ve Açıklanabilirlik Sonuçları

TD-HiTAF-Fixed 10×5 dış kat üzerinde yeniden kurulmuş, 50 fusion modelinin katsayıları ve held-out uzman perturbasyonları kaydedilmiştir. Yeniden koşu ortalaması accuracy 0,9190 ve ROC-AUC 0,9779 olup kilitli sonuçla uyumludur.

| Bileşen | Seçim sıklığı | Ortalama olasılık perturbasyonu | Ortalama ΔAUC çıkarıldığında |
|---|---:|---:|---:|
| Task 19 | 0,96 | 0,0271 | −0,0060 |
| pressure_mean | 0,96 | 0,0267 | −0,0043 |
| air_time | 0,84 | 0,0138 | −0,0009 |
| total_time | 0,76 | 0,0107 | −0,0005 |
| max_y_extension | 0,70 | 0,0080 | ≈0 |
| pressure_var | 0,58 | 0,0076 | ≈0 |

Task 19 ve `pressure_mean` hem yüksek seçim sıklığı hem de en büyük held-out perturbasyon etkisini göstermiştir. Diğer tekil uzmanların AUC etkisi küçük ve katlar arasında değişkendir; bu nedenle nedensel biyobelirteç iddiası kurulmaz. Bulgular model-içi ilişkilerdir ve demografik değişkenler olmadan klinik yorumlanamaz.

