# Q1/Q2 Gönderim Öncesi Final Deneysel Kanıt Raporu

## Final yöntem

TD-HiTAF-Fixed; 25 görev uzmanı ile 18 descriptor-across-task uzmanını outer-training OOF olasılıkları üzerinden elastic-net fusion ile birleştirir. Karar eşiği 0,5'tir.

## Ana leakage-kontrollü sonuç

| Metrik | Değer |
|---|---:|
| Accuracy | 0,919 |
| Balanced accuracy | 0,919 |
| ROC-AUC | 0,977 |
| PR-AUC | 0,979 |
| Brier | 0,064 |

Katılımcı-düzeyi paired analizde TD-HiTAF, Random Forest'a karşı ΔAUC +0,0346 (Holm p=0,0003), HiTAF'a karşı +0,0131 (Holm p=0,0026) sağlamıştır. Tam CA-HiTAF ile AUC farkı yoktur; tercih nedeni parsimony'dir.

## Ablasyon kanıtı

- Descriptor dalı çıkarılırsa ΔAUC −0,0146; %95 tekrar-aralığı [−0,0205, −0,0086].
- Görev dalı çıkarılırsa ΔAUC −0,0082; aralık [−0,0128, −0,0036].
- Global dalın ek katkısı desteklenmemiştir.
- Adaptif eşik balanced accuracy'yi 0,9191'den 0,9128'e düşürmüştür.

## Açıklanabilirlik ve kararlılık

Task 19 ve `pressure_mean` 50 dış katın %96'sında seçilmiş ve en büyük held-out perturbasyon etkisini göstermiştir. `air_time`, `total_time`, uzamsal genişlik ve basınç değişkenliği ikincil katkılar sağlamıştır. Bunlar model-içi ilişkilerdir; nedensel veya klinik biyobelirteç olarak yorumlanmaz.

## Literatür replikasyonu ve best-seed

IEEE Access 2024 yönteminin en yakın doğrulanabilir eşdeğeri, 100 adet 80/20 split içinde iki seedde yayınlanan %97,14 accuracy'yi tam üretmiştir; aynı pipeline ortalaması %86,7 ve leakage-kontrollü 10×5 sonucu %88,3'tür. TD-HiTAF'ın en iyi tek 35 kişilik dış katı %100'dür; bu post-hoc değer ana sonuç değildir.

## Bilimsel sınırlar

- Tek 174 kişilik retrospektif kohort ve dış merkez doğrulaması yoktur.
- Demografi, MCI, hastalık evresi ve ayırıcı tanı sınıfları yoktur.
- Ardışık yöntem geliştirme aynı kohort üzerinde yapılmıştır.
- Ham sinyal/görüntü resmî UCI paketinde bulunmamaktadır.
- Klinik erken tanı veya bağımsız genellenebilirlik iddiası kurulamaz.

## Dış veri final kanıtı

Kilitli TD-HiTAF mimarisi Preti–Bolognini ve Meulemans–Inputlog verilerinde
yeniden eğitilmiş; aynı outer katlarda lojistik regresyon, SVM, Random Forest
ve XGBoost ile karşılaştırılmıştır. Bu deneyler DARWIN ağırlıklarının doğrudan
dış testi değil, mimari yeniden uygulamasıdır.

| Analiz | TD-HiTAF accuracy / AUC | En güçlü baseline | Baseline accuracy / AUC | Sonuç |
|---|---:|---|---:|---|
| Preti tam kohort | 0,960 / 0,983 | RF accuracy; descriptor-only AUC | 0,972 / 0,988 | TD üstün değil; age-only AUC 0,972 |
| Preti yaş ≥82 | 0,815 / 0,893 | Logistic Regression | 0,823 / 0,924 | TD üstün değil |
| Preti 1:1 yaş eşleştirme | 0,829 / 0,915 | Logistic Regression | 0,838 / 0,928 | TD üstün değil |
| Inputlog 10×5 | 0,824 / 0,868 | Logistic Regression | 0,886 / 0,946 | LR AUC anlamlı biçimde daha yüksek |
| Inputlog LOOCV | 0,828 / 0,829 | Logistic Regression | 0,897 / 0,943 | Duyarlılık sonucu LR lehine |

Inputlog katılımcı-düzeyi paired analizinde TD−LR ΔAUC −0,0714 ve
Holm-düzeltilmiş permutation p=0,0354'tür. Dış task-only/descriptor-only
ablasyonları füzyonun tutarlı üstünlüğünü desteklememiştir. Bu nedenle yöntemin
katkısı üç veri kümesinde performans üstünlüğü olarak değil, DARWIN'deki güçlü
fakat veri-temsiline bağımlı bir yapı ve bunun şeffaf dış stres testi olarak
sunulmalıdır.

## Hazırlık kararı

Deneysel paket tamamlanmıştır. Bulgular Q2 ve uygun kapsamlı bir Q1 yöntem/uygulama
dergisi için dürüst bir çekirdek oluşturur; ancak dış verilerde basit baseline
üstünlüğü nedeniyle “genel olarak üstün sınıflandırıcı” iddiası uygun değildir.
Makale yazımında ana katkı performans rekoru değil; çift-eksenli uzman fusion,
leakage-kontrollü değerlendirme, yüksek headline sonuçların protokol
duyarlılığı ve mimarinin dış veri-temsili sınırlarının birlikte gösterilmesidir.

