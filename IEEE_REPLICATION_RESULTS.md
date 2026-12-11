# IEEE Access 2024 Replikasyon Sonuçları

## Hedef çalışma

Mitra ve Rehman, *ML-Powered Handwriting Analysis for Early Detection of Alzheimer's Disease*, IEEE Access 2024, DOI: [10.1109/ACCESS.2024.3401104](https://doi.org/10.1109/ACCESS.2024.3401104).

Makale RF+ExtraTrees stacking için %97,14 accuracy, %95 sensitivity, %100 specificity ve 0,975 AUC bildirmiştir. Raporlanan preprocessing, RFE ve model seçim sırası tüm kohort üzerinde yürütüldüğünden makale-benzeri replikasyon bilimsel ana sonuç değil, protokol duyarlılığı deneyidir. Split seed ve bütün hiperparametreler makalede açık verilmediği için çalışma doğrulanabilir en yakın eşdeğerdir.

## Uygulanan eşdeğer yöntem

- IQR dış değerlerini özellik modu ile değiştirme.
- Z-score standardizasyon.
- Mutlak Pearson korelasyon eşiği 0,75; 450 özellikten tam 337 özellik.
- Random Forest RFE: 250 özellik.
- ExtraTrees RFE: 200 özellik.
- Beş katlı OOF RF/ExtraTrees olasılıkları ve Logistic Regression meta-model.

## Sonuçlar

| Protokol | Accuracy | ROC-AUC | Açıklama |
|---|---:|---:|---|
| Makale-benzeri, seed 42 | 0,771 | 0,899 | 8/35 hata |
| Makale-benzeri, 100 seed ortalaması | 0,867 ± 0,053 | — | Min–maks 0,714–0,971 |
| Makale-benzeri, seed 11 | **0,9714** | 0,9967 | 1/35 hata; %94,44 sensitivity, %100 specificity |
| Makale-benzeri, seed 86 | **0,9714** | 0,9935 | 1/35 hata; %94,44 sensitivity, %100 specificity |
| Leakage-kontrollü 10×5 | **0,883** | **0,964** | Fold accuracy aralığı 0,800–1,000 |

Yüz splitin yalnız ikisi %95'in üzerinde accuracy üretmiş ve ikisi de makaledeki **%97,14** değerini tam olarak yeniden oluşturmuştur. Aynı sabit yöntem farklı splitlerde %71,43'e kadar düşmüştür.

## Bilimsel yorum

1. Makaledeki %97,14 sonuç teknik olarak yeniden üretilebilmiştir; ancak belirli bir 35 kişilik test bölümüne bağlıdır.
2. Sonuç, yöntemin beklenen accuracy'si değildir: 100 split ortalaması %86,7'dir.
3. Preprocessing, korelasyon filtresi ve RFE outer-training içine alındığında 10×5 accuracy %88,3 olmuştur.
4. Corrected modelin AUC'si 0,964 ile güçlüdür, fakat projenin görev+descriptor modelinin 0,977 AUC ve %91,9 accuracy sonucunun altındadır.
5. Bu deney yazarların bilinçli seed seçtiğini kanıtlamaz. Makalede split seed ve tam değerlendirme lineage'ı raporlanmadığı için yalnız headline sonucun split duyarlılığıyla oluşabildiğini gösterir.

## Karar

Literatürdeki %97,14 accuracy, aynı mimarinin leakage-kontrollü ve tekrarlı ortalama performansı olarak doğrulanmamıştır. Projenin ana performans adayı sabit 0,5 eşikli görev+descriptor modelidir; IEEE stacking replikasyonu onun yerine seçilmemelidir.

