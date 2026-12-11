# Dış Veri Kümeleri Final Deney Paketi

## Protokol

Bütün öğrenilen preprocessing, özellik seçimi, hiperparametre seçimi ve TD-HiTAF OOF füzyonu outer-training içinde yürütüldü. Karar eşiği 0,5 olarak sabit tutuldu. TD-HiTAF mimarisi veya dış sonuçlara göre özellik/seed seçimi değiştirilmedi.

## preti_full

| Model | Accuracy | Balanced accuracy | ROC-AUC | Macro-F1 | Sensitivity | Specificity | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Descriptor-only | 0.960 ± 0.006 | 0.944 ± 0.031 | 0.988 ± 0.004 | 0.848 | 0.925 | 0.962 | 0.034 | 0.085 |
| Random Forest | 0.972 ± 0.006 | 0.867 ± 0.029 | 0.987 ± 0.004 | 0.863 | 0.750 | 0.984 | 0.021 | 0.019 |
| Logistic Regression | 0.964 ± 0.006 | 0.938 ± 0.046 | 0.984 ± 0.019 | 0.856 | 0.908 | 0.967 | 0.031 | 0.055 |
| XGBoost | 0.970 ± 0.006 | 0.835 ± 0.026 | 0.983 ± 0.004 | 0.847 | 0.683 | 0.986 | 0.024 | 0.025 |
| TD-HiTAF | 0.960 ± 0.006 | 0.920 ± 0.036 | 0.983 ± 0.007 | 0.840 | 0.875 | 0.965 | 0.032 | 0.061 |
| Task-only | 0.953 ± 0.006 | 0.936 ± 0.034 | 0.983 ± 0.004 | 0.827 | 0.917 | 0.955 | 0.041 | 0.079 |
| Yalnız yaş lojistik | 0.839 ± 0.002 | 0.915 ± 0.001 | 0.972 ± 0.001 | 0.654 | 1.000 | 0.830 | 0.100 | 0.201 |
| SVM-RBF | 0.958 ± 0.005 | 0.730 ± 0.039 | 0.969 ± 0.024 | 0.762 | 0.475 | 0.985 | 0.029 | 0.029 |

## preti_age82plus

| Model | Accuracy | Balanced accuracy | ROC-AUC | Macro-F1 | Sensitivity | Specificity | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.823 ± 0.052 | 0.828 ± 0.053 | 0.924 ± 0.021 | 0.823 | 0.892 | 0.764 | 0.118 | 0.175 |
| Descriptor-only | 0.808 ± 0.044 | 0.812 ± 0.041 | 0.915 ± 0.024 | 0.807 | 0.867 | 0.757 | 0.152 | 0.171 |
| Random Forest | 0.808 ± 0.044 | 0.807 ± 0.045 | 0.910 ± 0.019 | 0.806 | 0.800 | 0.814 | 0.118 | 0.128 |
| TD-HiTAF | 0.815 ± 0.044 | 0.818 ± 0.046 | 0.893 ± 0.033 | 0.815 | 0.858 | 0.779 | 0.146 | 0.182 |
| XGBoost | 0.785 ± 0.055 | 0.783 ± 0.054 | 0.890 ± 0.027 | 0.783 | 0.767 | 0.800 | 0.146 | 0.183 |
| Task-only | 0.800 ± 0.040 | 0.801 ± 0.041 | 0.889 ± 0.035 | 0.799 | 0.808 | 0.793 | 0.168 | 0.185 |
| SVM-RBF | 0.777 ± 0.060 | 0.780 ± 0.063 | 0.850 ± 0.041 | 0.776 | 0.817 | 0.743 | 0.158 | 0.176 |
| Yalnız yaş lojistik | 0.692 ± 0.000 | 0.685 ± 0.000 | 0.562 ± 0.037 | 0.685 | 0.583 | 0.786 | 0.246 | 0.186 |

## inputlog_complete

| Model | Accuracy | Balanced accuracy | ROC-AUC | Macro-F1 | Sensitivity | Specificity | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.886 ± 0.017 | 0.887 ± 0.016 | 0.946 ± 0.013 | 0.886 | 0.921 | 0.853 | 0.106 | 0.160 |
| Random Forest | 0.828 ± 0.033 | 0.827 ± 0.033 | 0.909 ± 0.016 | 0.827 | 0.814 | 0.840 | 0.126 | 0.149 |
| XGBoost | 0.776 ± 0.041 | 0.774 ± 0.041 | 0.897 ± 0.020 | 0.774 | 0.721 | 0.827 | 0.148 | 0.167 |
| Descriptor-only | 0.855 ± 0.042 | 0.856 ± 0.043 | 0.893 ± 0.025 | 0.855 | 0.893 | 0.820 | 0.152 | 0.201 |
| SVM-RBF | 0.831 ± 0.060 | 0.830 ± 0.062 | 0.873 ± 0.029 | 0.829 | 0.807 | 0.853 | 0.134 | 0.170 |
| TD-HiTAF | 0.824 ± 0.050 | 0.826 ± 0.050 | 0.868 ± 0.031 | 0.824 | 0.871 | 0.780 | 0.155 | 0.189 |
| Task-only | 0.814 ± 0.044 | 0.815 ± 0.043 | 0.863 ± 0.029 | 0.814 | 0.850 | 0.780 | 0.179 | 0.203 |

## preti_age_matched_1to1

| Model | Accuracy | Balanced accuracy | ROC-AUC | Macro-F1 | Sensitivity | Specificity | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.838 ± 0.036 | 0.838 ± 0.036 | 0.928 ± 0.022 | 0.836 | 0.917 | 0.758 | 0.115 | 0.153 |
| Random Forest | 0.833 ± 0.052 | 0.833 ± 0.052 | 0.924 ± 0.043 | 0.832 | 0.875 | 0.792 | 0.109 | 0.130 |
| TD-HiTAF | 0.829 ± 0.050 | 0.829 ± 0.050 | 0.915 ± 0.029 | 0.828 | 0.867 | 0.792 | 0.137 | 0.215 |
| Descriptor-only | 0.817 ± 0.035 | 0.817 ± 0.035 | 0.912 ± 0.025 | 0.815 | 0.867 | 0.767 | 0.159 | 0.195 |
| Task-only | 0.850 ± 0.060 | 0.850 ± 0.060 | 0.911 ± 0.046 | 0.849 | 0.875 | 0.825 | 0.155 | 0.211 |
| XGBoost | 0.812 ± 0.040 | 0.812 ± 0.040 | 0.898 ± 0.031 | 0.811 | 0.867 | 0.758 | 0.136 | 0.173 |
| SVM-RBF | 0.804 ± 0.059 | 0.804 ± 0.059 | 0.868 ± 0.053 | 0.803 | 0.867 | 0.742 | 0.142 | 0.179 |
| Yalnız yaş lojistik | 0.667 ± 0.000 | 0.667 ± 0.000 | 0.539 ± 0.022 | 0.664 | 0.583 | 0.750 | 0.250 | 0.156 |

## Katılımcı-düzeyi eşleştirilmiş karşılaştırmalar

| Veri | Karşılaştırıcı | ΔAUC TD−model | %95 bootstrap | Holm p | ΔAccuracy | McNemar Holm p |
|---|---|---:|---:|---:|---:|---:|
| preti_full | Logistic Regression | -0.0004 | [-0.0056, +0.0048] | 1.0000 | -0.0045 | 1.0000 |
| preti_full | SVM-RBF | +0.0075 | [-0.0048, +0.0242] | 1.0000 | +0.0000 | 1.0000 |
| preti_full | Random Forest | +0.0020 | [-0.0020, +0.0067] | 1.0000 | -0.0135 | 1.0000 |
| preti_full | XGBoost | +0.0036 | [-0.0032, +0.0119] | 1.0000 | -0.0135 | 1.0000 |
| preti_full | Task-only | +0.0028 | [-0.0032, +0.0111] | 1.0000 | +0.0045 | 1.0000 |
| preti_full | Descriptor-only | -0.0008 | [-0.0048, +0.0024] | 1.0000 | +0.0000 | 1.0000 |
| preti_age82plus | Logistic Regression | +0.0000 | [-0.0595, +0.0536] | 1.0000 | -0.0385 | 1.0000 |
| preti_age82plus | SVM-RBF | +0.0655 | [-0.0298, +0.1845] | 1.0000 | +0.0000 | 1.0000 |
| preti_age82plus | Random Forest | +0.0179 | [-0.0000, +0.0655] | 1.0000 | -0.0385 | 1.0000 |
| preti_age82plus | XGBoost | +0.0238 | [-0.0357, +0.0952] | 1.0000 | -0.0385 | 1.0000 |
| preti_age82plus | Task-only | +0.0119 | [-0.0476, +0.0893] | 1.0000 | -0.0385 | 1.0000 |
| preti_age82plus | Descriptor-only | -0.0179 | [-0.0774, +0.0238] | 1.0000 | -0.0769 | 1.0000 |
| inputlog_complete | Logistic Regression | -0.0714 | [-0.1810, +0.0000] | 0.0354 | -0.0345 | 1.0000 |
| inputlog_complete | SVM-RBF | +0.0190 | [+0.0000, +0.0714] | 1.0000 | +0.0000 | 1.0000 |
| inputlog_complete | Random Forest | -0.0333 | [-0.1143, +0.0143] | 1.0000 | +0.0000 | 1.0000 |
| inputlog_complete | XGBoost | -0.0238 | [-0.1143, +0.0429] | 1.0000 | +0.0690 | 1.0000 |
| inputlog_complete | Task-only | +0.0000 | [-0.0952, +0.0810] | 1.0000 | +0.0345 | 1.0000 |
| inputlog_complete | Descriptor-only | -0.0143 | [-0.1000, +0.0429] | 1.0000 | -0.0345 | 1.0000 |

## Inputlog nested LOOCV duyarlılığı

| Model | Accuracy | Balanced accuracy | ROC-AUC | Macro-F1 | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.897 | 0.898 | 0.943 | 0.897 | 0.929 | 0.867 |
| XGBoost | 0.759 | 0.755 | 0.895 | 0.754 | 0.643 | 0.867 |
| Random Forest | 0.828 | 0.829 | 0.871 | 0.828 | 0.857 | 0.800 |
| SVM-RBF | 0.828 | 0.826 | 0.857 | 0.827 | 0.786 | 0.867 |
| TD-HiTAF | 0.828 | 0.831 | 0.829 | 0.827 | 0.929 | 0.733 |

## Yaş eşleştirme denetimi

Preti 1:1 optimal eşleştirmede her tekrarda 12 demans ve 12 kontrol kullanıldı. Ortalama sıralı çift mutlak yaş farkı 2.33 yıl, en büyük farkların ortalaması 6.00 yıldır.

## Yorum sınırları

Preti etiketi genel demanstır ve hasta sayısı 12'dir. Yaş eşleştirme gözlenen yaş dağılımını dengeler; ölçülmeyen kohort/merkez farklarını ortadan kaldırmaz. Inputlog kalem el yazısı değil klavye yazma sürecidir ve pozitif sınıf MCI+AD birleşimidir. Tekrarlı CV aralıkları bağımsız popülasyon güven aralığı değildir.

Toplam çalışma süresi: 83.6 dakika.

## Sonuçların bilimsel yorumu

### Preti tam kohort

TD-HiTAF 0,983 ROC-AUC üretmiş olsa da en yüksek AUC descriptor-only
varyantında (0,988), en yüksek accuracy ise Random Forest'ta (0,972) elde
edilmiştir. Yalnız yaş kullanan lojistik modelin 0,972 AUC üretmesi, tam
kohorttaki çok yüksek ayrımın önemli ölçüde yaş/kohort yapısıyla
karışabileceğini doğrudan göstermektedir. Bu nedenle tam-kohort 0,960 accuracy
sonucu modelin hastalığa özgü dış genellenebilirlik kanıtı olarak kullanılamaz.

### Yaş kontrollü Preti analizleri

Yaş 82 ve üzeri alt grupta yalnız-yaş AUC'si 0,562'ye düşerken en güçlü model
lojistik regresyon olmuştur (accuracy 0,823; AUC 0,924). TD-HiTAF 0,815
accuracy ve 0,893 AUC elde etmiş, lojistik regresyonu geçmemiştir. On farklı
1:1 yaş eşleştirmesinde de lojistik regresyon 0,928 AUC ile TD-HiTAF'ın 0,915
AUC değerinin üzerinde kalmıştır. Eşleştirme sonrasında yalnız-yaş AUC'sinin
0,539 olması, gözlenen yaş değişkeninin büyük ölçüde dengelendiğini destekler.

### Inputlog

Inputlog'da en güçlü yöntem lojistik regresyondur: tekrarlı 5-fold analizde
accuracy 0,886 ve AUC 0,946; nested LOOCV'de accuracy 0,897 ve AUC 0,943'tür.
TD-HiTAF aynı analizlerde sırasıyla 0,824/0,868 ve 0,828/0,829 elde etmiştir.
Katılımcı-ortalama paired analizde TD-HiTAF'ın lojistik regresyona göre AUC
farkı −0,0714 olmuş ve Holm-düzeltilmiş permutation p=0,0354 bulunmuştur.
Dolayısıyla farklı modalitede TD-HiTAF üstünlüğü değil, düzenlileştirilmiş basit
bir doğrusal modelin üstünlüğü desteklenmiştir.

### Dış veri ablasyonları

Task-only ve descriptor-only varyantları hiçbir dış veri analizinde TD-HiTAF'a
karşı tutarlı ve anlamlı bir dezavantaj göstermemiştir. Tam Preti'de
descriptor-only AUC daha yüksek; yaş-eşleştirilmiş Preti'de task-only accuracy
daha yüksek; Inputlog'da descriptor-only hem accuracy hem AUC bakımından daha
yüksektir. Bu bulgu, iki dallı füzyon katkısının DARWIN'de güçlü olmasına
karşın dış veri şemalarına genellenmediğini gösterir.

## Çıkarım kararı

- DARWIN'deki ana leakage-kontrollü sonuç geçerlidir ve değiştirilmemiştir.
- Dış deneyler mimarinin uygulanabilir olduğunu, fakat basit baseline'lara
  karşı genel bir performans üstünlüğü sağlamadığını göstermiştir.
- Makalede “üç veri kümesinde üstün model” veya “external validation” iddiası
  kullanılmamalıdır.
- Savunulabilir anlatı; DARWIN'deki güçlü görev–descriptor füzyonu, dış
  kohortlarda ortaya çıkan veri-temsili bağımlılığı ve küçük klinik yazma
  verilerinde basit modellerin rekabetçiliğidir.

## Çıktı bütünlüğü

- Ana tekrarlı analizlerde 23.790 katılımcı-model outer-test tahmini üretildi.
- 1.550 model-fold kaydı üretildi.
- Inputlog LOOCV'de 29 katılımcı × 5 model = 145 held-out tahmin üretildi.
- Anahtar tekrarları, eksik skor veya beklenmeyen katılımcı kaybı yoktur.
- Üç sabit dış analizde TD-HiTAF'ın accuracy, balanced accuracy, ROC-AUC ve
  PR-AUC değerleri önceki kilitli dış koşuyla birebir aynıdır.
