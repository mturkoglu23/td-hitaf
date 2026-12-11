# AŞAMA 2 — DARWIN Literatür Araştırması (2023–2026)

**İnceleme tarihi:** 11 Kasım 2026  
**Durum:** AŞAMA 2 tamamlandı. Model eğitimi yapılmadı.  
**Kapsam:** DARWIN veri kümesini doğrudan kullanan 2023–2026 çalışmaları; özellikle DOI [10.1371/journal.pone.0361117](https://doi.org/10.1371/journal.pone.0361117).  
**Makine-okunur özet:** `LITERATURE_PERFORMANCE.csv`

## 1. Yöntem ve kapsam sınırları

Bu çalışma hedefli ve yapılandırılmış bir literatür denetimidir; eksiksiz bir PRISMA sistematik derlemesi olarak sunulmamaktadır. DOI, yayın yılı, dergi/konferans, kullanılan veri temsili, örneklem, özellik seçimi, veri bölme ve çapraz doğrulama protokolü, temel performans ölçütleri, belirsizlik raporlaması, kod erişimi ve veri sızıntısı riski incelendi.

Öncelik sırası şuydu:

1. Yayıncı tam metni, PubMed/PMC ve resmî konferans sayfası.
2. Yazarın kabul edilmiş makalesi veya kurumsal açık arşiv.
3. Birincil kaynak erişilemediğinde bibliyografik kayıt ve erişilebilir özet. Bu durumda doğrulanamayan alanlar `NR` veya “doğrulanmalı” olarak işaretlendi.

Arama terimleri DARWIN, Alzheimer, handwriting, handwriting classification, feature selection, nested cross-validation, calibration, selective prediction, task reduction ve explainability kombinasyonlarını içerdi. 2022 tarihli orijinal DARWIN makalesi veri kümesinin kaynağı olarak bağlamda kullanıldı, fakat performans tablosunun 2023–2026 sınırına eklenmedi.

## 2. En önemli karşılaştırılabilirlik ayrımı

“DARWIN kullanıldı” ifadesi tek bir deneysel girdiyi göstermiyor. Çalışmalar en az üç farklı veri temsiline ayrılıyor:

| Grup | Girdi | Resmî UCI paketinden yeniden üretilebilir mi? | Doğrudan karşılaştırma |
|---|---|---:|---|
| UCI tabular | 174 katılımcı × 450 hazır sayısal özellik | Evet | Kendi içinde, aynı değerlendirme protokolüyle |
| DARWIN-RAW | x-y koordinatı, basınç, zaman, pen-up/pen-down, görüntü veya stroke dizileri | Hayır | UCI tabular sonuçlarıyla doğrudan değil |
| Genişletilmiş ham kohort | 34 görev, demografi veya yeniden çıkarılmış özellikler | Hayır | 25 görevli UCI matrisiyle doğrudan değil |

Bu nedenle %98’lik bir tabular ensemble, tek görevli ham-sinyal Transformer ve stroke-seviyeli 34 görev çalışması ortak bir liderlik tablosunda yöntem üstünlüğü kanıtlamaz.

## 3. Genel bulgular

### 3.1. En güvenilir güncel referans protokol

[Fatima ve ark. (2026)](https://pmc.ncbi.nlm.nih.gov/articles/PMC13704832/) 10 tekrar × 5 dış kat × 3 iç kat nested stratified cross-validation kullanıyor. İmputasyon, ANOVA özellik seçimi, ölçekleme, hiperparametre seçimi, isotonic calibration, eşik belirleme ve SHAP analizi dış test katından ayrılmış. Bu çalışma, mevcut UCI tabular veri için en güçlü yeniden üretilebilir referans protokoldür.

Random Forest en yüksek betimsel ROC-AUC değerini verdi: **0.938 ± 0.033**. Accuracy **0.856 ± 0.048**, macro-F1 **0.855 ± 0.049**, sensitivity **0.866 ± 0.069**, specificity **0.847 ± 0.095**. Stacking en yüksek accuracy (**0.870**) ve macro-F1 (**0.869**) değerini verdi. Friedman testi anlamlı olsa da 28 ikili Wilcoxon karşılaştırmasının hiçbiri Holm düzeltmesinden sonra anlamlı kalmadı. Bu sonuç “tek bir model evrensel olarak üstündür” iddiasını desteklemiyor.

### 3.2. Yüksek doğrulukların protokol bağımlılığı

- Mitra ve Rehman %97.14, Pannala ve ark. %100, Demircioğlu Diren tek 70/30 bölümde %96.23 ve Djeffal ve ark. %98.28 accuracy bildirdi.
- Bu değerler aynı güven düzeyinde değil. Bazılarında özellik seçiminin her değerlendirme katı içinde yeniden öğrenildiği açık değil; bazılarında tek bölüm veya yalnız beş dış kat kullanılıyor.
- “Özellik seçimi CV dışında yapıldı” yalnızca yöntem akışının bunu açıkça gösterdiği çalışmalarda güçlü bir risk olarak raporlandı. Açık olmayan çalışmalarda **kanıtlanmış sızıntı** denmedi; **raporlanmamış/doğrulanmalı** denildi.
- Fatima ve ark.’nın daha düşük accuracy’si, daha zayıf bir modelden çok daha sıkı bir değerlendirme protokolünün sonucu olarak okunmalıdır.

### 3.3. Görev azaltma ve özellik kararlılığı

- Fatima ve ark.’nın tam nested yedi-görev seçimi AUC **0.916 ± 0.037**, tüm 25 görev ise **0.956 ± 0.030** verdi. Ortalama görev-altkümesi Jaccard benzerliği yalnız **0.195** idi. Aynı kohortta bulunan yedi görevlik setin AUC’si yüksek görünse de dış katlarda kararlı biçimde yeniden seçilemedi.
- Diagnostics 2026 çalışması ham veriden görev başına 48 özellik çıkarıp 25 görevi 14’e düşürdü. Ancak 14 görev, 174 örneğin tümünde incelenen 924 yapılandırmanın görev sıklıkları kullanılarak seçildi. Bu nedenle 14 görevli sonucun görev-seçimi açısından tam nested olmadığı ve iyimser olabileceği değerlendirilmiştir.
- Sonuç: “az görevle benzer doğruluk” henüz bağımsız bir kohortta doğrulanmış bir bulgu değildir. Görev maliyeti önemli bir araştırma konusu olmaya devam ediyor, fakat yalnız aynı DARWIN kohortunda yeni bir görev altkümesi bulmak özgün katkı sayılmamalıdır.

### 3.4. Açıklanabilirlik ve güvenilirlik

- Moreira ve ark. LIME/SHAP/EBM ile açıklanabilirliği ve KFFS ile boyut azaltmayı inceledi.
- Demircioğlu Diren SHAP-SVM kombinasyonunu kullandı.
- Fatima ve ark. SHAP’ı yalnız held-out katılımcılarda hesapladı ve tüm 450 özellikli duyarlılık analizi yaptı. Özellik sıralamasının ANOVA önseçimine bağlı olduğunu gösterdi.
- 2026 Information çalışması calibration, selective prediction, robustness ve decision-curve analysis bileşenlerini aynı çerçevede birleştirdi.
- 2026 Kore çalışması tekrarlı 5×5 CV, dört calibration yöntemi ve Mondrian conformal prediction kullandı; bu çalışma ana performans tablosuna eklenmedi çünkü DARWIN-Q1 çekirdek karşılaştırmasına göre ikincil bir yerel dergi kaynağıdır.

Bu tablo, “SHAP eklemek”, “kalibrasyon yapmak” veya “belirsiz örneklerde çekimser kalmak” fikirlerinin tek başına artık özgün araştırma katkısı olmadığını gösteriyor.

## 4. Hedef makalenin ayrıntılı değerlendirmesi

### 4.1. Kimlik

- **Başlık:** Handwriting-based Alzheimer's disease classification on the DARWIN dataset: Repeated nested validation, task-level reduction, and cross-validated explainability
- **Yazarlar:** Tehreem Fatima, Tahira Anwar Lashari, Momina Moetesum, Sana Anwar Lashari
- **Dergi / yıl:** PLOS ONE, 2026
- **DOI:** [10.1371/journal.pone.0361117](https://doi.org/10.1371/journal.pone.0361117)
- **Veri:** Resmî UCI DARWIN; 174 katılımcı, 89 AD, 85 sağlıklı kontrol, 450 predictor
- **Kod:** Makalenin S1 Code arşivinde veri denetimi, sabit yapılandırma, fold tahminleri, makine-okunur sonuç tabloları ve şekil üretim akışı bulunuyor.

### 4.2. Araştırma sorusu ve katkı

Makale yeni bir sınıflandırıcı önermek yerine küçük ve yüksek boyutlu DARWIN verisinde dürüst performans tahmini, eğitimden türetilmiş işletim eşiği, görev azaltmanın iyimserlik riski, fold-wise SHAP ve özellik-seçimi duyarlılığını bütünleştiriyor. Katkı algoritmik yenilik değil, **sızıntı kontrollü ve denetlenebilir değerlendirme çerçevesidir**.

### 4.3. Deney protokolü

- Sekiz sınıflandırıcı: Logistic Regression, SVM-RBF, KNN, Gaussian Naive Bayes, Random Forest, MLP, XGBoost ve Stacking.
- Her dış eğitim bölümünde median imputation, ANOVA SelectKBest (`k ∈ {30, 60, 90}`), z-score scaling ve model hiperparametreleri iç CV’de seçiliyor.
- Beş dış ve üç iç katlı stratified nested CV, seed 42–51 ile on kez tekrarlanıyor; model başına 50 held-out ölçüm üretiliyor.
- Isotonic calibration yalnız dış eğitim bölümünde üç katlı olarak uygulanıyor.
- Birincil sınıflandırma eşiği önceden 0.50 olarak belirleniyor.
- İkincil Random Forest eşiği yalnız dış eğitim OOF olasılıklarından, en az %80 specificity altında en yüksek sensitivity hedefiyle seçiliyor; dış test etiketleri eşik seçiminde kullanılmıyor.
- SHAP yalnız dış test katılımcıları için hesaplanıyor. Tüm 450 özellikli ek analiz, ANOVA önseçiminin sıralamaya etkisini ölçüyor.

### 4.4. Temel sonuçlar

| Model | ROC-AUC | Accuracy | Macro-F1 | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.938 ± 0.033 | 0.856 ± 0.048 | 0.855 ± 0.049 | 0.866 ± 0.069 | 0.847 ± 0.095 |
| Stacking | 0.930 ± 0.043 | 0.870 ± 0.048 | 0.869 ± 0.048 | 0.885 ± 0.065 | 0.854 ± 0.082 |
| XGBoost | 0.923 ± 0.039 | 0.841 ± 0.057 | 0.840 ± 0.058 | 0.853 ± 0.061 | 0.828 ± 0.098 |
| Gaussian NB | 0.918 ± 0.041 | 0.865 ± 0.050 | 0.864 ± 0.051 | 0.886 ± 0.060 | 0.844 ± 0.088 |
| SVM-RBF | 0.913 ± 0.045 | 0.846 ± 0.050 | 0.845 ± 0.050 | 0.859 ± 0.078 | 0.833 ± 0.083 |
| Logistic Regression | 0.902 ± 0.041 | 0.827 ± 0.059 | 0.826 ± 0.059 | 0.822 ± 0.096 | 0.833 ± 0.086 |

Random Forest için AUC yanında verilen `[0.868, 0.992]` aralığı bir güven aralığı değil, 50 dış katın %2.5–%97.5 yüzdelik zarfıdır. Makale bunu doğru biçimde açıkça belirtiyor.

Eğitimden türetilen Random Forest eşiklerinin medyanı 0.461 idi; held-out sensitivity **0.869 ± 0.070**, specificity **0.831 ± 0.113** oldu. Eşikler katlar arasında değiştiği için klinik cutoff olarak sunulmuyor.

### 4.5. Güçlü yönler

1. Özellik seçimi, ölçekleme, hiperparametre seçimi, calibration ve eşik seçimi dış testten ayrılmıştır.
2. Tek bir bölmeye dayalı iyimser sonucu azaltmak için tekrarlı nested CV kullanılmıştır.
3. Çoklu model karşılaştırmasında omnibus test ve Holm düzeltmesi uygulanmıştır.
4. Görev azaltmada aynı-kohort sonucu ile tam nested sonucu ayrı raporlanmıştır.
5. SHAP, held-out örneklerde ve alternatif tüm-özellik analiziyle yapılmıştır.
6. Kod, fold tahminleri ve sabit yapılandırma erişilebilirdir.

### 4.6. Sınırlılıklar ve hakemlik kararı

**Doğrulanmış kritik protokol hatası bulunmadı.** Nihai sürüm, veri sızıntısına yol açabilecek temel işlemleri dış eğitim katına sınırlandırıyor.

**Başlıca bilimsel sınırlılıklar:**

- Tek, küçük ve geriye dönük kohort; dış doğrulama yok.
- Resmî dosyada yaş, eğitim, cinsiyet/gender ve klinik evre yok; demografik confounding değerlendirilemiyor.
- Etiketler yalnız AD ve sağlıklı kontrol. MCI, ayırıcı tanı ve hastalık evresi yok.
- Aynı 174 kişi tekrarlı CV’de yeniden kullanılıyor; tekrarlar yeni bağımsız katılımcılar üretmiyor.
- `total_time = air_time + paper_time` tam doğrusal ilişkisi ve başka yüksek korelasyonlar var; tekil SHAP sıraları kararsız olabilir.
- Görev altkümeleri kararsız. Sabit yedi görev yalnız yeni bir kohort için hipotezdir.
- AUC yüzdelik zarfları güven aralığı değildir. Katlar da tamamen bağımsız gözlemler değildir.

**Q1 araştırma planına etkisi:** Bu makalenin nihai sürümü tekrarlı nested değerlendirme, görev kararlılığı, training-only threshold, calibration ve fold-wise SHAP boşluklarını büyük ölçüde doldurmuştur. Aynı katkıları yalnız farklı bir sınıflandırıcıyla tekrar etmek yayın özgünlüğü sağlamaz.

## 5. Çalışma bazında yöntem denetimi

### 5.1. Daha güvenilir / açık ayrım

| Çalışma | Değerlendirme durumu | Özellik seçimi ve leakage yorumu |
|---|---|---|
| Fatima et al., 2026 | 10× tekrarlı nested CV | Tüm işlemler eğitim katlarında; referans protokol |
| Djeffal et al., 2026 | 5 dış kat + iç OOF meta-tahmin | Dış test izole; CNN dış-eğitimin tamamında öğrenildiği için iç meta-tahminler tam pipeline açısından bütünüyle OOF değil |
| Azzali et al., 2024 | Ayrı train/validation/test fold rolleri, 30 run | Test seçime katılmıyor; görev bazlı ve farklı ham veri temsili |
| Gong et al., 2025 | Sabit %20 test + %80 içinde 4-fold | Preprocessing/augmentation’ın training-only uygulanması açık değil; doğrulanmalı |

### 5.2. Yüksek iyimserlik riski veya eksik raporlama

| Çalışma | Kanıt | Sonuç |
|---|---|---|
| Demircioğlu Diren, 2025 | Normalizasyon ve özellik seçimi “analize hazır veri” üzerinde, model bölünmesinden önce anlatılıyor | Özellik-seçimi sızıntısı için ciddi risk; %96.23 tek bölüm sonucu nested baseline değildir |
| Diagnostics, 2026 | 14 görev, 174×1200 matris üzerindeki 924 yapılandırmanın tam-kohort görev sıklıklarından seçiliyor | Görev azaltma performansı aynı-kohort seçim yanlılığı içerir |
| Pannala et al., 2025 | ANOVA/RFECV ve repeated/Monte Carlo CV belirtiliyor, fakat işlem sırası açık değil | %100 doğruluk bağımsız yeniden üretim gerektirir; kanıtlanmış sızıntı denemez |
| Mitra & Rehman, 2024 | Repeated k-fold ve Monte Carlo CV var; top-k ANOVA/RFE seçiminin her dış kat içinde yenilenmesi erişilebilir açıklamada gösterilmiyor | %97.14 sonuç, nested yeniden üretim yapılmadan doğrudan kıyaslanmamalı |
| Moreira et al., 2024 | 80/20 ve 10 partition; KFFS “preprocessing” olarak anlatılıyor | Testten bağımsız FS/tuning akışı açık değil; sonuç split duyarlıdır |

## 6. 2023–2026 araştırma boşluğu değerlendirmesi

### 6.1. Büyük ölçüde çalışılmış konular

- Klasik ML ve ensemble karşılaştırmaları.
- ANOVA, RFE/RFECV, SHAP, L1, mutual information ve metaheuristic özellik seçimi.
- SHAP/LIME/EBM ile açıklanabilirlik.
- Az görevli protokol ve görev sıklığı analizi.
- Calibration, selective prediction, conformal prediction ve decision-curve analysis.
- 1D CNN, 2D görüntü CNN’i, Transformer, stacking ve hibrit meta-sınıflandırıcı.

### 6.2. Gerçek ve savunulabilir boşluklar

Bu aşamada yöntem önerilmemektedir; yalnız literatürden çıkan boşluklar listelenmiştir:

1. Önceden belirlenmiş görev setinin bağımsız, prospektif ve çok-merkezli doğrulanması.
2. Yaş, eğitim, cinsiyet, cihaz ve merkez etkilerinin ayarlanabildiği veri.
3. AD–MCI–diğer demanslar arasında ayırıcı tanı; yalnız AD–sağlıklı ayrımı değil.
4. UCI tabular özellikleri ile ham sinyal modelleri arasında ortak, yayınlanmış ve yeniden üretilebilir veri erişimi.
5. Katılımcı-dışı cihaz/merkez dağılım kaymasında calibration ve selective prediction doğrulaması.
6. Görev maliyeti ile performansın yalnız aynı kohortta değil, bağımsız testte ölçülmesi.

## 7. AŞAMA 3 için önerilen güçlü baseline adayları

Bu bölüm yalnız öneridir; eğitim yapılmadı.

### Birincil baseline seti

1. **Logistic Regression:** Yüksek boyutlu küçük veri için yorumlanabilir doğrusal referans.
2. **SVM-RBF:** Güncel çalışmalarda güçlü ve küçük örneklemde uygun karşılaştırıcı.
3. **Random Forest:** Fatima et al. protokolünde en yüksek betimsel AUC.
4. **XGBoost:** Güçlü nonlinear tabular baseline ve literatürle doğrudan kıyaslanabilir.

### İkincil / isteğe bağlı set

- **Gaussian Naive Bayes:** Şaşırtıcı biçimde güçlü, düşük karmaşıklıklı kontrol modeli.
- **LightGBM:** XGBoost’a tamamlayıcı boosting baseline; küçük örneklemde güçlü regularization gerekir.
- **Stacking:** Ancak tüm base learner tahminleri iç OOF olmalı ve nihai meta-model dış testten tamamen ayrılmalıdır.

### Önerilen ortak deney protokolü

- 10 tekrar × 5 dış kat, 3 iç kat stratified nested CV.
- Participant ID girdi olarak kullanılmamalı.
- İmputasyon, scaling, feature selection, hyperparameter tuning, calibration ve threshold seçimi yalnız eğitim katında yapılmalı.
- Birincil metric ROC-AUC; ayrıca accuracy, balanced accuracy, precision, recall/sensitivity, specificity, macro-F1, PR-AUC ve uygun belirsizlik aralıkları.
- Aynı dış split’ler bütün modeller için sabit tutulmalı.
- Fold düzeyi ve participant düzeyi OOF tahminleri kaydedilmeli.
- Model karşılaştırmalarında çoklu test düzeltmesi yapılmalı.
- Görev azaltma yapılacaksa görev seçimi de iç döngüye alınmalı; sabit görev seti ancak bağımsız dış kohortta doğrulanmalı.

## 8. Sonuç

DARWIN’ın UCI tabular sürümü sınıflandırma metodolojisi araştırması için kullanılabilir, ancak klinik erken tanı iddiası için yeterli değildir. En savunulabilir güncel referans, leakage-kontrollü tekrarlı nested CV ile yaklaşık **0.94 ROC-AUC** ve **0.86–0.87 accuracy** düzeyidir. %96–100 accuracy bildiren sonuçlar, protokol eşitliği sağlanmadan üstün performans kanıtı sayılmamalıdır.

AŞAMA 2 burada sona ermiştir. Baseline eğitimi, özgün yöntem tasarımı veya ablasyon başlatılmamıştır.

## 9. Birincil kaynaklar

- UCI DARWIN: <https://archive.ics.uci.edu/dataset/732/darwin>
- Fatima et al., 2026: <https://pmc.ncbi.nlm.nih.gov/articles/PMC13704832/>
- Moreira et al., 2024: <https://www.scitepress.org/Link.aspx?doi=10.5220%2F0013017400003886>
- Azzali et al., 2024: <https://doi.org/10.1016/j.swevo.2024.101571>
- Mitra & Rehman, 2024: <https://doi.org/10.1109/ACCESS.2024.3401104>
- Erdogmus & Kabakus, 2023: <https://doi.org/10.1016/j.engappai.2023.106254>
- Gong et al., 2025: <https://pubmed.ncbi.nlm.nih.gov/40601463/>
- Demircioğlu Diren, 2025: <https://journals.sagepub.com/doi/10.1177/15333175251374913>
- Pannala et al., 2025: <https://journalajrcos.com/index.php/AJRCOS/article/view/683>
- Nardone et al., 2025: <https://pubmed.ncbi.nlm.nih.gov/40158458/>
- Diagnostics 2026 feature/task study: <https://pmc.ncbi.nlm.nih.gov/articles/PMC12984548/>
- Reliability-aware study, 2026: <https://www.mdpi.com/2078-2489/17/9/876>
- Hybrid meta-classifier, 2026: <https://www.mdpi.com/2076-3417/16/18/9277>
