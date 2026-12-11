# Üç Veri Kümesinde Sonuç–Literatür Karşılaştırması

**Tarama ve karşılaştırma tarihi:** 13 Kasım 2026  
**İncelenen veri kümeleri:** UCI DARWIN, Preti–Bolognini 2026 ve Meulemans–Inputlog 2022

## 1. Karşılaştırma ilkesi

Bu raporda yalnızca aynı sayıların yan yana konulması yeterli kabul edilmemiştir. Sonuçlar üç düzeyde ayrılmıştır:

1. **Doğrudan karşılaştırılabilir:** Aynı veri kümesi, aynı hedef ve benzer değerlendirme birimi.
2. **Koşullu karşılaştırılabilir:** Aynı veri kümesi kullanılmış olsa da veri temsili, sınıf hedefi veya doğrulama protokolü farklıdır.
3. **Doğrudan karşılaştırılamaz:** Benzer el yazısı/yazma verisi kullanılmış fakat kohort veya görevler farklıdır.

`NR`, ilgili çalışmada metriğin raporlanmadığını gösterir. Bizim ana sonuçlarımız, sabit 0,5 karar eşiğiyle 10 tekrar × 5-fold outer değerlendirme ve her outer-training kümesi içinde 3-fold OOF uzman üretimi kullanılarak elde edilmiştir. Dış veri sonuçlarına bakılarak görev, özellik, seed, eşik veya model seçilmemiştir.

## 2. UCI DARWIN: doğrudan literatür karşılaştırması

DARWIN, üç veri kümesi içinde karşılaştırılabilir sınıflandırma literatürü en geniş olan veri kümesidir. Aşağıdaki çalışmaların tümü aynı 174 katılımcılı kohorta dayanır; buna rağmen ham sinyal/450 hazır özellik kullanımı ve değerlendirme protokolleri farklıdır.

| Çalışma | Temsil / model | Değerlendirme protokolü | Accuracy | ROC-AUC | F1 | Sens. | Spec. | Protokol yorumu |
|---|---|---|---:|---:|---:|---:|---:|---|
| CNN, EAAI 2023, [DOI](https://doi.org/10.1016/j.engappai.2023.106254) | 450 özelliğin 2B dönüşümü + CNN | Erişilebilir kaynaklardan bağımsız olarak tam doğrulanamadı | 0,904 | NR | NR | NR | NR | Başlık sonucu; değerlendirme izolasyonu denetlenemedi |
| EXPLAINS 2024, [DOI](https://doi.org/10.5220/0013017400003886) | KFFS–FCBF + EBM | 10 farklı %80/%20 bölüm | 0,890 ± 0,050 | NR | 0,900 | 0,920 | NR | Özellik seçiminin her test bölümünden tamamen izole edildiği açık değil |
| Vectorial GP 2024, [DOI](https://doi.org/10.1016/j.swevo.2024.101571) | Ham sinyal, yalnız Görev 18 | Beş fold’un train/validation/test rolleri; 30 koşu | 0,810 ± 0,010 | NR | NR | 0,930 | 0,670 | Farklı ham veri ve tek görev; doğrudan eşdeğer değil |
| IEEE Access 2024, [DOI](https://doi.org/10.1109/ACCESS.2024.3401104) | ANOVA/RFE + stacking | Tekrarlı bölmeler; nesting ayrıntısı belirsiz | **0,9714** | 0,975 | 0,9744 | 0,950 | 1,000 | Çok yüksek başlık değeri split ve preprocessing sırasına duyarlı |
| Hybrid Transformer, JBHI 2025, [PubMed](https://pubmed.ncbi.nlm.nih.gov/40601463/) | Ham 2B görüntü + 1B sinyal; seçili görev | Sabit %20 test; kalan kısımda 4-fold CV | 0,9091 | NR | 0,9032 | 0,8235 | NR | UCI paketinde bulunmayan ham modalite; tek görev başlık sonucu |
| SHAP–SVM 2025, [tam metin](https://pmc.ncbi.nlm.nih.gov/articles/PMC12437175/) | Meta-sezgisel seçim + SHAP + SVM | %70/%30 başlık sonucu; ayrıca shuffled 5-fold CV | 0,9623 tek split; **0,9313 CV** | NR | 0,9636 tek split | 0,963 | NR | Normalizasyon/seçimin fold dışında yapılmış olma riski yüksek |
| Voting ensemble 2025, [DOI](https://doi.org/10.9734/ajrcos/2025/v18i6683) | ANOVA/RFECV + voting | Tekrarlı k-fold ve Monte Carlo deniyor | **1,000** | NR | NR | NR | NR | Özellik seçimi lineage’ı ve kod yok; güvenilir ana referans kabul edilemez |
| Diagnostics 2026, [tam metin](https://pmc.ncbi.nlm.nih.gov/articles/PMC12984548/) | Ham sinyalden 48 özellik/görev; ensemble | 10-fold outer + 5-fold inner tuning | 0,942 | NR | NR | NR | NR | 14 görevin tüm kohorttaki 924 yapılandırmadan seçilmesi iyimserlik yaratıyor |
| Information 2026, [tam metin](https://www.mdpi.com/2078-2489/17/9/876) | Güvenilirlik/kalibrasyon odaklı ML | Repeated stratified CV | 0,878 | 0,955 ± 0,046 | 0,887 | NR | NR | Aynı kohort; bütün seçimlerin nesting’i açık değil |
| PLOS ONE 2026 RF, [tam metin](https://pmc.ncbi.nlm.nih.gov/articles/PMC13704832/) | Fold-içi ANOVA + RF | **10×5 outer + 3-fold inner tam nested CV** | 0,856 | **0,938 ± 0,033** | 0,855 macro | 0,866 | 0,847 | En güçlü leakage-kontrollü yayımlanmış referans |
| PLOS ONE 2026 stacking, [tam metin](https://pmc.ncbi.nlm.nih.gov/articles/PMC13704832/) | Fold-içi seçim + stacking | **10×5 outer + 3-fold inner tam nested CV** | 0,870 | 0,930 | 0,869 macro | 0,885 | 0,854 | En yüksek accuracy veren tam nested varyant |
| Applied Sciences 2026, [tam metin](https://www.mdpi.com/2076-3417/16/18/9277) | 1B-CNN + XGBoost/SVM/RF + AdaBoost meta-model | 5-fold outer; classifier OOF, fakat CNN tüm outer-training’de önceden öğreniliyor | **0,9828**; fold ort. 0,9773 ± 0,0127 | 0,944 ± 0,023 | 0,9832 | 0,9888 | 0,9765 | Tam pipeline için iç OOF izolasyonu eksik; kod yok |
| **Bizim TD-HiTAF-Fixed** | **25 görev + 18 descriptor RF uzmanı; elastic-net OOF füzyon** | **10×5 outer; outer-training içinde 3-fold OOF; eşik 0,5** | **0,919 ± 0,011** | **0,977 ± 0,005** | **0,919 macro** | **0,915** | **0,924** | Leakage-kontrollü; ancak model DARWIN üzerinde geliştirildiği için bağımsız dış doğrulama değildir |

### DARWIN için sayısal yorum

- Bizim modelimiz literatürdeki **%97,14–%100 başlık accuracy değerlerini geçmemektedir**. Dolayısıyla “en yüksek DARWIN accuracy” iddiası kurulamaz.
- En sağlam doğrudan referans olan PLOS ONE’ın tam nested stacking sonucuna göre accuracy artışı **+4,9 yüzde puanı**dır (0,919–0,870). PLOS ONE RF’nin en yüksek AUC sonucuna göre AUC artışı **+3,9 yüzde puanı**dır (0,977–0,938).
- IEEE Access yöntemini proje içinde benzer biçimde yeniden uyguladığımızda 100 split ortalaması 0,867, leakage-kontrollü 10×5 sonuç ise 0,883 accuracy ve 0,964 AUC olmuştur. TD-HiTAF bu düzeltilmiş sonuca göre **+3,6 yüzde puanı accuracy** ve **+0,013 AUC** sağlar. Makaledeki 0,9714 accuracy yalnız 100 splitin ikisinde görülmüştür.
- Applied Sciences sonucu accuracy bakımından bizim modelimizden 6,4 yüzde puanı yüksektir; buna karşılık bizim AUC değerimiz 0,944’e karşı 0,977’dir. Metodolojik izolasyon farklı olduğu için bu, tek başına üstünlük kanıtı değildir.
- TD-HiTAF’in savunulabilir katkısı “en yüksek tek sayı” değil; görev ve descriptor bilgisini ayrı uzmanlarla birleştirirken tekrarlı, fold-içi ve sabit eşikli değerlendirmede güçlü AUC/accuracy dengesi sağlamasıdır.

## 3. Preti–Bolognini 2026 veri kümesi

Kullandığımız açık veri sürümü [Zenodo 19498305](https://zenodo.org/records/19498305), 210 sağlıklı kontrol ve 12 demans hastası içerir. Etiket **yalnız Alzheimer değildir**; hasta grubunda Alzheimer, vasküler ve karma demans bulunur. Literatür taramasında, bu tam 222 katılımcılı açık sürüm üzerinde yayımlanmış ve accuracy/AUC raporlayan bağımsız bir sınıflandırma benchmark’ı bulunamamıştır.

| Kaynak / analiz | Aynı veri mi? | n ve hedef | Yöntem / protokol | Accuracy | Balanced acc. | ROC-AUC | Macro-F1 | Sens. | Spec. | Yorum |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Preti doktora tezi 2026, [kurumsal kayıt](https://www.boa.unimib.it/handle/10281/610677) | Büyük olasılıkla ilişkili kaynak; tam metin 2029’a kadar ambargolu | Demans–kontrol | Özet, zaman/akıcılık özelliklerinin en ayırt edici olduğunu bildiriyor | NR | NR | NR | NR | NR | NR | Erişilebilir özette doğrulanabilir sınıflandırma metriği yok |
| **Bizim TD-HiTAF, tam kohort** | **Evet** | **222; 12 demans / 210 kontrol** | 10×5 outer + training-içi OOF | **0,960 ± 0,006** | **0,920 ± 0,036** | **0,983 ± 0,007** | **0,840** | **0,875** | **0,965** | Çok yüksek accuracy yaş/kohort ayrımı ve 210:12 dengesizliğiyle karışmış olabilir; pozitif precision yalnız 0,587 |
| **Bizim TD-HiTAF, yaş ≥82 duyarlılık analizi** | **Evet; önceden tanımlı alt grup** | **26; 12 demans / 14 kontrol** | 10×5 outer + training-içi OOF | **0,815 ± 0,044** | **0,818 ± 0,046** | **0,893 ± 0,033** | **0,815** | **0,858** | **0,779** | Yaş karışması azalınca performans belirgin düşüyor; örneklem çok küçük |

### Benzer fakat aynı olmayan Preti imza kohortu

Bu çalışmalar yukarıdaki 222 kişilik graphomotor veriyle aynı benchmark olarak sunulmamalıdır.

| Çalışma | Veri / hedef | Sonuç | Neden doğrudan karşılaştırılamaz? |
|---|---|---|---|
| “Does cognitive decline influence signing?”, 2023, [DOI](https://doi.org/10.1007/s40520-023-02523-7) | 103 AD/FTD + 31 kontrol; yaklaşık beş yıl arayla imza değerlendirmesi | İmza değişimi: AD %36, FTD %44, kontrol %17 | Rater-temelli uzunlamasına imza çalışmasıdır; bizim üç görevli sayısal graphomotor kohortumuz değildir ve ML accuracy/AUC benchmark’ı sunmaz |
| Applied Sciences 2026 dış kohort sonucu, [tam metin](https://www.mdpi.com/2076-3417/16/18/9277) | Ayrı retrospektif imza kohortundan 54 AD + 31 kontrol | Accuracy 0,9176; AUC 0,940; F1 0,9136; sensitivity 0,9074; specificity 0,9355 | Katılımcılar, görevler, özellik şeması ve hedef farklıdır; bizim 222 kişilik Zenodo verisiyle aynı çalışma değildir |

### Preti için yorum

Tam kohorttaki 0,960 accuracy görünüşte literatürdeki ayrı imza kohortunun 0,918 değerinden yüksektir; fakat bu karşılaştırma bilimsel bir “geçme” sonucu değildir. Tam kohortta demans hastaları çok az ve kontrol–hasta yaş dağılımları belirgin biçimde farklıdır. Daha dürüst ana dış-kohort göstergesi, yaş-kısıtlı analizdeki **0,818 balanced accuracy ve 0,893 AUC** olarak yorumlanmalıdır; yine de n=26 nedeniyle belirsizliği yüksektir.

## 4. Meulemans–Inputlog 2022 veri kümesi

Kullandığımız [Zenodo 5942517](https://zenodo.org/records/5942517) verisi kalem el yazısı değil, iki resim betimleme görevinin **klavye vuruş süreci** verisidir. Özgün makale aynı katılımcıları incelemiş, fakat bir sınıflandırıcı benchmark’ı kurmamıştır.

| Kaynak / analiz | Aynı veri mi? | n ve hedef | Yöntem / protokol | Accuracy | Balanced acc. | ROC-AUC | Macro-F1 | Sens. | Spec. | Yorum |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Meulemans ve ark. 2022, [DOI](https://doi.org/10.3389/fpsyg.2022.872280) | **Evet** | 30; 15 kontrol / 10 MCI + 5 hafif AD | İki klavye görevi; mixed-effects grup analizleri | NR | NR | NR | NR | NR | NR | Bütün incelenen yazma süreci değişkenlerinde grup etkisi bulundu; sınıflandırma yapılmadı |
| **Bizim TD-HiTAF** | **Evet** | **29 tam kayıt; 15 kontrol / 14 MCI+AD** | Katılımcı düzeyinde 10×5 outer; training-içi OOF | **0,824 ± 0,050** | **0,826 ± 0,050** | **0,868 ± 0,031** | **0,824** | **0,871** | **0,780** | Erişilebilir aynı-veri literatüründe ilk açık sınıflandırma benchmark’ı niteliğinde; n çok küçük |

Özgün çalışma, hastalarda görev süresinin daha uzun, karakter üretim hızının daha düşük ve duraklama oranının daha yüksek olduğunu göstermiştir. Bizim sonuç, bu grup farklarını sınıflandırma problemine dönüştürmektedir. Bununla birlikte bir MCI katılımcısının eksik görev kaydı nedeniyle 29 kişi kullanılmıştır ve MCI ile AD tek pozitif sınıfta birleştirilmiştir. Bu nedenle sonuç “Alzheimer’a özgü tanı performansı” olarak yorumlanmamalıdır.

## 5. Üç veri kümesinde bizim sonuçlarımızın toplu görünümü

| Veri / analiz | Modalite ve hedef | n | Accuracy | Balanced acc. | ROC-AUC | PR-AUC | Macro-F1 | Brier | ECE | Kanıt düzeyi |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **DARWIN ana model** | Kalem görevlerinden hazır sayısal özellikler; AD–kontrol | 174 | **0,919** | **0,919** | **0,977** | **0,979** | **0,919** | **0,064** | **0,063** | En güçlü iç doğrulama; fakat geliştirme kohortu |
| **Preti tam kohort** | Tablet/smartpen graphomotor; genel demans–kontrol | 222 | **0,960** | **0,920** | **0,983** | 0,773 | 0,840 | 0,032 | 0,061 | Yaş ve aşırı sınıf dengesizliğiyle ciddi biçimde karışmış |
| **Preti yaş ≥82** | Aynı; yaş açısından daha karşılaştırılabilir alt grup | 26 | 0,815 | 0,818 | 0,893 | 0,856 | 0,815 | 0,146 | 0,182 | Daha dürüst duyarlılık analizi; çok küçük n |
| **Inputlog** | Klavye yazma süreci; MCI+AD–kontrol | 29 | 0,824 | 0,826 | 0,868 | 0,836 | 0,824 | 0,155 | 0,189 | Farklı modalite ve hedef; küçük keşifsel dış veri |

## 6. Sonuç ve makalede kullanılabilecek konumlandırma

1. **Ham performans rekoru iddia edilmemelidir.** DARWIN’de 0,97–1,00 accuracy bildiren yayınlar vardır; bizim 0,919 sonucumuz bunları sayısal olarak geçmez.
2. **Güvenilir protokol altında güçlü iyileşme vardır.** En karşılaştırılabilir tam nested PLOS ONE sonuçlarına karşı TD-HiTAF, accuracy’de +4,9 ve AUC’de +3,9 yüzde puanı iyileşme göstermektedir.
3. **Preti tam-kohort sonucu ana üstünlük kanıtı değildir.** Yaş-kısıtlı düşüş, 0,960 accuracy’nin önemli ölçüde kohort ayrımından yararlanabileceğini gösterir.
4. **Inputlog sonucu özgün fakat keşifseldir.** Aynı açık veri üzerindeki özgün çalışma sınıflandırma metriği sunmadığından, 0,824 accuracy / 0,868 AUC yeni bir benchmark sağlar; fakat 29 kişiyle kesin SOTA iddiası kurulamaz.
5. **En savunulabilir katkı**, tek bir veri kümesindeki en iyi seed’i raporlamak yerine aynı kilitli görev–descriptor füzyon yaklaşımını üç farklı yazma temsiline uygulamak, protokol farklarını açıkça göstermek ve dış veri karıştırıcılarını saklamamaktır.
6. Bu üç veri üzerinde modelin yeniden eğitilmesi **mimari genellenebilirlik** kanıtıdır; DARWIN’de öğrenilmiş ağırlıkların bağımsız dış kohortta doğrudan doğrulanması değildir. Klinik genellenebilirlik için daha büyük, yaş açısından eşleştirilmiş ve bağımsız bir AD kohortu hâlâ gereklidir.

### Final dış-baseline deneyleriyle güncellenen değerlendirme

| Analiz | TD-HiTAF acc. / AUC | En güçlü karşılaştırıcı | Karşılaştırıcı acc. / AUC | Güncel yorum |
|---|---:|---|---:|---|
| Preti tam | 0,960 / 0,983 | RF acc.; descriptor-only AUC | 0,972 / 0,988 | Age-only AUC 0,972; tam kohort karışmış |
| Preti yaş ≥82 | 0,815 / 0,893 | Logistic Regression | 0,823 / 0,924 | TD-HiTAF üstün değil |
| Preti 1:1 yaş eşleştirme | 0,829 / 0,915 | Logistic Regression | 0,838 / 0,928 | Yaş dengelendikten sonra da LR en güçlü |
| Inputlog 10×5 | 0,824 / 0,868 | Logistic Regression | 0,886 / 0,946 | TD−LR ΔAUC −0,0714; Holm p=0,0354 |
| Inputlog LOOCV | 0,828 / 0,829 | Logistic Regression | 0,897 / 0,943 | Duyarlılık analizi LR lehine |

Bu final sonuçlar “aynı mimari üç veri kümesinde çalıştı” ifadesini destekler,
fakat “üç veri kümesinde en iyi yöntem” iddiasını reddeder. Dış veri bulguları,
karmaşık füzyonun veri temsiline bağımlı olduğunu ve küçük örneklemde
düzenlileştirilmiş lojistik regresyonun daha iyi genellenebildiğini Discussion
bölümünün temel bulgularından biri hâline getirmektedir.

## 7. Raporlama önerisi

Makalede sonuçların iki ayrı başlık altında verilmesi uygundur:

- **Ana leakage-kontrollü sonuçlar:** DARWIN 10×5 nested-benzeri protokol ve PLOS ONE gibi doğrudan karşılaştırılabilir çalışmalar.
- **Transfer edilebilirlik / dış veri deneyleri:** Preti tam kohort, önceden tanımlı yaş-kısıtlı duyarlılık analizi ve Inputlog. Burada “external validation” yerine **locked-architecture reapplication** veya **cross-dataset architectural validation** ifadesi kullanılmalıdır.

En iyi seed veya tek split sonuçları ana tabloya karıştırılmamalı; yalnızca literatürdeki iyimser protokollerin split duyarlılığını göstermek üzere ayrı bir ek analiz olarak sunulmalıdır.
