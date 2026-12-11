# AŞAMA 4 — Özgün Model Önerileri

## 1. Kapsam ve karar sınırı

Bu belge, AŞAMA 1–3 bulguları ve 2023–2026 DARWIN literatürü üzerinden özgün araştırma yönlerini karşılaştırır. Bu aşamada yeni model eğitilmemiş, ablasyon yapılmamış ve test sonuçlarına göre yöntem seçilmemiştir. AŞAMA 5 ancak araştırmacının açık yöntem onayından sonra başlayacaktır.

Buradaki “tanı” ifadeleri teknik sınıflandırma bağlamındadır. DARWIN tek merkezli, küçük, retrospektif ve yalnız Alzheimer–sağlıklı kontrol ayrımı içeren bir veri kümesidir; önerilerin hiçbiri klinik erken tanı veya genellenebilir tarama aracı iddiasını desteklemez.

## 2. Önerileri yönlendiren kanıtlar

### 2.1. Baseline bulguları

- Random Forest en güçlü baseline olmuştur: ROC-AUC 0.942, balanced accuracy 0.853 ve macro-F1 0.853.
- Dört modelde özellik kümelerinin ortalama Jaccard kararlılığı yalnız 0.483–0.629 arasındadır. Tek bir eğitim koşusundan çıkarılan özellik sırası güvenilir değildir.
- Random Forest 128 katılımcıyı on tekrarın tamamında doğru, 11 katılımcıyı on tekrarın tamamında yanlış sınıflandırmıştır. Dolayısıyla ortalama AUC yüksek olsa da sistematik zor katılımcılar vardır.
- Lojistik regresyon, SVM-RBF ve XGBoost için sırasıyla 52, 32 ve 48 katılımcının tekrarlar arası olasılık SD değeri en az 0.15'tir.
- Mevcut seçim kayıtlarında sıfırlar da hesaba katıldığında görev 17 ve görev 7 en yüksek ortalama seçim sıklığına sahiptir. Bununla birlikte bu bulgu görevlerin bağımsız doğrulaması değildir ve yeni modelde sabit görev seçmek için kullanılmayacaktır.
- Zaman ailesi (`paper_time`, `total_time`, `air_time`) seçimlerde sık görülmektedir. Ancak `total_time = air_time + paper_time` tam doğrusal bağımlılığı nedeniyle tekil özellik önemleri biyolojik keşif olarak yorumlanamaz.

### 2.2. Literatürün kapattığı alanlar

Aşağıdaki fikirler tek başına yeterli özgünlük sağlamaz:

- yalnız yeni bir klasik sınıflandırıcı veya ensemble denemek;
- SHAP/LIME eklemek;
- olasılık kalibrasyonu yapmak;
- yalnız güven eşiğine dayalı selective prediction uygulamak;
- tüm kohorttan seçilmiş sabit bir 7/14 görev altkümesi önermek;
- görev seçimini nested validation dışında yaparak yüksek doğruluk bildirmek.

Fatima ve ark. tekrarlı nested validation, tam nested sabit görev azaltma, eğitimden türetilmiş eşik, kalibrasyon ve fold-wise SHAP bileşenlerini birlikte değerlendirmiştir. Başka güncel çalışmalar calibration, selective prediction, conformal prediction ve reliability analizlerini de incelemiştir. Bu nedenle katkının yalnız bu bileşenlerden birini tekrar etmemesi gerekir.

### 2.3. Açık araştırma fırsatı

DARWIN çalışmalarının büyük çoğunluğu herkese aynı sabit görev kümesini uygular. Oysa gerçek bir düşük maliyetli değerlendirmede kolay katılımcılar az görevle sonuçlandırılabilir, belirsiz katılımcılara ek görev verilebilir ve hâlâ güvenilir olmayan vakalarda sistem karar vermekten kaçınabilir. Aktif özellik edinimi genel makine öğrenmesi literatüründe yerleşik bir alandır; DARWIN bağlamındaki potansiyel özgünlük, yöntemin **özellik değil 18 özellikli bütün el yazısı görevlerini**, katılımcıya özgü sıra, maliyet ve güvenli durdurma ile edinmesidir.

## 3. Öneri A — AdaTask-AD: Bireye özgü dinamik görev edinimi

### 3.1. Bilimsel hipotez

Her katılımcıya aynı 25 görevi uygulamak gerekli değildir. Eğitim verisinden öğrenilen bir politika, kolay katılımcıları az sayıda görevle güvenilir biçimde sınıflandırabilir; belirsiz katılımcılarda tamamlayıcı görevleri isteyebilir ve yeterli güven oluşmazsa karar vermekten kaçınabilir. Böylece tüm-25-görev baseline performansına yakın ayrım gücü, daha düşük ortalama görev sayısı ve süre ile elde edilebilir.

### 3.2. Önerilen yöntem

1. Her görev, birlikte edinilen 18 özellikten oluşan bölünemez bir blok olarak ele alınır.
2. Her dış eğitim katında görev başına maliyet, yalnız o kattaki katılımcıların görev sürelerinden türetilen normalize medyan süreyle tanımlanır. Ölçüm birimleri resmî metaveride verilmediği için ana analiz göreli maliyet kullanır; eşit-maliyet analizi duyarlılık kontrolüdür.
3. Dış eğitim katında 25 görev için görev-düzeyi taban modeller kurulur. İç OOF olasılıkları, meta-model ve edinim politikasının öğrenilmesinde kullanılır.
4. Politika önce maliyet başına en fazla eğitim-içi bilgi sağlayan başlangıç görevini uygular.
5. Her adımda edinilmiş görevlerin OOF-tabanlı kanıtı birleştirilir. Sıradaki görev, eğitim verisinde beklenen log-loss/belirsizlik azalmasının maliyete oranına göre seçilir.
6. Önceden tanımlı güvenilirlik koşulu sağlanırsa sistem durur. Sağlanmazsa yeni görev ister. Azami görev bütçesinde güven oluşmazsa `defer/kararsız` çıktısı üretir.
7. Test katılımcısının etiketi; görev sırası, durdurma eşiği, kalibrasyon veya model seçiminde hiçbir zaman kullanılmaz.

Küçük örneklem nedeniyle derin pekiştirmeli öğrenme ilk tercih değildir. Başlangıç sürümü düzenlileştirilmiş lojistik meta-model, Random Forest taban tahminleri ve sınırlı karmaşıklıkta myopic edinim politikası kullanmalıdır. Daha karmaşık RL/POMDP yaklaşımı ancak veri ve ilk sonuçlar desteklerse sonraki araştırma olarak düşünülebilir.

### 3.3. Önceki çalışmalardan farkı

- Sabit görev azaltma yerine katılımcıya özgü değişken uzunluklu değerlendirme yapar.
- Yalnız yüksek güvenli örnekleri ayırmakla kalmaz; sıradaki hangi görevin alınacağını da belirler.
- Görev maliyetini, performansı ve çekimser kalmayı aynı karar probleminde birleştirir.
- Seçim birimi tek özellik değil, gerçek uygulamada birlikte elde edilen 18 özellikli görev bloğudur.

Aktif özellik edinimi genel literatürde yeni değildir. Özgünlük iddiası “yeni bir evrensel algoritma” değil, DARWIN için task-block, maliyet ve güvenli durdurmayı nested, leakage-kontrollü bir protokolde birleştiren dinamik değerlendirme çerçevesi olacaktır.

### 3.4. Deneysel doğrulama

- Baseline ile aynı sabit 10 tekrar × 5 dış, 3 iç kat nested CV kullanılmalıdır.
- Bütün politika kararları, görev maliyetleri, kalibrasyon, eşikler ve hiperparametreler dış eğitim verisinde öğrenilmelidir.
- Birincil ortak performans ölçütü ROC-AUC; işletim ölçütleri balanced accuracy, sensitivity, specificity ve macro-F1 olmalıdır.
- Dinamik sisteme özgü ölçütler: ortalama/medyan görev sayısı, normalize süre maliyeti, coverage, selective risk, risk–coverage eğrisi alanı (AURC), Brier score, ECE ve defer oranı.
- Karşılaştırıcılar: tüm 25 görevli Random Forest; eğitim içinde seçilmiş sabit-k görev politikası; yalnız maksimum olasılık eşiğiyle duran basit politika.
- Ana karar ölçütü önceden sabitlenmelidir. Öneri: tüm-görev baseline'ına karşı en fazla 0.02 ROC-AUC kaybıyla ortalama görev maliyetinde anlamlı azalma. Bu marj araştırmacı onayıyla deneyden önce kesinleştirilmelidir.
- Katılımcı düzeyinde eşleştirilmiş OOF tahminleri saklanmalı; performans ve maliyet belirsizliği katılımcı düzeyi bootstrap ile raporlanmalıdır.

### 3.5. Veri yeterliliği

DARWIN, her katılımcıda aynı 25×18 şema bulunduğu için yöntemin retrospektif simülasyonu için teknik olarak uygundur. Ancak 174 kişi, karmaşık bir edinim politikasını güvenilir biçimde öğrenmek için küçüktür. Politika düşük kapasiteli tutulmalı, durum uzayı sınırlandırılmalı ve dış doğrulama olmadan klinik fayda iddia edilmemelidir.

### 3.6. Yayın riskleri

- Aktif özellik edinimi genel alanda bilinen bir yöntemdir; katkı dikkatli biçimde uygulama ve değerlendirme yeniliği olarak konumlandırılmalıdır.
- Gerçek görev yönergeleri ve süre birimleri UCI paketinde yoktur. “Maliyet” göreli süre vekilidir.
- Retrospektif maskeleme, gerçek prospektif test sırasında görev sırasının insan davranışını değiştirmesini modelleyemez.
- Küçük örneklem politika aşırı uyumuna yol açabilir.
- Performans korunmazsa sonuç yine bilimsel olabilir: hangi katılımcıların az görevle güvenilir değerlendirilemediğini gösterebilir.

## 4. Öneri B — StaCoTS: Kararlılık ve maliyet kısıtlı sabit görev seçimi

### 4.1. Bilimsel hipotez

Yalnız AUC'yi optimize eden görev seçimi, küçük örneklemde kararsız altkümeler üretir. İç yeniden örneklemelerde tekrar seçilme kararlılığı ve göreli süre maliyeti birlikte optimize edilirse, küçük performans kaybıyla daha yeniden üretilebilir bir görev paneli elde edilebilir.

### 4.2. Yöntem ve fark

Görev seçimi hedefi; iç-CV performansı, görev maliyeti ve bootstrap seçim kararsızlığından oluşan çok amaçlı bir fonksiyon olacaktır. Sonuç tek bir “en iyi” panel yerine performans–maliyet–kararlılık Pareto cephesi olarak raporlanır. Fatima ve ark. görev altkümesi kararsızlığını sonradan ölçmüştür; bu öneride kararlılık doğrudan seçim hedefinin parçasıdır.

### 4.3. Doğrulama ve yeterlilik

Tüm seçim işlemi nested CV'nin iç döngüsünde tekrarlanmalıdır. Dış test yalnız son paneli değerlendirmelidir. Panel Jaccard/Nogueira kararlılığı, görev sayısı, süre, AUC ve balanced accuracy birlikte raporlanmalıdır. DARWIN yöntem geliştirme için yeterli fakat tek, genellenebilir sabit panel ilan etmek için yetersizdir.

### 4.4. Risk

Sabit görev azaltma literatürde yoğun biçimde çalışılmıştır. Kararlılığı amaç fonksiyonuna eklemek anlamlı olsa da katkı artımsal görülebilir. Q1 potansiyeli AdaTask-AD'den daha düşüktür; güçlü teorik formülasyon veya dış veri olmadan “başka bir görev seçimi” çalışmasına dönüşme riski vardır.

## 5. Öneri C — FARE-AD: Öğrenilmiş hata riskiyle selective classification

### 5.1. Bilimsel hipotez

Tek modelin maksimum olasılığı, özellikle yüksek güvenli yanlışlarda yetersizdir. Modeller arası uyuşmazlık, tekrarlar arası kararsızlık, karar marjı ve eğitim dağılımına uzaklık birlikte kullanılırsa, yanlış sınıflandırma riski doğrudan tahmin edilebilir ve yalnız olasılık eşiğine dayalı çekimserlikten daha iyi risk–coverage dengesi sağlanabilir.

### 5.2. Yöntem ve fark

LR, SVM, RF ve XGBoost'un yalnız eğitim-içi OOF olasılıkları kullanılarak düşük kapasiteli bir hata-risk meta-modeli kurulur. Meta-model; tahmin uyuşmazlığı, entropi/marj, OOF varyasyonu ve eğitim dağılımına uzaklık gibi sinyallerden “bu tahminin yanlış olma riski”ni öğrenir. Nihai sistem sınıf olasılığı yanında hata riski verir ve önceden belirlenmiş risk düzeyinin üstünde çekimser kalır.

Farkı, yalnız kalibrasyon veya tek-model güven eşiği değil, doğrudan cross-fitted hata riskini öğrenmesidir. Bununla birlikte DARWIN üzerinde reliability-aware ve selective-prediction çalışmaları bulunduğu için özgünlük sınırı dikkatle gösterilmelidir.

### 5.3. Doğrulama, yeterlilik ve risk

Hata-risk meta-modelinin bütün girdileri dış testten bağımsız OOF tahminlerden üretilmelidir. Error-detection ROC-AUC/PR-AUC, coverage altında hata, AURC, calibration ve sınıf bazlı defer oranları raporlanmalıdır. Baseline'daki sürekli yanlış sınıflandırılan 11–13 katılımcı hipotezi destekler, fakat hata olayı sayısı az olduğundan meta-modelin aşırı uyum riski yüksektir. Ayrıca mevcut selective prediction literatürü nedeniyle bu aday tek başına Q1 için daha yüksek özgünlük riski taşır.

## 6. Öneri D — TaskGuard: Eksik/bozuk görevlere dayanıklı görev-yapılı ensemble

### 6.1. Bilimsel hipotez

Tüm 450 özelliği tek blok olarak kullanan modeller birkaç baskın göreve ve yapısal sıfırlara duyarlı olabilir. Görev başına taban modeller ile task-dropout eğitimi, eksik veya başarısız görevler altında daha kararlı sınıflandırma sağlayabilir.

### 6.2. Yöntem ve fark

Her görev için 18 özellikli taban tahmin üretilir; eğitim sırasında yalnız dış eğitim katında rastgele görev maskeleri oluşturulur ve düzenlileştirilmiş OOF stacking ile birleştirilir. Model, görev maskesini açıkça görür ve mevcut görevlerden tahmin üretir. Katkı en yüksek temiz-veri doğruluğu değil, görev başarısızlığı veya eksikliği altında kontrollü dayanıklılıktır.

### 6.3. Doğrulama, yeterlilik ve risk

Temiz held-out performans yanında önceden tanımlanmış görev kaybı senaryoları değerlendirilmelidir. Ancak bozukluk senaryoları ve ablasyonların AŞAMA 6 kapsamında ayrıca onaylanması gerekir. UCI verisindeki az sayıdaki yapısal sıfır örneği gerçek eksik-görev dağılımını öğrenmek için yetersizdir; yapay maskeleme gerçek saha bozukluğunu temsil etmeyebilir. Bu nedenle yöntemsel olarak ilginç fakat klinik gerçekçilik açısından yüksek risklidir.

## 7. Karşılaştırmalı karar matrisi

| Öneri | Ana katkı | DARWIN ile yapılabilirlik | Özgünlük potansiyeli | Başlıca risk | Öncelik |
|---|---|---:|---:|---|---:|
| AdaTask-AD | Katılımcıya özgü görev sırası, durdurma ve defer | Orta–yüksek | Yüksek | Küçük örneklem ve göreli maliyet | **1** |
| StaCoTS | Kararlılık–maliyet–performans Pareto görev paneli | Yüksek | Orta | Sabit görev seçimine artımsal katkı | 2 |
| FARE-AD | Cross-fitted öğrenilmiş hata riski | Yüksek | Orta | Selective prediction alanı zaten çalışılmış | 3 |
| TaskGuard | Eksik göreve dayanıklı task-structured ensemble | Orta | Orta–yüksek | Yapay bozuklukların gerçekçiliği | 4 |

## 8. Önerilen ana araştırma yönü

**Birincil öneri AdaTask-AD'dir.** Bunun nedeni yalnız daha yüksek accuracy aramaması; mevcut veri ve literatürde açık kalan üç problemi tek, test edilebilir hipotezde birleştirmesidir:

1. sabit görev paneli yerine kişiye özgü görev maliyeti,
2. zor katılımcılara ek bilgi edinimi,
3. yeterli kanıt oluşmadığında güvenli çekimserlik.

StaCoTS, AdaTask-AD için sabit-panel karşılaştırıcısı veya daha düşük riskli yedek proje olabilir. FARE-AD'nin hata-risk bileşenleri AdaTask-AD'nin durdurma kuralına sınırlı biçimde entegre edilebilir; fakat iki tam yöntemi aynı anda geliştirerek katkıyı belirsizleştirmekten kaçınılmalıdır.

## 9. AŞAMA 5 başlamadan önce araştırmacı kararı

Aşağıdaki kararlar deneyden önce sabitlenmelidir:

1. Ana yöntem: AdaTask-AD, StaCoTS, FARE-AD veya TaskGuard.
2. Ana başarı ölçütü ve kabul marjı; öneri ROC-AUC kaybı en fazla 0.02 iken görev/süre maliyetini azaltmaktır.
3. Görev maliyeti: göreli medyan `total_time`, eşit maliyet veya ikisinin birlikte raporlanması.
4. Çekimserlik hedefi: sabit coverage düzeyleri mi, yoksa önceden belirlenmiş azami hata riski mi?
5. AŞAMA 5 kapsamının yalnız ana model geliştirme ile sınırlı kalması; kapsamlı ablasyon ve stres testlerinin AŞAMA 6'ya bırakılması.

## 10. Kaynak dayanakları

- Fatima ve ark., leakage-kontrollü DARWIN referansı: <https://doi.org/10.1371/journal.pone.0361117>
- Ji ve Carin, cost-sensitive feature acquisition and classification: <https://doi.org/10.1016/j.patcog.2006.11.008>
- Meinshausen ve Bühlmann, stability selection: <https://doi.org/10.1111/j.1467-9868.2010.00740.x>
- Nan ve ark., adaptive classification under a budget: <https://papers.neurips.cc/paper/2017/hash/d9ff90f4000eacd3a6c9cb27f78994cf-Abstract.html>
- DARWIN veri ve sınırlılık denetimi: `DATASET_AUDIT.md`
- Güncel DARWIN literatür denetimi: `LITERATURE_REVIEW.md`
- Baseline kanıtları: `BASELINE_RESULTS.md`

AŞAMA 4 burada sona erer. Araştırmacı ana yöntemi onaylamadan AŞAMA 5 model geliştirmesi başlatılmayacaktır.
