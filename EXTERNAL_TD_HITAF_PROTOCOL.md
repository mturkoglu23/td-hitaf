# Dış Veri Kümelerinde TD-HiTAF Protokolü

## Amaç

Kilitli TD-HiTAF fikrinin DARWIN dışındaki iki public yazma veri kümesinde
tekrarlanabilirliğini değerlendirmek. Bu deneyler, farklı özellik ve görev
şemaları nedeniyle DARWIN'de eğitilmiş model ağırlıklarının doğrudan dış testi
değildir. Değerlendirilen unsur görev–descriptor uzmanlığı ve OOF füzyon
mimarisinin farklı kohortlara aktarılabilirliğidir.

## Kilitli mimari

- Her görev için bir Random Forest uzmanı.
- Her descriptor'ın görevler arasındaki değerleri için bir Random Forest uzmanı.
- Outer-training içinde üretilen OOF uzman olasılıkları.
- Uzman logitleri, aile özetleri ve aileler arası uyuşmazlığı kullanan
  elastic-net lojistik füzyon.
- Uzmanlarda 100 ağaç, `min_samples_leaf=2`, `max_features=sqrt` ve dengeli
  bootstrap sınıf ağırlıkları.
- Karar eşiği sabit 0,5. Dış veri sonucuna göre eşik ayarlanmayacak.
- 10 tekrar × 5-fold stratified outer CV; outer-training içinde 3-fold CV.
- Feature imputation, uzman eğitimi ve füzyon seçimi yalnız outer-training
  verisinde yapılacak.

## Preti–Bolognini deneyi

### Hedef

Demans hastası = 1, sağlıklı kontrol = 0. Tanı etiketi Alzheimer'a özgü
olmadığından sonuç “demans sınıflandırması” olarak raporlanacaktır.

### Ortak görevler

1. İmza
2. Kelime
3. Cümle

### Ortak descriptor'lar

Smartpen: stroke sayısı, uygulama süresi, toplam uzunluk, ortalama basınç ve
ortalama hız. Tablet: uygulama süresi, ortalama basınç, NCG_REL, NCA_REL ve
TILT. Böylece 3 görev × 10 descriptor = 30 özellik kullanılacaktır.

İki önceden tanımlı kohort raporlanacaktır:

- Tam kohort: 210 kontrol + 12 demans. Yaş karıştırıcısı nedeniyle keşifsel.
- Yaş-kısıtlı duyarlılık kohortu: yaşı en genç hastanın yaşı olan 82 ve üzerinde
  bulunan 14 kontrol + 12 demans. Yaş etkisini azaltır fakat örneklem çok küçüktür.

Yaş, eğitim ve cinsiyet model girdisi yapılmayacaktır.

## Meulemans–Inputlog deneyi

### Hedef

MCI veya Alzheimer = 1, sağlıklı kontrol = 0. Alzheimer alt grubu yalnız beş
katılımcı olduğundan birincil deneyde MCI ve AD birleştirilecektir.

### Analiz birimi

Katılımcıdır. İki görev satırı önce geniş formata dönüştürülecek; aynı kişinin
görevleri farklı CV katlarına giremeyecektir. İki görevi de bulunan 29 kişi
kullanılacak: 15 kontrol ve 14 bilişsel bozukluk. Tek görevi bulunan bir MCI
katılımcısı protokol gereği dışarıda bırakılacaktır.

### Descriptor'lar

İki görev için süre, karakter hızı, duraklama sayısı ve hızı, duraklama oranı,
P-burst sayısı ve hızı, P-burst süresi, kelime içi duraklama ve medyan
karakterler-arası süre kullanılacaktır. Saniye/dakika ve saniye/milisaniye gibi
deterministik tekrarlar tek değişkene indirilecektir. Böylece 2 görev × 10
descriptor = 20 özellik kullanılacaktır.

## Metrikler

Accuracy, balanced accuracy, precision, sensitivity, specificity, macro-F1,
ROC-AUC, PR-AUC, Brier skoru ve ECE. Ortalama, standart sapma ve tekrar-düzeyi
%95 t-aralığı verilecektir. Tekrarlar aynı katılımcıları içerdiğinden bu aralık
bağımsız popülasyon güven aralığı olarak yorumlanmayacaktır.

## Önceden belirlenmiş sınırlılıklar

- Preti hasta etiketi AD'ye özgü değildir ve yalnız 12 hasta vardır.
- Preti tam kohortunda yaş dağılımı ağır biçimde farklıdır.
- Inputlog kalem el yazısı değil, klavye yazma sürecidir.
- Inputlog'da yalnız beş AD hastası vardır; AD-only model güvenilir değildir.
- Bu deneyler mimari aktarılabilirlik testidir; klinik dış doğrulama değildir.
