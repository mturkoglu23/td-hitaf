# Dış Veri Kümelerinde TD-HiTAF Sonuçları

## Deney tasarımı

Kilitli görev–descriptor füzyon mimarisi üç önceden tanımlanmış analizde
çalıştırıldı. Her analiz 10 tekrar × 5-fold stratified outer CV ve
outer-training içinde 3-fold OOF uzman üretimi kullandı. Karar eşiği 0,5 olarak
sabit tutuldu. Dış sonuçlara göre görev, özellik, seed, eşik veya model
seçilmedi.

## Ana sonuçlar

Değerler 10 tekrarın ortalaması ± standart sapması ve köşeli parantez içinde
tekrar-düzeyi %95 t-aralığıdır.

| Veri | Accuracy | Balanced accuracy | ROC-AUC | PR-AUC | Sensitivity | Specificity | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Preti tam kohort | 0,960 ± 0,006 [0,955–0,964] | 0,920 ± 0,036 [0,894–0,945] | 0,983 ± 0,007 [0,978–0,988] | 0,773 | 0,875 | 0,965 | 0,032 | 0,061 |
| Preti ≥82 yaş | 0,815 ± 0,044 [0,784–0,847] | 0,818 ± 0,046 [0,786–0,851] | 0,893 ± 0,033 [0,869–0,917] | 0,856 | 0,858 | 0,779 | 0,146 | 0,182 |
| Inputlog tam görevli | 0,824 ± 0,050 [0,788–0,860] | 0,826 ± 0,050 [0,790–0,861] | 0,868 ± 0,031 [0,846–0,890] | 0,836 | 0,871 | 0,780 | 0,155 | 0,189 |

## Sonuçların anlamı

Tam Preti kohortunda balanced accuracy DARWIN'deki kilitli sonuçla yaklaşık
aynı, ROC-AUC ise biraz daha yüksektir. Buna rağmen bu değer bağımsız Alzheimer
doğrulaması değildir. Hasta grubu yalnız 12 kişidir, etiket genel demanstır ve
kontrol–hasta yaş dağılımları büyük ölçüde farklıdır.

Tam kohort accuracy değeri 0,960 olmasına karşın pozitif sınıf precision değeri
yalnız 0,587'dir. Bu fark, 210:12 sınıf dengesizliğinde accuracy'nin tek başına
yanıltıcı olabileceğini gösterir.

Yaş 82 ve üzerindeki 14 kontrol ile 12 hastaya geçildiğinde balanced accuracy
0,920'den 0,818'e, ROC-AUC 0,983'ten 0,893'e düşmüştür. Bu düşüş, tam kohorttaki
çok yüksek performansın en azından bir bölümünün yaş/kohort ayrımından
yararlandığını düşündürür. Yaş model girdisi olarak kullanılmamıştır; etki
grafomotor değişkenlere dolaylı yansımaktadır.

Inputlog'da iki klavye görevi üzerinden birleşik MCI+AD–kontrol ayrımı balanced
accuracy 0,826 ve ROC-AUC 0,868 üretmiştir. Sonuç, görev–descriptor füzyon
fikrinin farklı bir yazma modalitesinde orta–güçlü düzeyde taşınabildiğini
destekler; DARWIN model ağırlıklarının dış doğrulaması değildir.

## Tahmin bütünlüğü

- Toplam 2.770 outer-test tahmini ve 150 outer fold kaydı üretildi.
- Her katılımcı her analizde tam olarak 10 kez outer-test örneği oldu.
- Aynı analiz–tekrar–katılımcı anahtarında tekrar veya eksik tahmin yoktur.
- Inputlog görevleri katılımcı düzeyinde geniş forma çevrildi; aynı kişinin iki
  görevi farklı CV katlarına ayrılmadı.
- Preti'de 30, Inputlog'da 20 özellik kullanıldı. Demografik değişkenler model
  girdisi yapılmadı.

## Yorum sınırları

Preti tam kohortu ciddi yaş ve sınıf dengesizliği içerir. Yaş-kısıtlı sonuç daha
az karıştırılmış olsa da yalnız 26 katılımcıya dayanır. Hasta etiketi genel
demanstır.

Inputlog sonucu kalem el yazısına değil, klavye yazma sürecine ve birleşik
MCI+AD hedefine aittir. Bu nedenle DARWIN performansıyla doğrudan sayısal
üstünlük karşılaştırması yapılmamalıdır.

Tam Preti grid aramasındaki bazı elastic-net adayları 15.000 iterasyonda
yakınsama sınırına ulaşmıştır. Hiçbir fit başarısız olmamış ve bütün outer-test
tahminleri üretilmiştir. Bununla birlikte bu uyarı, tam Preti füzyon
katsayılarının sayısal duyarlılığı olarak raporlanmalıdır. Sonuç görüldükten
sonra solver veya tolerans değiştirilmemiştir.

Toplam çalışma süresi: 38.6 dakika.
