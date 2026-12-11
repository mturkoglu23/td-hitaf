# Dış Veri Kümeleri Envanteri

## Amaç ve kapsam

Bu belge, DARWIN dışında indirilen public yazma/grafomotor veri kümelerini ve
önerilen model açısından kullanılabilirliklerini kaydeder. Bu aşamada hiçbir
model eğitimi veya özellik seçimi yapılmamıştır.

## 1. UCI DARWIN

- Resmî kaynak: https://archive.ics.uci.edu/dataset/732/darwin
- DOI: https://doi.org/10.24432/C55D0K
- Lisans: CC BY 4.0
- Durum: `data/raw/uci/` altında daha önce indirilmiş ve denetlenmiştir.
- Rol: Ana model geliştirme ve iç doğrulama veri kümesi.

Zenodo DOI `10.5281/zenodo.18413419` altındaki 18 ve 48 özellikli paketler
DARWIN temelli türevlerdir. Toplam boyutları yaklaşık 1,7 GB'tır. Bağımsız
katılımcı sağlamadıkları ve UCI verisi zaten mevcut olduğu için bu büyük
paketler yeniden indirilmemiş, yalnızca resmî meta verileri
`data/external/darwin_zenodo_2026/` altında saklanmıştır.

## 2. Preti–Bolognini grafomotor veri kümesi

- Resmî kaynak: https://zenodo.org/records/19498305
- DOI: `10.5281/zenodo.19498305`
- Lisans: CC BY 4.0
- Konum: `data/external/preti_bolognini_2026/`
- Dosyalar: Excel veri dosyası, MATLAB özellik çıkarma kodu, açıklama ve
  Zenodo meta verisi.
- Bütünlük: Zenodo tarafından verilen üç MD5 özeti de doğrulandı.

Excel dosyasında 210 sağlıklı kontrol ve 12 demans hastası bulunur. İmza,
kelime ve cümle olmak üzere üç görev ile tablet ve smartpen özellikleri vardır.
Hasta etiketi Alzheimer alt tipini belirtmez. Kontrol yaş ortalaması 47,59,
demans grubu yaş ortalaması 88,58'dir; yalnızca 14 kontrol 82 yaş ve üzerindedir.
Bu nedenle yaş karıştırıcısı kontrol edilmeden yüksek performans klinik bulgu
olarak yorumlanamaz.

Önerilen rol: DARWIN ile ortak görev ve grafomotor özellikler belirlendikten
sonra, sabitlenmiş bir ortak-özellik modelinin bağımsız demans kohortundaki
aktarılabilirlik deneyi. Sonuç Alzheimer'a özgü dış doğrulama olarak
adlandırılmayacaktır.

## 3. Meulemans–Inputlog veri kümesi

- Resmî kayıt DOI: `10.5281/zenodo.5942517`
- Kavram DOI: `10.5281/zenodo.5942516`
- Lisans: CC BY 4.0
- Konum: `data/external/inputlog_meulemans_2022/`
- Dosyalar: Katılımcı düzeyi CSV, kelime düzeyi CSV, R Markdown analiz kodu ve
  Zenodo meta verisi.
- Bütünlük: Zenodo tarafından verilen üç MD5 özeti de doğrulandı.

Veri 30 katılımcı içerir: 15 sağlıklı kontrol, 10 MCI ve 5 Alzheimer. İki
resim betimleme görevi vardır. Katılımcı düzeyi tabloda 29 kişi iki görevi de,
bir MCI katılımcısı yalnızca bir görevi tamamlamıştır. Toplam 59 katılımcı–görev
satırı vardır.

Veri kalitesi açısından iki önemli nokta vardır:

- Katılımcı tablosunda altı ölçütte aynı iki satıra karşılık gelen toplam 12
  eksik hücre bulunur.
- Bir kimlik iki CSV arasında `20160310OLW1626` ve `20160310LW1626` biçiminde
  farklı yazılmıştır. Eşleme modellemeden önce açık ve izlenebilir bir kuralla
  düzeltilmelidir.

Bu veri kalem/el yazısı değil, klavye vuruş günlüğüdür. DARWIN modeli doğrudan
uygulanamaz. Ayrı bir özellik şeması ve katılımcı bazında gruplanmış doğrulama
protokolü gerektirir. Önerilen rol, farklı bir dijital yazma modalitesinde
tamamlayıcı MCI/AD deneyi yürütmektir.

## Modelleme öncesi zorunlu kararlar

1. Preti verisinde DARWIN ile ortak görev ve özelliklerin kesin eşleme sözlüğü
   hazırlanmalıdır.
2. Preti deneyinde yaş-eşleştirme veya yaşa duyarlı analiz önceden
   tanımlanmalıdır.
3. Inputlog'da MCI ve Alzheimer ayrı hedefler mi, yoksa birleşik bilişsel
   bozukluk sınıfı mı olacak kararlaştırılmalıdır.
4. Inputlog görevleri aynı katılımcıya ait olduğundan bölme katılımcı bazında
   yapılmalı; görev satırları farklı katlara dağıtılmamalıdır.
5. Dış veri sonuçları DARWIN hiperparametrelerini seçmek veya modeli yeniden
   ayarlamak için kullanılmamalıdır.

Yeniden üretilebilir denetim komutu:

```powershell
python scripts/audit_external_datasets.py
```
