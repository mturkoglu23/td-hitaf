# DARWIN Veri Kümesi Denetimi — AŞAMA 1

**Denetim tarihi:** 11 Kasım 2026  
**Kapsam:** Yalnızca veri kümesinin kaynağı, yapısı, bütünlüğü ve sınıflandırmaya uygunluğu. Literatür taraması, model eğitimi, özellik seçimi ve ablasyon yapılmamıştır.

## 1. Yönetici özeti

UCI DARWIN veri kümesi resmî UCI adresinden indirilmiş, SHA-256 özetleri alınmış ve yeniden üretilebilir Python denetiminden geçirilmiştir. Ana CSV dosyası 174 katılımcı ve 452 sütun içerir: 1 katılımcı kimliği, 25 görev × 18 ölçümden oluşan 450 sayısal özellik ve 1 hedef etiketi.

Temel bulgular:

- Sınıflar neredeyse dengelidir: 89 Alzheimer hastası (`P`, %51,15) ve 85 sağlıklı kontrol (`H`, %48,85).
- Eksik (`NaN`), boş metin, sonsuz değer, sayıya dönüştürülemeyen özellik, yinelenen satır, yinelenen özellik vektörü veya yinelenen kimlik yoktur.
- Tüm 25 görevde aynı 18 özellik mevcuttur; görev-özellik şeması yapısal olarak eksiksizdir.
- Paket yalnızca önceden çıkarılmış tablosal sayısal özellikler içerir. Ham el yazısı görüntüsü, koordinat/basınç zaman serisi veya kalem hareket kaydı yoktur.
- `ID` ciddi bir sızıntı değişkenidir: `id_1–id_89` yalnızca `P`, `id_90–id_174` yalnızca `H` sınıfındadır. `ID` hiçbir model girdisine, özellik seçimine veya ölçeklemeye alınmamalıdır.
- 450 özelliğin 328'i mutlak çarpıklık değeri 1'in, 201'i 2'nin üzerindedir. IQR yöntemi 78.300 sayısal hücrenin 4.295'ini (%5,49) aykırı işaretlemiştir. Bu işaretler otomatik veri hatası veya silme gerekçesi değildir.
- Dokuz görev-katılımcı çiftinde 11 kâğıt-üstü ölçüt birlikte sıfırdır; ayrıca `id_81/task_5` için `gmrt_in_air5=0` görülür. Bunlar `NaN` değildir fakat olası “kalem teması yok / ölçüm üretilemedi” durumları olarak ayrıca ele alınmalıdır.
- Her görevde `total_time = air_time + paper_time` eşitliği 174 katılımcının tamamında geçerlidir. Bu kesin doğrusal bağımlılık daha sonraki modelleme aşamalarında dikkate alınmalıdır.
- Veri, dikkatli ve katmanlı (nested) doğrulama ile sınıflandırma araştırmasına uygundur; ancak 174 örneğe karşı 450 özellik olması aşırı uyum riskini yüksektir ve klinik genellenebilirlik iddiasını desteklemez.

## 2. Resmî kaynak, sürüm ve lisans

| Alan | Doğrulanan bilgi |
|---|---|
| Veri kümesi | DARWIN |
| Resmî sayfa | <https://archive.ics.uci.edu/dataset/732/darwin> |
| Resmî indirme | <https://archive.ics.uci.edu/static/public/732/darwin.zip> |
| DOI | <https://doi.org/10.24432/C55D0K> |
| UCI'ye bağış tarihi | 11 Mayıs 2022 |
| Lisans | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| Açık sürüm numarası | UCI sayfasında ve indirilen pakette semantik bir sürüm numarası yayımlanmamıştır |
| İndirme zamanı | 11 Kasım 2026, Europe/Istanbul |

CC BY 4.0 paylaşım ve uyarlamaya izin verir; uygun atıf, lisans bağlantısı ve değişiklik bildirimi gerektirir. Veri kümesi atfı UCI'nin verdiği biçime göre Francesco Fontanella (2022), *DARWIN*, UCI Machine Learning Repository şeklindedir.

### Dosya bütünlüğü

| Dosya | Boyut | SHA-256 |
|---|---:|---|
| `data/raw/DARWIN.zip` | 1.080.804 bayt | `5a728d6c2bfbf7bce8f52b0d4f188b4c35857d4653c47eff12d4a5ef3d9c1acf` |
| `data/raw/uci/data.csv` | 740.461 bayt | `5497e2daaa8a0c5a975d5f647c1181b8a26447acd296f02765f52aead8224d82` |
| İç arşivdeki `DARWIN.csv` | 740.461 bayt | `5497e2daaa8a0c5a975d5f647c1181b8a26447acd296f02765f52aead8224d82` |
| `DARWIN_readme.rtf` | 9.220 bayt | `e4eac1dfaf36231f552c1678dc27af452ee5c6bde4928ce848427b9a6ca20a82` |

UCI dış paketindeki `data.csv` ile iç `DARWIN.zip` arşivindeki `DARWIN.csv` bayt düzeyinde aynıdır.

## 3. Bilgisayar donanımı ve Python ortamı

| Bileşen | Bulgular |
|---|---|
| İşletim sistemi | Windows 11, 64 bit (`10.0.26300`) |
| CPU | Intel Xeon Silver 4114 @ 2.20 GHz; toplam 20 fiziksel, 40 mantıksal çekirdek (sistem görünümü) |
| Bellek | 205.762.809.856 bayt, yaklaşık 191,61 GiB toplam; inceleme anında yaklaşık 171,38 GiB kullanılabilir |
| GPU | NVIDIA Quadro RTX 6000, 24.576 MiB; sürücü 572.61 |
| Python | 3.12.7, `C:\ProgramData\anaconda3\python.exe` |
| Temel paketler | pandas 2.2.2, NumPy 1.26.4, SciPy 1.13.1, scikit-learn 1.5.1, openpyxl 3.1.5 |

Donanım bu küçük tablosal veri kümesinin denetimi ve ileride onaylanabilecek geleneksel makine öğrenmesi deneyleri için fazlasıyla yeterlidir. Bu aşamada CPU/GPU üzerinde model eğitimi yapılmamıştır.

## 4. Veri yapısı ve sınıflar

| Ölçüt | Sonuç |
|---|---:|
| Katılımcı/satır | 174 |
| Toplam sütun | 452 |
| Katılımcı kimliği | 1 (`ID`) |
| Sayısal kestirimci | 450 |
| Hedef | 1 (`class`) |
| El yazısı görevi | 25 |
| Görev başına özellik | 18 |
| `P` — Patient/Alzheimer | 89 (%51,15) |
| `H` — Healthy/sağlıklı kontrol | 85 (%48,85) |
| Azınlık/çoğunluk oranı | 0,9551 |

UCI sayfasındaki “451 features” ifadesi `ID` sütununu da özellik sayımına katmaktadır. Model girdisi olarak kullanılabilecek ölçüm sütunu sayısı 450'dir; `ID` kimliktir, `class` hedeftir.

CSV'de 300 özellik `float64`, 150 özellik `int64` olarak okunmaktadır. Özelliklerde negatif değer yoktur. UCI web tablosunun `disp_index1` için “Categorical” göstermesi gerçek CSV ile uyumlu değildir; `disp_index` sütunları sürekli sayısal değerlerdir.

## 5. Görev bazlı veri sözlüğü

Sütun adları `<feature><task_number>` biçimindedir. Örneğin `total_time8`, görev 8'in toplam süre özelliğidir. `task_01`–`task_25` gruplarının her biri aşağıdaki aynı 18 ölçümü içerir.

| Özellik kökü | Türkçe yorum | CSV türü |
|---|---|---|
| `air_time` | Kalemin yüzeyle temas etmediği toplam süre | tamsayı |
| `disp_index` | Yer değiştirme indeksi | ondalıklı |
| `gmrt_in_air` | Havadaki hareket için GMRT ölçütü | ondalıklı |
| `gmrt_on_paper` | Kâğıt üzerindeki hareket için GMRT ölçütü | ondalıklı |
| `max_x_extension` | X eksenindeki en büyük uzanım | tamsayı |
| `max_y_extension` | Y eksenindeki en büyük uzanım | tamsayı |
| `mean_acc_in_air` | Havadaki ortalama ivme | ondalıklı |
| `mean_acc_on_paper` | Kâğıt üzerindeki ortalama ivme | ondalıklı |
| `mean_gmrt` | Ortalama GMRT ölçütü | ondalıklı |
| `mean_jerk_in_air` | Havadaki ortalama jerk (ivme değişim hızı) | ondalıklı |
| `mean_jerk_on_paper` | Kâğıt üzerindeki ortalama jerk | ondalıklı |
| `mean_speed_in_air` | Havadaki ortalama hız | ondalıklı |
| `mean_speed_on_paper` | Kâğıt üzerindeki ortalama hız | ondalıklı |
| `num_of_pendown` | Kalem indirme sayısı | tamsayı |
| `paper_time` | Kalemin yüzeyle temas ettiği toplam süre | tamsayı |
| `pressure_mean` | Ortalama kalem basıncı | ondalıklı |
| `pressure_var` | Kalem basıncı varyansı | ondalıklı |
| `total_time` | Toplam görev süresi | tamsayı |

Tam veri sözlüğü 450 satır olarak `data/audit/DATA_DICTIONARY.csv` dosyasına yazılmıştır. Bu dosyada görev numarası, standart görev grup adı, tam sütun adı, veri türü ve açıklama bulunur.

**Önemli metaveri sınırı:** Resmî UCI sayfası ve indirilen README, 25 görevin fiziksel/yazı yönergelerini (ör. hangi şeklin veya metnin yazıldığı), GMRT'nin formülünü ve ölçüm birimlerini açıklamamaktadır. Bu nedenle görevler uydurma adlarla etiketlenmemiş, `task_01`–`task_25` olarak tutulmuştur. Yukarıdaki Türkçe karşılıklar sütun adlarından yapılan kontrollü yorumlardır; resmî formül/birim tanımı değildir. Bu eksiklik ileride, araştırmacı onayıyla yapılacak literatür aşamasında birincil protokol kaynağından tamamlanmalıdır.

## 6. Bütünlük ve veri kalitesi sonuçları

### 6.1 Başarılı kontroller

| Kontrol | Sonuç |
|---|---:|
| Eksik hücre | 0 |
| Boş metin hücresi | 0 |
| Sayıya dönüştürülemeyen özellik | 0 |
| `NaN`/`+Inf`/`-Inf` sayısal değer | 0 |
| Yinelenen tam satır | 0 |
| Yinelenen 450-özellik vektörü | 0 |
| Yinelenen `ID` | 0 |
| Benzersiz `ID` | 174 |
| Sabit özellik | 0 |
| Tamamen sıfır özellik | 0 |
| Yinelenen özellik sütunu | 0 |
| Beklenmeyen sınıf etiketi | 0 |

### 6.2 Kimlik ve satır sırası sızıntısı

Kimlikler `id_1`–`id_174` olarak sıralıdır. Dosyanın ilk 89 satırı `P`, kalan 85 satırı `H` sınıfıdır; yalnızca bir sınıf geçişi vardır. Dolayısıyla sayısal ID veya orijinal satır sırası hedefi doğrudan açığa çıkarır.

Gerekli önlem:

- `ID` yalnızca izlenebilirlik için ayrı tutulmalı, `X` matrisinden çıkarılmalıdır.
- Veri bölme işlemleri satır sırasına göre yapılmamalı; uygun stratification ve karıştırma kullanılmalıdır.
- Dönüşüm, ölçekleme, özellik seçimi ve hiperparametre ayarı yalnızca eğitim katlarının içinde gerçekleştirilmelidir.

### 6.3 Sıfır örüntüleri

Dokuz görev-katılımcı çiftinde aşağıdaki 11 özellik birlikte sıfırdır: `disp_index`, `gmrt_on_paper`, `max_x_extension`, `max_y_extension`, `mean_acc_on_paper`, `mean_jerk_on_paper`, `mean_speed_on_paper`, `num_of_pendown`, `paper_time`, `pressure_mean`, `pressure_var`.

| Katılımcı | Sınıf | Görev |
|---|---|---:|
| `id_3` | P | 16 |
| `id_18` | P | 5 |
| `id_24` | P | 5 |
| `id_24` | P | 12 |
| `id_59` | P | 14 |
| `id_83` | P | 18 |
| `id_146` | H | 3 |
| `id_147` | H | 3 |
| `id_167` | H | 2 |

Ayrıca `id_81` (`P`) için görev 5'te yalnızca `gmrt_in_air5=0` değeridir. Birlikte sıfır olan kâğıt-üstü ölçümler `num_of_pendown=0` ile uyumludur; bunun gerçek davranış (görevde kalem teması olmaması), görev başarısızlığı veya çıkarım yazılımının kodlaması olup olmadığı indirilen metaveriden doğrulanamaz. Bunlar doğrudan eksik kabul edilmemeli ve bu aşamada değiştirilmemelidir. Ayrıntılar `data/audit/ZERO_PATTERNS.csv` içindedir.

### 6.4 Deterministik bağımlılık

Tüm görevlerde ve tüm katılımcılarda:

```text
total_timeN = air_timeN + paper_timeN
```

Bu bir bütünlük doğrulamasıdır; aynı zamanda tam doğrusal bağımlılık yaratır. Daha sonraki doğrusal modelleme/özellik seçimi aşamasında üçlülerin birlikte kullanımı açıkça ele alınmalıdır. Bu aşamada hiçbir sütun silinmemiştir.

### 6.5 Resmî dokümantasyon tutarsızlıkları

- README, toplam 174 ve 89 hasta dedikten sonra “remaining 84” sağlıklı kişi yazar. CSV ve UCI sayfasına göre doğru sayı 85'tir.
- UCI web sayfası 451 “feature” bildirir; bunun 450 ölçüm + 1 `ID` olduğu CSV şemasından anlaşılmaktadır.
- UCI değişken tablosunda `disp_index` kategorik gösterilmesine rağmen CSV'de sürekli ondalıklı ölçümdür.
- README'de görev yönergeleri, birimler ve özellik formülleri yoktur.

## 7. Dağılımlar ve aykırı değerler

### Yöntem

Her bir sayısal özellik bağımsız olarak Tukey çitleriyle incelenmiştir: alt sınır `Q1 - 1,5×IQR`, üst sınır `Q3 + 1,5×IQR`. Bu keşifsel veri kalitesi taramasıdır; etiket bilgisi sınırların hesaplanmasında kullanılmamış, hiçbir gözlem silinmemiştir.

### Sonuçlar

| Ölçüt | Sonuç |
|---|---:|
| İncelenen sayısal hücre | 78.300 |
| IQR ile işaretlenen hücre | 4.295 (%5,49) |
| En az bir işaret taşıyan katılımcı | 174/174 |
| Katılımcı başına medyan işaret | 21 |
| Bir katılımcıdaki en yüksek işaret | 78 |
| Ortalama işaret, `P` | 34,04 |
| Ortalama işaret, `H` | 14,88 |
| `|skew| > 1` olan özellik | 328/450 |
| `|skew| > 2` olan özellik | 201/450 |
| En az bir sıfır içeren özellik | 78/450 |

En çok IQR işareti taşıyan özellikler: `max_y_extension5` (37), `num_of_pendown8` (35), `num_of_pendown22` (33), `max_x_extension5` (32) ve `mean_jerk_in_air13` (30). En yüksek aykırı hücre oranı görev 5'tedir (%8,59); ardından görev 4 (%7,79) ve görev 8 (%7,28) gelir.

Özellikle süre değişkenlerinde çok güçlü sağ çarpıklık vardır. Örneğin `air_time22` çarpıklığı 13,09'dur (medyan 4.742,5; maksimum 1.483.980). 450 boyutta her katılımcının en az bir tek değişkenli aykırı işaret alması beklenebilir; bu nedenle “174 aykırı katılımcı” şeklinde yorumlanmamalıdır. Hasta grubunda daha fazla işaret bulunması da hastalığa ait davranışsal heterojenliğin parçası olabilir; etikete bakarak temizlik yapmak hedef sızıntısı ve yanlılık doğurur.

Önerilen sonraki-aşama önlemleri (henüz uygulanmadı): fold içi robust/uygun ölçekleme, gerekirse önceden tanımlı dönüşümler, hassasiyet analizi ve aykırı değerleri otomatik silmeme. Tam özellik istatistikleri `data/audit/FEATURE_SUMMARY.csv`, görev özeti `data/audit/TASK_OUTLIER_SUMMARY.csv`, katılımcı özeti `data/audit/PARTICIPANT_OUTLIER_SUMMARY.csv` içindedir.

## 8. Ham veri varlığı

İndirilen resmî paket şunları içerir:

- İki özdeş CSV kopyası (`data.csv` ve iç arşivde `DARWIN.csv`).
- Bir RTF README.

Paket içinde `.png`, `.jpg`, `.tif`, `.svg`, ham koordinat dosyası, kalem basıncı zaman serisi veya zamana bağlı hareket kaydı bulunmamaktadır. Dolayısıyla bu UCI dağıtımı ham el yazısı verisi değil, ham çevrim içi kalem sinyallerinden önceden çıkarıldığı anlaşılan 450 özet sayısal özellikten oluşur. Ham sinyaller olmadan yeni görüntü/sekans temsilleri üretmek veya özellik çıkarımını yeniden yapmak mümkün değildir.

## 9. Sınıflandırma çalışmalarında kullanılabilirlik

### Güçlü yönler

- İkili hedef açık ve sınıflar yaklaşık dengelidir.
- Katılımcı başına tek satır olduğundan aynı kişinin birden fazla satırla katlar arasında sızması görünmemektedir.
- Eksik değer, yinelenen satır ve sabit sütun yoktur.
- Görev grupları sütun adlarından güvenilir biçimde ayrılabilir; görev bazlı analiz teknik olarak mümkündür.
- Aynı 18 özellik tüm 25 görevde mevcuttur.

### Sınırlılıklar ve riskler

- `n=174`, `p=450`: örnek sayısından çok özellik vardır; aşırı uyum ve kararsız özellik seçimi riski yüksektir.
- Kimlik ve satır sırası sınıfı kodlar; yanlışlıkla kullanılırsa yapay biçimde kusursuz sonuç verebilir.
- Çok sayıda sağa çarpık ve IQR-aykırı değer vardır; klasik ölçekleme ve doğrusal varsayımlar dikkat ister.
- Bazı görevlerde yapısal sıfır örüntüleri bulunur; anlamı resmî metaveride açıklanmamıştır.
- `total_time`, `air_time` ve `paper_time` arasında kesin doğrusal bağımlılık vardır.
- Yaş, cinsiyet, eğitim, hastalık şiddeti, merkez/cihaz gibi olası karıştırıcı değişkenler CSV'de bulunmaz; alt grup adaleti ve dış geçerlik değerlendirilemez.
- Görevlerin semantik yönergeleri ve ölçüm birimleri paket içinde yoktur.
- Tek veri kümesi ve hazır özellikler, klinik kullanım veya erken tanı genellenebilirliği iddiası için yeterli değildir.

### Son değerlendirme

DARWIN, yöntem geliştirme ve kontrollü karşılaştırmalı sınıflandırma araştırması için **koşullu olarak kullanılabilir**. Güvenilir bir değerlendirme için `ID` kesinlikle dışlanmalı; tüm ön işleme/özellik seçimi/hiperparametre ayarı eğitim katları içinde tutulmalı; küçük örneklem nedeniyle stratified nested cross-validation ve belirsizlik/güven aralığı raporlaması tercih edilmelidir. Bu ilkeler AŞAMA 3 için yalnızca hazırlık notudur; bu aşamada hiçbir model veya doğrulama deneyi çalıştırılmamıştır.

## 10. Yeniden üretilebilirlik ve üretilen dosyalar

Denetimi yeniden çalıştırmak için proje kökünde:

```powershell
python scripts\audit_dataset.py
```

Betik temel şema ve bütünlük beklentilerini `assert` ifadeleriyle doğrular; kritik bir uyumsuzlukta sıfır olmayan çıkış üretir.

| Dosya | Amaç |
|---|---|
| `scripts/audit_dataset.py` | Bütünlük, şema, dağılım, sıfır örüntüsü ve aykırı değer denetimi |
| `data/audit/audit_summary.json` | Makinece okunabilir ana sonuçlar ve SHA-256 değerleri |
| `data/audit/DATA_DICTIONARY.csv` | 25×18 görev bazlı sütun veri sözlüğü |
| `data/audit/FEATURE_SUMMARY.csv` | Her özellik için dağılım ve IQR özeti |
| `data/audit/TASK_OUTLIER_SUMMARY.csv` | Her görev için IQR-aykırı değer özeti |
| `data/audit/PARTICIPANT_OUTLIER_SUMMARY.csv` | Katılımcı bazlı IQR işaret sayıları |
| `data/audit/ZERO_PATTERNS.csv` | Sıfır ölçüm örüntülerinin ayrıntısı |

## 11. Aşama sınırı

AŞAMA 1 tamamlanmıştır. Literatür araştırmasına, baseline model eğitimine, özellik seçimine, özgün model tasarımına veya ablasyona geçilmemiştir. Sonraki aşama için araştırmacı onayı beklenmektedir.
