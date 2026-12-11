# Literatürle Uyumlu İyimser / Best-Seed Senaryosu

## Ana sonuç değildir

Bu bölüm test sonucu görüldükten sonra en iyi bölümün seçilmesinin oluşturduğu iyimser üst sınırı gösterir. Model seçimi veya genelleme performansı olarak kullanılmaz.

### IEEE yöntemi — 100 adet 80/20 split

- Ortalama accuracy: 0,867 ± 0,053.
- Aralık: 0,714–0,971.
- Seed 11 ve 86: **0,9714 accuracy**, 1/35 hata, specificity 1,00.
- Yüz seedin yalnız ikisi %95'i geçti.

### TD-HiTAF — mevcut 50 held-out katın post-hoc maksimumu

- Ortalama fold accuracy: 0,919 ± 0,042.
- Aralık: 0,829–1,000.
- Repetition 4/fold 5 ve repetition 9/fold 1: **1,000 accuracy ve 1,000 AUC**.

Bu %100 değerler 35 kişilik tek katlardır. Ana raporda TD-HiTAF için yalnız bütün katılımcıları her tekrarda held-out kapsayan ortalama sonuç (accuracy 0,919; AUC yaklaşık 0,977) kullanılmalıdır.

