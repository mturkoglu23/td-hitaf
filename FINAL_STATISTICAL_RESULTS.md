# Final İstatistiksel Karşılaştırmalar

On tekrardaki held-out olasılıklar katılımcı başına ortalanmış; 174 kişi analiz birimi olarak kullanılmıştır. %95 aralıklar sınıf-korumalı 10.000 paired bootstrap, AUC p-değerleri 10.000 paired-swap permutation ile hesaplanmış ve Holm ile düzeltilmiştir.

| Karşılaştırıcı | ΔAUC TD−model | %95 bootstrap | Holm p | ΔAccuracy |
|---|---:|---:|---:|---:|
| Random Forest | +0,0346 | [+0,0157, +0,0580] | 0,0003 | +0,0517 |
| HiTAF-AD | +0,0131 | [+0,0041, +0,0247] | 0,0026 | +0,0057 |
| Tam CA-HiTAF | +0,0001 | [−0,0028, +0,0029] | 0,8756 | −0,0115 |

TD-HiTAF, Random Forest ve HiTAF'a karşı AUC bakımından desteklenen artış sağlamıştır. Tam CA-HiTAF ile AUC farkı yoktur; TD-HiTAF'ın savunulabilir avantajı daha sade mimaridir. Katılımcı-ortalama 0,5-eşik accuracy bakımından tam CA-HiTAF daha yüksektir; bu nedenle “bütün metriklerde üstün” iddiası kurulamaz.

Final modelin ortalama olasılıkta yanlış sınıflandırdığı 15 kişi çıkarıldığında hem TD-HiTAF hem CA-HiTAF AUC/accuracy 1,0 olmaktadır. Bu post-hoc sonuç performans iddiası değildir; hatanın küçük bir örtüşen katılımcı grubunda yoğunlaştığını gösteren duyarlılık analizidir.

