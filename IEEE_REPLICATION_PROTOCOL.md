# IEEE Access 2024 Replikasyon Protokolü

Hedef: Mitra & Rehman, DOI `10.1109/ACCESS.2024.3401104`.

Raporlanan yapı: IQR dış değerlerini mod ile değiştirme, z-score, korelasyon filtresi (450→337), RF/ExtraTrees için RFE, sırasıyla 250/200 özellik ve stacking. Makale final split seed, kesin hiperparametreler ve meta-modeli tam belirtmediğinden çalışma doğrulanabilir eşdeğer replikasyondur.

1. `paper_like_seed42`: preprocessing ve RFE tüm kohortta; stratified 80/20 seed 42. İyimser/sızıntılıdır.
2. `paper_like_100_seeds`: aynı full-data seçimle 100 adet 80/20 split; dağılım ve maksimum yalnız duyarlılık analizi.
3. `corrected_10x5`: IQR, korelasyon filtresi, scaling ve iki RFE yalnız outer-training içinde; 10×5 held-out değerlendirme.

Birincil bilimsel sonuç üçüncü protokoldür. İlk ikisi makaledeki %97,14 başlığının oluşma mekanizmasını incelemek içindir.

