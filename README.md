🔥 RGB–Termal Füzyon ile Orman Yangını Erken Tespit Sistemi (FF-EWS)

Bu proje, RGB kamera ve termal kamera verilerini kullanarak erken aşamada orman yangını tespiti yapmayı amaçlayan yapay zekâ tabanlı bir sistemdir.

Sistem, iki farklı sensörden elde edilen verileri ayrı ayrı analiz eder ve karar seviyesinde (decision-level fusion) birleştirerek daha güvenilir sonuç üretir.

Bu yaklaşım sayesinde yanlış alarmlar azaltılır ve erken yangın tespiti mümkün hale gelir.



📌 Proje Amacı

Orman yangınları çoğu zaman geç fark edildiği için büyük zararlar oluşur.
Bu proje şu hedeflerle geliştirilmiştir:

🔥 Yangın ve dumanı erken aşamada tespit etmek

🌡 Termal kamera ile sıcaklık anomalilerini algılamak

📷 RGB kamera ile duman ve alev görsel özelliklerini tespit etmek

🤖 Yapay zekâ ile akıllı karar mekanizması oluşturmak

🛰 Edge cihazlarda gerçek zamanlı çalışabilen sistem geliştirmek



🧠 Sistem Mimarisi

Sistem üç ana bileşenden oluşur:


1️⃣ RGB Görüntü Analizi

RGB kamera görüntüleri kullanılarak:

Duman tespiti

Alev tespiti

Görsel yangın belirtileri

tespit edilir.


2️⃣ Termal Görüntü Analizi

Termal kamera kullanılarak:

Anormal sıcaklık bölgeleri

Sıcaklık artış trendleri

Yangına işaret eden termal anomaliler

tespit edilir.


3️⃣ Karar Seviyesinde Füzyon (Decision-Level Fusion)

RGB ve termal model çıktıları ayrı ayrı hesaplandıktan sonra:

RGB Model Çıktısı
        │
        │
        ├──► Karar Füzyonu ► Nihai Yangın Kararı
        │
Termal Model Çıktısı

Bu aşamada:

Her iki modelin tahmin sonuçları

Güven skorları

Yangın olasılık değerleri

birleştirilerek son karar oluşturulur.

Bu yöntem:

✔ yanlış alarmı azaltır
✔ farklı çevre koşullarında daha güvenilir çalışır


📊 Kullanılan Veri Seti

Projede FLAME-3 Forest Fire Dataset kullanılmıştır.

Veri seti:

RGB görüntüler

Termal görüntüler

Yangın / duman anotasyonları

içermektedir.


⚙️ Kullanılan Teknolojiler

Python

PyTorch

OpenCV

NumPy

Deep Learning Models (CNN)

Edge AI

📂 Proje Yapısı
FF-EWS
│
├── dataset
│   ├── rgb
│   ├── thermal
│
├── models
│   ├── rgb_model
│   ├── thermal_model
│
├── fusion
│   ├── decision_fusion.py
│
├── inference
│   ├── detect_fire.py
│
└── README.md
🚀 Gelecek Geliştirmeler

Planlanan geliştirmeler:

🔍 UAV / Drone entegrasyonu

🗺 Yangın haritalama (GIS entegrasyonu)

⚡ Edge cihazlarda optimizasyon

🤖 Daha gelişmiş füzyon algoritmaları

🎓 Proje Türü

Bu çalışma:
Kocaeli Üniversitesi
Elektronik ve Haberleşme Mühendisliği Mühendislik Tasarımı-3 Projesi kapsamında yapılmıştır detaylı rapora aşağıdaki linkten ulaşabilirsiniz

https://docs.google.com/document/d/1jyBQHnW1kirSYHOaaGOZ6vzvkMJOypQd8CQqR9HIeOE/edit?tab=t.0
