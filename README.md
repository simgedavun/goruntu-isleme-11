# Görüntü İşleme – Şablon Eşleştirme (Template Matching) Ödevi

Python 3.9 · OpenCV · NumPy · Matplotlib

## Klasör yapısı

| Dosya | İçerik |
|---|---|
| `tek_parca.py` | Soru 1 – altı `matchTemplate` yöntemi |
| `doluluk.py` | Soru 2 – eşik + `cv2.dnn.NMSBoxes` ile fikstür doluluk kontrolü |
| `kendi_fonksiyonlar.py` | Soru 3 – NumPy ile `my_ssd` ve `my_ncc` |
| `video_sayim.py` | Soru 4 – konveyör videolarında parça sayımı |
| `esik_analizi.py` | Soru 5 – eşik taraması ve fikstür şablonu deneyi |
| `ortak.py` | Ortak fonksiyonlar (dosya okuma, eşik + NMS) |
| `sayac.py` | Videoda tespit, takip ve x = 480 çizgisinden geçiş sayımı |
| `gorsellestirme.py` | Sayaçlı çıktı videosunun çizimi |
| `template_matching_veri_seti/` | Ders verisi (görüntüler, videolar, doğru cevap dosyaları) |
| `odev1_...` – `odev5_...` | Kodların ürettiği görseller ve videolar |

## Çalıştırma

```bash
pip3 install opencv-python numpy matplotlib
python3 tek_parca.py
python3 doluluk.py
python3 kendi_fonksiyonlar.py   # ~20 sn
python3 video_sayim.py          # ~1 dk
python3 esik_analizi.py         # 5–10 dk (zor video 20 kez işlenir)
```

---

## Soru 1 – Fikstürde tek parça bulma

`fikstur_A` üzerinde `sablon_parca.png` altı yöntemle arandı. En iyi konum `cv2.minMaxLoc` ile alındı: SQDIFF yöntemlerinde minimum, diğerlerinde maksimum. Karşılaştırma için aynı deney `fikstur_B` üzerinde de yapıldı.

Çıktılar: `odev1_fikstur_A_alti_yontem.png`, `odev1_fikstur_B_alti_yontem.png` (üst satır skor haritaları, alt satır bulunan konum).

| Yöntem | fikstur_A | fikstur_B |
|---|---|---|
| TM_SQDIFF | Doğru (100, 430) | Doğru (540, 320) |
| TM_SQDIFF_NORMED | Doğru (100, 430) | Doğru (540, 320) |
| TM_CCORR | Doğru (430, 210) | **Yanlış (580, 281)**: iki parçanın arası |
| TM_CCORR_NORMED | Doğru (100, 320) | Doğru (540, 320) |
| TM_CCOEFF | Doğru (210, 210) | Doğru (540, 210) |
| TM_CCOEFF_NORMED | Doğru (100, 430) | Doğru (540, 320) |

**Yorum:**
- `fikstur_A` temiz ışıklı ve 20 aynı parça içerdiği için altı yöntem de bir doğru parça buldu. Farklar skor haritalarında görülüyor.
- **TM_CCORR** ortalamayı çıkarmaz ve normalize etmez; skor, pencerenin parlaklığıyla büyür. A'da tüm parçalar eşit parlak olduğu için şans eseri doğru çıktı. B'deki eğimli ışıkta en parlak bölgeye, iki parçanın arasına düştü.
- **TM_SQDIFF / SQDIFF_NORMED** piksel değerlerini doğrudan karşılaştırdığı için ışığa duyarlıdır. En iyi konumu buldular, ama B'de soldaki karanlık doğru parçalar sağdaki boş ceplerden kötü skor alıyor.
- **TM_CCORR_NORMED** her yerde 0,9–1,0 arası skor verir. Boş, eğik ve kusurlu cepleri doğru parçalardan zor ayırır.
- **TM_CCOEFF** ortalamayı çıkarır ama skoru kontrasta bağlıdır.
- **TM_CCOEFF_NORMED** hem ortalamayı çıkarır hem standart sapmaya böler. Doğru parçalar 0,93–0,99, boş cepler yaklaşık 0,05, ters parça 0,50 alır. En güvenilir yöntem budur.

---

## Soru 2 – Fikstür doluluk kontrolü

`TM_CCOEFF_NORMED` skor haritasına eşik ve `cv2.dnn.NMSBoxes` uygulandı. Tespitler 4 × 6 cep ızgarasıyla eşleştirildi. Her cep şu kurallarla sınıflandırıldı:
- **boş**: içi koyu ve düz.
- **doğru / ters-eğik**: tespit var; cep döndürülerek parçanın açısı bulunur. Açı ±3° içindeyse doğru, değilse ters/eğik.
- **ters-eğik / kusurlu**: tespit yok. Döndürünce şablona uyuyorsa ters/eğik, hiçbir açıda uymuyorsa kusurlu.

Çıktılar: `odev2_fikstur_A_esik6.png`, `odev2_fikstur_A_esik8.png`, `odev2_fikstur_B_esik6.png`, `odev2_fikstur_B_esik8.png`, `odev2_fikstur_B_skor_dagilimi.png`.

| Fikstür | Eşik | Tespit | Doğru yönlü (bulunan / gerçek) | Cep doğruluğu |
|---|---|---|---|---|
| A | 0,6 | 20 | 20 / 20 | 24/24 |
| A | 0,8 | 20 | 20 / 20 | 24/24 |
| B | 0,6 | 19 | 18 / 17 | 23/24: (3,4) kusurlu parça "doğru" sayıldı |
| B | 0,8 | 18 | 17 / 17 | 24/24 |

Bulunan açılar: A (1,2) 89° (gerçek 90°); B (0,3) 6° (gerçek 6°), (2,2) 34° (gerçek 35°).

**0,6 ve 0,8 eşiklerinin fikstur_B'deki farkı:** Kusurlu parçanın (merkez deliği yok) skoru **0,683**'tür. Parçanın geri kalanı şablona uyduğu için tek bir deliğin eksikliği skoru çok az düşürür. 0,6 eşiği bu parçayı geçirir ve sistem onu "doğru" diye raporlar; kalite kontrolde bu en tehlikeli hata türüdür (yanlış kabul). 0,8 eşiği ise doğru parçaları (en düşük 0,931) geçirip kusurlu parçayı reddeder. 6° eğik parça 0,879 ile iki eşiği de geçer, çünkü şablon eşleştirme küçük dönmelere toleranslıdır. Bu yüzden tespit edilen parçalara ayrıca açı kontrolü uygulandı. `fikstur_A`'da iki eşik arasında fark yoktur.

---

## Soru 3 – Kendi eşleştirme fonksiyonlarımız

- `my_ssd_basit`, `my_ncc_basit`: formülün doğrudan uygulaması (kayan pencere).
- `my_ssd`, `my_ncc`: aynı formül; pencere toplamları integral görüntü, korelasyon NumPy FFT ile hesaplanır.

Çıktılar: `odev3_fark_haritalari.png`, `odev3_fikstur_B_ssd_ncc.png`.

| Fonksiyon | Karşılığı | En büyük fark | En iyi konum aynı |
|---|---|---|---|
| my_ssd | TM_SQDIFF | ~86 (değerler ~10⁷; milyonda 4) | evet |
| my_ncc | TM_CCOEFF_NORMED | ~0,00005 | evet |

Çalışma süresi (bir görüntü): basit sürüm 2–8 sn, hızlı sürüm ~30 ms, OpenCV ~5 ms.

**Piksel farkı:** Fark, OpenCV'nin float32, bizim float64 ile hesaplamamızdan doğan yuvarlama hatasıdır. **Süre:** Basit sürüm her konumda 68 × 68 çarpma yapar. Hızlı sürüm FFT ve integral görüntüyle yaklaşık 250 kat hızlanır. OpenCV ise C++, SIMD ve çok çekirdek kullandığı için yine daha hızlıdır.

**fikstur_B (eğimli ışık):**

| | Doğru parçaların skoru | 17 doğru parçayı yakalayan eşikte "doğru" sayılan yanlış cep |
|---|---|---|
| my_ssd | 269 – 4570 (değişim %82) | **3/7** (6° eğik, 35° eğik, kusurlu) |
| my_ncc | 0,931 – 0,960 (değişim %1) | **0/7** |

Ceplerin ortalama parlaklığı soldan sağa 70'ten 114'e çıkıyor. Eğimli ışık bir pencerenin parlaklığını kaydırır ve kontrastını değiştirir. **SSD** piksel değerlerini doğrudan çıkardığı için bundan etkilenir: karanlık taraftaki doğru parçalar, aydınlık taraftaki hatalı parçalardan daha kötü skor alır. **NCC** pencerenin ortalamasını çıkararak parlaklık kaymasını, standart sapmaya bölerek kontrast farkını yok eder; yalnızca şekli karşılaştırır. Bu yüzden eğimli ışıkta **NCC daha dayanıklıdır**.

---

## Soru 4 – Videoda parça sayımı

Her karede `sablon_konveyor.png` ile `TM_CCOEFF_NORMED` (eşik 0,80) ve NMS uygulandı. Parçalar basit bir takip ile kareden kareye izlendi; bir sonraki konum, bant hızına göre 6 px sağda tahmin edildi. Bir parçanın merkezi x = 480 çizgisini soldan sağa geçtiğinde bir kez sayıldı.

Çıktılar: `odev4_konveyor_kolay_sayac.mp4`, `odev4_konveyor_zor_sayac.mp4`. Videonun sağındaki panelde sayaç, son geçişler ve sayım-zaman grafiği; videoda ise reddedilen pul ve somunlar (gri kutu, skoruyla) görülür.

| Video | Bulunan | Doğru cevap | Geçiş kareleri | Kare bazlı tespit |
|---|---|---|---|---|
| konveyor_kolay | **19** | 19 | 18'i aynı karede, 1'i 1 kare erken | 2765 doğru, 0 kaçan, 0 yanlış |
| konveyor_zor | **14** | 14 | 13'ü aynı karede, 1'i 1 kare erken | 2128 doğru, 0 kaçan, 0 yanlış |

Zor videoda çizgiden geçen 4 kare pul ve 3 altıgen somunun hiçbiri sayılmadı. 1 karelik fark, tespit merkezinin piksele yuvarlanmasından kaynaklanır.

---

## Soru 5 – Eşik ve şablon analizi

Doğru cevap: 14 hedef; 7 pul/somun sayılmamalı. Çıktılar: `odev5_esik_analizi.png`, `odev5_sablon_karsilastirma.png`.

| Eşik | Sayım | Sayılan hedef | Kaçan hedef | Sayılan kare pul | Sayılan somun |
|---|---|---|---|---|---|
| 0,50 | 21 | 14 | 0 | 4 | 3 |
| 0,55 | 21 | 14 | 0 | 4 | 3 |
| 0,58 | 21 | 14 | 0 | 4 | 3 |
| 0,59 | 19 | 14 | 0 | 4 | 1 |
| 0,60 | 18 | 14 | 0 | 4 | 0 |
| 0,65 | 18 | 14 | 0 | 4 | 0 |
| 0,70 | 18 | 14 | 0 | 4 | 0 |
| 0,71 | **14** | 14 | 0 | 0 | 0 |
| 0,72 | **14** | 14 | 0 | 0 | 0 |
| 0,75 | **14** | 14 | 0 | 0 | 0 |
| 0,80 | **14** | 14 | 0 | 0 | 0 |
| 0,85 | **14** | 14 | 0 | 0 | 0 |
| 0,87 | **14** | 14 | 0 | 0 | 0 |
| 0,88 | **14** | 14 | 0 | 0 | 0 |
| 0,89 | 10 | 10 | 4 | 0 | 0 |
| 0,90 | 10 | 10 | 4 | 0 | 0 |

Nesnelerin üzerindeki skorlar: hedef 0,874–0,980; kare pul 0,700–0,714; altıgen somun 0,579–0,596.

- **Somunlar** 0,59 ve altında sayılmaya başlıyor.
- **Kare pullar** 0,70 ve altında sayılmaya başlıyor. Ortası delikli, açık renkli olduğu için hedefe en çok benzeyen nesnedir.
- **Hedefler** 0,89'da kaçmaya başlıyor. ±10° dönmüş hedeflerin skoru 0,874'e kadar düşüyor.
- Doğru sayım **0,71–0,88** aralığında. Soru 4'te iki tarafa da pay bırakan **0,80** kullanıldı.

**Fikstür şablonu (`sablon_parca.png`) videoda:**

| Eşik | Sayım | Kaçan hedef |
|---|---|---|
| 0,5 | 14 | 0 |
| 0,6 | 14 | 0 |
| 0,7 | 7 | 7 |
| 0,8 | 0 | 14 |

Aynı parçanın skoru 0,87–0,98'den **0,61–0,74**'e düşüyor. Çok düşük bir eşikle hâlâ sayılabiliyor, ama 0,7'de hedeflerin yarısı kaçıyor ve 0,8'de hiçbir parça bulunamıyor.

**Şablon neden arandığı sahneden kırpılmalı?** Şablon eşleştirme piksel piksel karşılaştırma yapar ve şablonun içinde parçanın arkasındaki zemin de vardır. Fikstür şablonunda parça gri metal bir cebin içinde, videoda ise koyu bandın üzerindedir. Boyut (68 ile 66 piksel), ışık, bulanıklık ve video sıkıştırması da farklıdır. NCC parlaklık ve kontrast farkını telafi edebilir, ama arka plan, ölçek ve doku farkını telafi edemez; bu yüzden skor düşer. Aynı kameradan, aynı ölçekte ve aynı arka planla kırpılan şablonda (`sablon_konveyor.png`) doğru parçalar yaklaşık 0,95 alır ve eşik seçimi kolaylaşır.