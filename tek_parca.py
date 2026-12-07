import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ortak import YONTEMLER, cikti, gri_oku, json_oku

tpl = gri_oku("sablon_parca.png")
h, w = tpl.shape
SQ = (cv2.TM_SQDIFF, cv2.TM_SQDIFF_NORMED)

def cep_skoru(skor, merkez, yontem):
    x, y = merkez[0] - w // 2, merkez[1] - h // 2
    p = skor[max(y - 3, 0):y + 4, max(x - 3, 0):x + 4]
    return p.min() if yontem in SQ else p.max()

def calistir(goruntu_adi, cevap_adi):
    img = gri_oku(goruntu_adi)
    cepler = json_oku(cevap_adi)["cepler"]
    dogru = [c for c in cepler if c["durum"] == "dolu" and "aci_derece" not in c]
    diger = [c for c in cepler if c not in dogru]

    fig, axes = plt.subplots(2, 6, figsize=(24, 7))
    renkli = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    print(f"\n=== {goruntu_adi} ===")
    print(f"{'Yöntem':<18}{'Bulunan merkez':<16}{'Skor':>11}  {'Sonuç':<7}"
          f"{'doğru parçalar':>22}{'en yakın yanlış cep':>22}")
    for i, (ad, yontem) in enumerate(YONTEMLER.items()):
        skor = cv2.matchTemplate(img, tpl, yontem)
        min_v, max_v, min_loc, max_loc = cv2.minMaxLoc(skor)

        loc, deger = (min_loc, min_v) if yontem in SQ else (max_loc, max_v)
        merkez = (loc[0] + w // 2, loc[1] + h // 2)
        ok = any(abs(merkez[0] - c["merkez_xy"][0]) <= 10 and
                 abs(merkez[1] - c["merkez_xy"][1]) <= 10 for c in dogru)

        d = [cep_skoru(skor, c["merkez_xy"], yontem) for c in dogru]
        y = [cep_skoru(skor, c["merkez_xy"], yontem) for c in diger]
        en_iyi_yanlis = min(y) if yontem in SQ else max(y)
        print(f"{ad:<18}{str(merkez):<16}{deger:>11.4g}  {'DOĞRU' if ok else 'YANLIŞ':<7}"
              f"{f'[{min(d):.3g}, {max(d):.3g}]':>22}{en_iyi_yanlis:>22.3g}")

        goster = renkli.copy()
        cv2.rectangle(goster, loc, (loc[0] + w, loc[1] + h),
                      (0, 200, 0) if ok else (0, 0, 255), 3)
        axes[0, i].imshow(skor, cmap="jet")
        axes[0, i].plot(loc[0], loc[1], "w+", ms=16, mew=2)
        axes[0, i].set_title(ad, fontsize=11)
        axes[0, i].axis("off")
        axes[1, i].imshow(cv2.cvtColor(goster, cv2.COLOR_BGR2RGB))
        axes[1, i].set_title(f"{'DOĞRU' if ok else 'YANLIŞ'}  merkez={merkez}",
                             color="green" if ok else "red", fontsize=10)
        axes[1, i].axis("off")

    fig.suptitle(f"Ödev 1 - {goruntu_adi}: üst satır skor haritası "
                 f"(SQDIFF'te koyu=iyi, diğerlerinde açık=iyi), alt satır bulunan konum")
    plt.tight_layout()
    yol = cikti(f"odev1_{goruntu_adi.replace('.png', '')}_alti_yontem.png")
    plt.savefig(yol, dpi=100)
    plt.close(fig)
    print("Kaydedildi:", yol)

calistir("fikstur_A.png", "fikstur_A_dogru_cevap.json")
calistir("fikstur_B.png", "fikstur_B_dogru_cevap.json")