import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ortak import cikti, gri_oku, json_oku

def my_ssd_basit(img, tpl):
    I = img.astype(np.float64); T = tpl.astype(np.float64)
    h, w = T.shape
    pencere = sliding_window_view(I, (h, w))
    out = np.empty(pencere.shape[:2])
    for y in range(out.shape[0]):
        out[y] = ((pencere[y] - T) ** 2).sum(axis=(1, 2))
    return out

def my_ncc_basit(img, tpl):
    I = img.astype(np.float64); T = tpl.astype(np.float64)
    h, w = T.shape
    Tz = T - T.mean()
    Tn = np.sqrt((Tz ** 2).sum())
    pencere = sliding_window_view(I, (h, w))
    out = np.empty(pencere.shape[:2])
    for y in range(out.shape[0]):
        P = pencere[y] - pencere[y].mean(axis=(1, 2), keepdims=True)
        pay = (P * Tz).sum(axis=(1, 2))
        payda = np.sqrt((P ** 2).sum(axis=(1, 2))) * Tn
        out[y] = pay / np.maximum(payda, 1e-9)
    return out

def _pencere_toplami(A, h, w):
    S = np.zeros((A.shape[0] + 1, A.shape[1] + 1))
    S[1:, 1:] = A.cumsum(0).cumsum(1)
    return S[h:, w:] - S[:-h, w:] - S[h:, :-w] + S[:-h, :-w]

def _korelasyon(I, T):
    H, W = I.shape; h, w = T.shape
    fh, fw = H + h - 1, W + w - 1
    F = np.fft.rfft2(I, (fh, fw)) * np.fft.rfft2(T[::-1, ::-1], (fh, fw))
    return np.fft.irfft2(F, (fh, fw))[h - 1:H, w - 1:W]

def my_ssd(img, tpl):
    I = img.astype(np.float64); T = tpl.astype(np.float64)
    h, w = T.shape

    return _pencere_toplami(I * I, h, w) - 2 * _korelasyon(I, T) + (T * T).sum()

def my_ncc(img, tpl):
    I = img.astype(np.float64); T = tpl.astype(np.float64)
    h, w = T.shape; n = h * w
    Tz = T - T.mean()
    pay = _korelasyon(I, Tz)
    s1 = _pencere_toplami(I, h, w)
    s2 = _pencere_toplami(I * I, h, w)
    var_I = np.maximum(s2 - s1 * s1 / n, 0)
    return pay / np.maximum(np.sqrt(var_I * (Tz ** 2).sum()), 1e-9)

def sure(f, *a, tekrar=3):
    en_iyi = 1e9
    for _ in range(tekrar):
        t = time.perf_counter(); r = f(*a); en_iyi = min(en_iyi, time.perf_counter() - t)
    return r, en_iyi * 1000

if __name__ == "__main__":
    tpl = gri_oku("sablon_parca.png")
    h, w = tpl.shape

    print("=== OpenCV ile karşılaştırma (fikstur_A ve fikstur_B, 750x530, şablon 68x68) ===")
    print(f"{'görüntü':<11}{'fonksiyon':<15}{'karşılığı':<18}{'maks |fark|':>13}{'ort |fark|':>12}"
          f"{'göreli maks':>13}{'süre (ms)':>11}{'OpenCV (ms)':>13}{'en iyi konum aynı':>19}")
    for ad in ("A", "B"):
        img = gri_oku(f"fikstur_{ad}.png")
        ref_ssd, t_cv_ssd = sure(cv2.matchTemplate, img, tpl, cv2.TM_SQDIFF)
        ref_ncc, t_cv_ncc = sure(cv2.matchTemplate, img, tpl, cv2.TM_CCOEFF_NORMED)
        for ad_f, f, ref, ref_ad, t_cv, sq in [
            ("my_ssd_basit", my_ssd_basit, ref_ssd, "TM_SQDIFF", t_cv_ssd, True),
            ("my_ssd", my_ssd, ref_ssd, "TM_SQDIFF", t_cv_ssd, True),
            ("my_ncc_basit", my_ncc_basit, ref_ncc, "TM_CCOEFF_NORMED", t_cv_ncc, False),
            ("my_ncc", my_ncc, ref_ncc, "TM_CCOEFF_NORMED", t_cv_ncc, False)]:
            out, t = sure(f, img, tpl, tekrar=1 if "basit" in ad_f else 3)
            fark = np.abs(out - ref)
            konum = (np.unravel_index(out.argmin() if sq else out.argmax(), out.shape) ==
                     np.unravel_index(ref.argmin() if sq else ref.argmax(), ref.shape))
            print(f"fikstur_{ad:<3}{ad_f:<15}{ref_ad:<18}{fark.max():>13.4g}{fark.mean():>12.3g}"
                  f"{fark.max() / np.abs(ref).max():>13.2e}{t:>11.1f}{t_cv:>13.2f}{'evet' if konum else 'hayır':>19}")

    img = gri_oku("fikstur_A.png")
    fig, ax = plt.subplots(2, 3, figsize=(16, 7))
    for r, (my, ref_m, ad) in enumerate([(my_ssd(img, tpl), cv2.matchTemplate(img, tpl, cv2.TM_SQDIFF), "SSD"),
                                         (my_ncc(img, tpl), cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED), "NCC")]):
        for c, (m, t) in enumerate([(my, f"my_{ad.lower()}"), (ref_m, "OpenCV"), (np.abs(my - ref_m), "|fark|")]):
            im = ax[r, c].imshow(m, cmap="jet" if c < 2 else "magma")
            ax[r, c].set_title(f"{ad}: {t}"); ax[r, c].axis("off"); plt.colorbar(im, ax=ax[r, c], shrink=.8)
    plt.tight_layout(); plt.savefig(cikti("odev3_fark_haritalari.png"), dpi=100); plt.close()

    img = gri_oku("fikstur_B.png")
    cepler = json_oku("fikstur_B_dogru_cevap.json")["cepler"]
    S = my_ssd(img, tpl) / (h * w)
    N = my_ncc(img, tpl)

    def cep(m, c, minimum):
        x, y = c["merkez_xy"][0] - w // 2, c["merkez_xy"][1] - h // 2
        p = m[y - 3:y + 4, x - 3:x + 4]
        return p.min() if minimum else p.max()

    dogru = [c for c in cepler if c["durum"] == "dolu" and "aci_derece" not in c]
    yanlis = [c for c in cepler if c not in dogru]
    print("\n=== fikstur_B: eğimli ışıkta ayırt edicilik ===")
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    for i, (ad, m, minimum) in enumerate([("my_ssd (piksel başına)", S, True), ("my_ncc", N, False)]):
        d = np.array([cep(m, c, minimum) for c in dogru])
        y = np.array([cep(m, c, minimum) for c in yanlis])

        if minimum:
            esik = d.max(); kacak = int((y <= esik).sum())
        else:
            esik = d.min(); kacak = int((y >= esik).sum())
        print(f"{ad:<24} doğru parçalar: {d.min():.3g} .. {d.max():.3g}  (değişim katsayısı %{100 * d.std() / abs(d.mean()):.0f})")
        print(f"{'':<24} 17 doğru parçanın hepsini yakalayan eşik = {esik:.3g} -> bu eşikte {kacak}/7 yanlış cep de 'doğru' sayılır")
        for c in yanlis:
            print(f"{'':<26}({c['satir']},{c['sutun']}) {c['durum']}{c.get('aci_derece', '')}: {cep(m, c, minimum):.3g}")
        ax[i].scatter([c["merkez_xy"][0] for c in dogru], d, c="green", label="doğru parça")
        ax[i].scatter([c["merkez_xy"][0] for c in yanlis], y, c="red", marker="x", s=70, label="boş/eğik/kusurlu")
        ax[i].axhline(esik, color="k", ls="--", label="tüm doğruları yakalayan eşik")
        ax[i].set_xlabel("cep x konumu (soldan sağa ışık değişiyor)"); ax[i].set_title(ad)
        ax[i].legend(fontsize=8); ax[i].grid(alpha=.3)
    ax[0].set_ylabel("skor (SSD: küçük=iyi, NCC: büyük=iyi)")
    plt.suptitle("fikstur_B: SSD skoru ışığa göre kayıyor, NCC sabit kalıyor")
    plt.tight_layout(); plt.savefig(cikti("odev3_fikstur_B_ssd_ncc.png"), dpi=100); plt.close()

    print("\nCeplerin ortalama parlaklığı (doğru parçalar), sütun 0 -> 5:",
          [round(float(np.mean([img[c['merkez_xy'][1] - 30:c['merkez_xy'][1] + 30,
                                    c['merkez_xy'][0] - 30:c['merkez_xy'][0] + 30].mean()
                                for c in dogru if c["sutun"] == s])), 1) for s in range(6)])
    print("Şablonun ortalama parlaklığı:", round(float(tpl.mean()), 1))