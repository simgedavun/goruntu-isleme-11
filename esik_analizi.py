import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ortak import cikti, gri_oku, json_oku, veri
from sayac import kare_bazli_degerlendir, videoda_say

VIDEO = "konveyor_zor.mp4"
cevap = json_oku("konveyor_zor_dogru_cevap.json")
kareler = json_oku("konveyor_zor_kare_kutulari.json")["kareler"]
N_HEDEF = cevap["cizgiyi_gecen_hedef_parca"]

def gecis_turu(kare, cx, cy):
    adaylar = [(abs(o["merkez_xy"][0] - cx) + abs(o["merkez_xy"][1] - cy), o["tur"])
               for o in kareler[kare]]
    return min(adaylar)[1] if adaylar else "?"

def tara(tpl, esikler, etiket):
    satirlar = []
    for e in esikler:
        sayim, _, tespit = videoda_say(VIDEO, tpl, e)
        turler = [gecis_turu(*g) for g in videoda_say.son_gecis_detay]
        n_h, n_s, n_x = turler.count("hedef"), turler.count("square"), turler.count("hex")
        TP, FN, FP = kare_bazli_degerlendir(tespit, "konveyor_zor_kare_kutulari.json", tpl)
        satirlar.append(dict(esik=e, sayim=sayim, hedef=n_h, pul=n_s, somun=n_x,
                             kacan=N_HEDEF - n_h, TP=TP, FN=FN, FP=FP))
        print(f"{etiket:<16}{e:>6.3f}{sayim:>7}{n_h:>7}{N_HEDEF - n_h:>7}{n_s:>6}{n_x:>7}"
              f"{100 * TP / max(TP + FN, 1):>10.1f}{FP['square']:>9}{FP['hex']:>8}{FP['arka plan']:>9}"
              f"   {'DOĞRU' if (n_h == N_HEDEF and sayim == N_HEDEF) else ''}")
    return satirlar

BASLIK = (f"{'şablon':<16}{'eşik':>6}{'sayım':>7}{'hedef':>7}{'kaçan':>7}{'pul':>6}{'somun':>7}"
          f"{'kare duy.%':>10}{'FP pul':>9}{'FP som.':>8}{'FP diğer':>9}")

tpl = gri_oku("sablon_konveyor.png")
print(f"Doğru cevap: {N_HEDEF} hedef ({cevap['cizgiyi_gecen_diger_parca']} pul/somun sayılmamalı)\n")
print(BASLIK)
ana = tara(tpl, np.round(np.arange(0.50, 0.901, 0.05), 2), "sablon_konveyor")
print("\nİnce tarama (geçiş bölgeleri):")
print(BASLIK)
ince = tara(tpl, [0.58, 0.59, 0.71, 0.72, 0.87, 0.88, 0.89], "sablon_konveyor")

h, w = tpl.shape
cap = cv2.VideoCapture(veri(VIDEO))
tpl_f = gri_oku("sablon_parca.png")
hf, wf = tpl_f.shape
dagilim = {"konveyor": {}, "fikstur": {}}
for k in range(len(kareler)):
    ok, fr = cap.read()
    g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    for ad, t, (th, tw) in (("konveyor", tpl, (h, w)), ("fikstur", tpl_f, (hf, wf))):
        s = cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED)
        for o in kareler[k]:
            x0 = int(round(o["merkez_xy"][0])) - tw // 2
            y0 = int(round(o["merkez_xy"][1])) - th // 2
            if 4 <= x0 and x0 + tw + 4 <= g.shape[1]:
                dagilim[ad].setdefault(o["tur"], []).append(s[y0 - 4:y0 + 5, x0 - 4:x0 + 5].max())
print("\nNesne türüne göre TM_CCOEFF_NORMED skoru (nesnenin üzerindeki en iyi değer):")
for ad in dagilim:
    for tur, a in dagilim[ad].items():
        a = np.array(a)
        print(f"  şablon={ad:<9} {tur:<7} min={a.min():.3f}  %5={np.percentile(a, 5):.3f}  "
              f"medyan={np.median(a):.3f}  maks={a.max():.3f}")

print("\nFikstür şablonu (sablon_parca.png) videoda:")
print(BASLIK)
fik = tara(tpl_f, [0.5, 0.6, 0.7, 0.8], "sablon_parca")

fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))
tum = sorted(ana + ince, key=lambda r: r["esik"])
e = [r["esik"] for r in tum]
ax[0].plot(e, [r["sayim"] for r in tum], "k-o", label="toplam sayım")
ax[0].plot(e, [r["hedef"] for r in tum], "g-s", label="sayılan hedef")
ax[0].plot(e, [r["pul"] + r["somun"] for r in tum], "r-^", label="yanlışlıkla sayılan pul+somun")
ax[0].axhline(N_HEDEF, color="g", ls=":", label=f"doğru cevap = {N_HEDEF}")
ax[0].axvspan(0.72, 0.87, color="g", alpha=.1, label="güvenli eşik aralığı")
ax[0].set_xlabel("eşik"); ax[0].set_ylabel("adet"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
ax[0].set_title("konveyor_zor: eşik - sayım")
renk = {"hedef": "green", "square": "orange", "hex": "red"}
for tur, a in dagilim["konveyor"].items():
    ax[1].hist(a, bins=40, alpha=.6, color=renk[tur], label=f"{tur} (sablon_konveyor)")
for tur, a in dagilim["fikstur"].items():
    ax[1].hist(a, bins=40, alpha=.35, color=renk[tur], hatch="//", histtype="stepfilled",
               label=f"{tur} (sablon_parca)")
ax[1].set_xlabel("TM_CCOEFF_NORMED skoru"); ax[1].set_ylabel("kare sayısı")
ax[1].legend(fontsize=7); ax[1].set_title("Nesne türüne göre skor dağılımı")
plt.tight_layout(); plt.savefig(cikti("odev5_esik_analizi.png"), dpi=100)

cap = cv2.VideoCapture(veri(VIDEO)); cap.set(cv2.CAP_PROP_POS_FRAMES, 300)
_, fr = cap.read()
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), gridspec_kw=dict(width_ratios=[1, 1, 3]))
ax[0].imshow(tpl, cmap="gray", vmin=0, vmax=255); ax[0].set_title("sablon_konveyor (66x66)")
ax[1].imshow(tpl_f, cmap="gray", vmin=0, vmax=255); ax[1].set_title("sablon_parca (68x68)")
ax[2].imshow(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)); ax[2].set_title("konveyor_zor, kare 300")
for a in ax: a.axis("off")
plt.tight_layout(); plt.savefig(cikti("odev5_sablon_karsilastirma.png"), dpi=100)
print("\nGrafikler: odev5_esik_analizi.png, odev5_sablon_karsilastirma.png")