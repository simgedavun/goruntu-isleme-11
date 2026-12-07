import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ortak import cikti, esik_nms, gri_oku, json_oku

tpl = gri_oku("sablon_parca.png")
h, w = tpl.shape
MERKEZLER = [(r, c, 100 + 110 * c, 100 + 110 * r) for r in range(4) for c in range(6)]

yy, xx = np.mgrid[:h, :w]
MASKE = ((xx - w // 2) ** 2 + (yy - h // 2) ** 2) <= (w // 2 - 6) ** 2

def ncc(a, b):
    a = a[MASKE].astype(np.float64); b = b[MASKE].astype(np.float64)
    a -= a.mean(); b -= b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))

def en_iyi_aci(img, cx, cy):
    yama = img[cy - h // 2 - 4:cy + h // 2 + 4, cx - w // 2 - 4:cx + w // 2 + 4]
    yama = cv2.GaussianBlur(yama, (3, 3), 0)
    sonuc = []
    for aci in np.arange(-180, 180, 1.0):
        M = cv2.getRotationMatrix2D((yama.shape[1] / 2, yama.shape[0] / 2), aci, 1.0)
        don = cv2.warpAffine(yama, M, yama.shape[::-1], flags=cv2.INTER_LINEAR)
        don = don[4:4 + h, 4:4 + w]
        sonuc.append((ncc(don, tpl), -aci))
    skor, aci = max(sonuc)
    return float(aci), skor

def bos_mu(img, cx, cy):
    ic = img[cy - 20:cy + 20, cx - 20:cx + 20]

    return ic.mean() < 110 and ic.std() < 25

def sinifla(img, esik):
    skor = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
    tespitler = esik_nms(skor, w, h, esik)
    rapor = []
    for r, c, cx, cy in MERKEZLER:
        t = [d for d in tespitler
             if abs(d[0] + w // 2 - cx) <= 15 and abs(d[1] + h // 2 - cy) <= 15]
        if bos_mu(img, cx, cy):
            durum, aci, s = "bos", None, None
        else:
            aci, s_aci = en_iyi_aci(img, cx, cy)
            if t:
                s = t[0][4]
                durum = "dogru" if abs(aci) <= 3 else "ters/egik"
            else:
                s = float(skor[cy - h // 2, cx - w // 2])
                durum = "ters/egik" if (s_aci >= 0.80 and abs(aci) > 3) else "kusurlu"
        rapor.append(dict(satir=r, sutun=c, merkez=(cx, cy), durum=durum,
                          aci=aci, skor=s, tespit=bool(t)))
    return rapor, tespitler

def beklenen(cep):
    if cep["durum"] == "bos":
        return "bos"
    if cep["durum"] == "kusurlu":
        return "kusurlu"
    return "ters/egik" if "aci_derece" in cep else "dogru"

RENK = {"dogru": (0, 200, 0), "bos": (255, 160, 0), "ters/egik": (0, 165, 255), "kusurlu": (0, 0, 255)}

ozet = []
for ad in ["A", "B"]:
    img = gri_oku(f"fikstur_{ad}.png")
    gercek = {(c["satir"], c["sutun"]): c for c in json_oku(f"fikstur_{ad}_dogru_cevap.json")["cepler"]}
    for esik in (0.6, 0.8):
        rapor, tespitler = sinifla(img, esik)
        print(f"\n=== fikstur_{ad}  eşik={esik}  (NMS sonrası {len(tespitler)} tespit) ===")
        print(f"{'cep':<7}{'skor':>7}{'tespit':>8}{'açı':>20}  {'bulunan':<11}{'beklenen':<11}")
        dogru_sayi, hatalar = 0, []
        goster = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        for p in rapor:
            g = gercek[(p["satir"], p["sutun"])]
            b = beklenen(g)
            ok = p["durum"] == b
            dogru_sayi += ok
            if not ok:
                hatalar.append(f"({p['satir']},{p['sutun']}) {p['durum']}≠{b}")
            aci_txt = "" if p["aci"] is None else f"{abs(p['aci']) if abs(p['aci']) < 0.5 else p['aci']:.0f}°"
            if "aci_derece" in g:
                aci_txt += f" (gerçek {g['aci_derece']}°)"
            skor_txt = "-" if p["skor"] is None else f"{p['skor']:.3f}"
            print(f"({p['satir']},{p['sutun']})  {skor_txt:>7}{'evet' if p['tespit'] else 'hayır':>8}"
                  f"{aci_txt:>20}  {p['durum']:<11}{b:<11}{'' if ok else '<-- HATA'}")
            cx, cy = p["merkez"]
            cv2.circle(goster, (cx, cy), 36, RENK[p["durum"]], 3)
            cv2.putText(goster, p["durum"], (cx - 34, cy + 52), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, RENK[p["durum"]], 2)
            if not ok:
                cv2.putText(goster, "X", (cx + 26, cy - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)
        n_dogru = sum(p["durum"] == "dogru" for p in rapor)
        print(f"Doğru yönlü dolu: {n_dogru} (beklenen {sum(beklenen(c) == 'dogru' for c in gercek.values())}),"
              f"  cep doğruluğu: {dogru_sayi}/24  {'; '.join(hatalar)}")
        ozet.append((ad, esik, len(tespitler), n_dogru, dogru_sayi, hatalar))
        cv2.putText(goster, f"fikstur_{ad}  esik={esik}  dogru={n_dogru}  cep dogrulugu={dogru_sayi}/24",
                    (10, 522), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.imwrite(cikti(f"odev2_fikstur_{ad}_esik{int(esik * 10)}.png"), goster)

print("\nÖZET")
print(f"{'fikstür':<8}{'eşik':>5}{'tespit':>8}{'doğru':>7}{'cep doğr.':>11}")
for ad, e, nt, nd, ds, hat in ozet:
    print(f"{ad:<8}{e:>5}{nt:>8}{nd:>7}{ds:>8}/24   {'; '.join(hat)}")

img = gri_oku("fikstur_B.png")
skor = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
gercek = json_oku("fikstur_B_dogru_cevap.json")["cepler"]
fig, ax = plt.subplots(figsize=(10, 4))
renkler = {"dogru": "green", "ters/egik": "orange", "kusurlu": "red", "bos": "gray"}
for c in gercek:
    cx, cy = c["merkez_xy"]
    s = skor[cy - h // 2 - 3:cy - h // 2 + 4, cx - w // 2 - 3:cx - w // 2 + 4].max()
    b = beklenen(c)
    ax.scatter(s, list(renkler).index(b), c=renkler[b], s=80)
    if b in ("ters/egik", "kusurlu"):
        ax.annotate(f"({c['satir']},{c['sutun']}) {c.get('aci_derece', '')}{'°' if 'aci_derece' in c else ''}",
                    (s, list(renkler).index(b)), textcoords="offset points", xytext=(5, 8))
for e, ls in ((0.6, "--"), (0.8, "-")):
    ax.axvline(e, color="k", ls=ls, label=f"eşik {e}")
ax.set_yticks(range(4)); ax.set_yticklabels(list(renkler))
ax.set_xlabel("TM_CCOEFF_NORMED skoru (cep merkezinde)")
ax.set_title("fikstur_B: cep türüne göre skorlar ve 0,6 / 0,8 eşikleri")
ax.legend(); ax.grid(alpha=.3); plt.tight_layout()
plt.savefig(cikti("odev2_fikstur_B_skor_dagilimi.png"), dpi=110)