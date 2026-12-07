from ortak import cikti, gri_oku, json_oku
from gorsellestirme import PanelliCizim
from sayac import kare_bazli_degerlendir, videoda_say

ESIK = 0.80

tpl = gri_oku("sablon_konveyor.png")
for ad in ("kolay", "zor"):
    cevap = json_oku(f"konveyor_{ad}_dogru_cevap.json")
    sayim, gecisler, tespit = videoda_say(f"konveyor_{ad}.mp4", tpl, ESIK,
                                          cikis=cikti(f"odev4_konveyor_{ad}_sayac.mp4"),
                                          ciz=PanelliCizim(f"konveyor_{ad}", ESIK,
                                                           cevap["cizgiyi_gecen_hedef_parca"], tpl.shape))
    gercek_kareler = [g["kare"] for g in cevap["gecisler"] if g["tur"] == "hedef"]
    TP, FN, FP = kare_bazli_degerlendir(tespit, f"konveyor_{ad}_kare_kutulari.json", tpl)

    print(f"\n=== konveyor_{ad}  (eşik {ESIK}) ===")
    print(f"Bulunan sayım: {sayim}   doğru cevap: {cevap['cizgiyi_gecen_hedef_parca']}"
          f"   ({'DOĞRU' if sayim == cevap['cizgiyi_gecen_hedef_parca'] else 'FARKLI'})")
    print(f"Geçiş kareleri (bizim) : {gecisler}")
    print(f"Geçiş kareleri (gerçek): {gercek_kareler}")
    if len(gecisler) == len(gercek_kareler):
        farklar = [a - b for a, b in zip(gecisler, gercek_kareler)]
        print(f"Kare farkları: {farklar}  (en büyük |fark| = {max(map(abs, farklar))} kare)")
    print(f"Kare bazlı: {TP} doğru tespit, {FN} kaçırılan hedef, yanlış tespit {FP}"
          f"  -> duyarlılık %{100 * TP / max(TP + FN, 1):.1f}")
    print("Çıktı videosu:", cikti(f"odev4_konveyor_{ad}_sayac.mp4"))