import os
import subprocess

import cv2
import numpy as np

from ortak import esik_nms, json_oku, veri

CIZGI_X = 480
BANT_HIZI = 6
KAPI = 25
MAKS_KAYIP = 8

class Iz:
    _sayac = 0

    def __init__(self, x, y, skor):
        Iz._sayac += 1
        self.id = Iz._sayac
        self.x, self.y, self.skor = x, y, skor
        self.kayip = 0
        self.sayildi = False

def videoda_say(video_adi, tpl, esik, cikis=None, nms_esik=0.3, etiket="", ciz=None):
    h, w = tpl.shape
    cap = cv2.VideoCapture(veri(video_adi))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(3)), int(cap.get(4))
    yazici = None
    if cikis:
        gecici = cikis + ".tmp.mp4"
        boyut = (W, H)
        if ciz is not None:
            ok, f0 = cap.read()
            boyut = ciz(f0.copy(), -1, [], 0, None, []).shape[1::-1]
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        yazici = cv2.VideoWriter(gecici, cv2.VideoWriter_fourcc(*"mp4v"), fps, boyut)

    izler, sayim, gecisler, tum_tespit, gecis_detay = [], 0, [], [], []
    kare = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        kare += 1
        gri = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        skor = cv2.matchTemplate(gri, tpl, cv2.TM_CCOEFF_NORMED)
        tespit = [(x + w / 2, y + h / 2, s) for x, y, _, _, s in esik_nms(skor, w, h, esik, nms_esik)]
        tum_tespit.append(tespit)

        for iz in izler:
            iz.tx = iz.x + BANT_HIZI
        ciftler = sorted((abs(iz.tx - d[0]) + abs(iz.y - d[1]), i, j)
                         for i, iz in enumerate(izler) for j, d in enumerate(tespit))
        kullanilan_iz, kullanilan_d = set(), set()
        for mesafe, i, j in ciftler:
            if mesafe > KAPI or i in kullanilan_iz or j in kullanilan_d:
                continue
            kullanilan_iz.add(i); kullanilan_d.add(j)
            iz, (cx, cy, s) = izler[i], tespit[j]

            if not iz.sayildi and iz.x < CIZGI_X <= cx:
                iz.sayildi = True
                sayim += 1
                gecisler.append(kare)
                gecis_detay.append((kare, cx, cy))
            iz.x, iz.y, iz.skor, iz.kayip = cx, cy, s, 0

        for i, iz in enumerate(izler):
            if i not in kullanilan_iz:
                iz.x = iz.tx
                iz.kayip += 1
        izler = [iz for iz in izler if iz.kayip <= MAKS_KAYIP and iz.x < W + w]

        for j, (cx, cy, s) in enumerate(tespit):
            if j not in kullanilan_d:
                izler.append(Iz(cx, cy, s))

        for iz in izler:
            if not hasattr(iz, "gecmis"):
                iz.gecmis = []
            if not iz.kayip:
                iz.gecmis.append((int(iz.x), int(iz.y)))
        if yazici is not None and ciz is not None:
            yazici.write(ciz(frame, kare, izler, sayim, skor, gecis_detay))
        elif yazici is not None:
            cv2.line(frame, (CIZGI_X, 0), (CIZGI_X, H), (0, 0, 255), 2)
            for iz in izler:
                if iz.kayip:
                    continue
                renk = (0, 220, 0) if iz.sayildi else (0, 220, 255)
                p1 = (int(iz.x - w / 2), int(iz.y - h / 2))
                cv2.rectangle(frame, p1, (p1[0] + w, p1[1] + h), renk, 2)
                cv2.putText(frame, f"#{iz.id} {iz.skor:.2f}", (p1[0], p1[1] - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, renk, 1, cv2.LINE_AA)
            cv2.rectangle(frame, (0, 0), (W, 44), (0, 0, 0), -1)
            cv2.putText(frame, f"SAYAC: {sayim}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, f"{etiket}  esik={esik}  kare {kare}", (260, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            yazici.write(frame)

    cap.release()
    if yazici is not None:
        yazici.release()

        try:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", gecici, "-c:v", "libx264",
                            "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", cikis], check=True)
            os.remove(gecici)
        except (OSError, subprocess.CalledProcessError):
            os.replace(gecici, cikis)
    videoda_say.son_gecis_detay = gecis_detay
    return sayim, gecisler, tum_tespit

def kare_bazli_degerlendir(tum_tespit, kutular_json, tpl, tolerans=12):
    h, w = tpl.shape
    kareler = json_oku(kutular_json)["kareler"]
    TP = FN = 0
    FP = {"square": 0, "hex": 0, "arka plan": 0}
    for gt, det in zip(kareler, tum_tespit):
        kullanildi = set()

        gt = sorted(gt, key=lambda o: not (w / 2 <= o["merkez_xy"][0] <= 960 - w / 2))
        for o in gt:
            kenar = not (w / 2 <= o["merkez_xy"][0] <= 960 - w / 2)
            gx, gy = o["merkez_xy"]
            eslesen = [j for j, d in enumerate(det) if j not in kullanildi
                       and abs(d[0] - gx) <= tolerans and abs(d[1] - gy) <= tolerans]
            if eslesen:
                kullanildi.add(eslesen[0])
                if kenar:
                    continue
                if o["tur"] == "hedef":
                    TP += 1
                else:
                    FP[o["tur"]] += 1
            elif o["tur"] == "hedef" and not kenar:
                FN += 1
        FP["arka plan"] += len(det) - len(kullanildi)
    return TP, FN, FP