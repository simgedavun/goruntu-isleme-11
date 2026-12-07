import json
import os

import cv2
import numpy as np

KOK = os.path.dirname(os.path.abspath(__file__))
VERI = os.path.join(KOK, "veri")

YONTEMLER = {
    "TM_SQDIFF": cv2.TM_SQDIFF,
    "TM_SQDIFF_NORMED": cv2.TM_SQDIFF_NORMED,
    "TM_CCORR": cv2.TM_CCORR,
    "TM_CCORR_NORMED": cv2.TM_CCORR_NORMED,
    "TM_CCOEFF": cv2.TM_CCOEFF,
    "TM_CCOEFF_NORMED": cv2.TM_CCOEFF_NORMED,
}

def veri(ad):
    yol = os.path.join(VERI, ad)
    if os.path.exists(yol):
        return yol
    for kok, _, dosyalar in os.walk(KOK):
        if ad in dosyalar and "cikti" not in kok:
            return os.path.join(kok, ad)
    return yol

def cikti(ad):
    return os.path.join(KOK, ad)

def gri_oku(ad):
    img = cv2.imread(veri(ad), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(veri(ad))
    return img

def json_oku(ad):
    with open(veri(ad), encoding="utf-8") as f:
        return json.load(f)

def esik_nms(skor, w, h, esik, nms_esik=0.3):
    ys, xs = np.where(skor >= esik)
    if len(xs) == 0:
        return []
    kutular = [[int(x), int(y), w, h] for x, y in zip(xs, ys)]
    skorlar = [float(skor[y, x]) for x, y in zip(xs, ys)]
    idx = cv2.dnn.NMSBoxes(kutular, skorlar, esik, nms_esik)
    idx = np.array(idx).flatten()
    return [(*kutular[i], skorlar[i]) for i in idx]
