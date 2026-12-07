import cv2
import numpy as np

from ortak import esik_nms
from sayac import CIZGI_X

PANEL = 320
FONT = cv2.FONT_HERSHEY_SIMPLEX
YESIL, SARI, GRI, BEYAZ, KIRMIZI = (90, 230, 90), (40, 210, 255), (150, 150, 150), (240, 240, 240), (70, 70, 255)

class PanelliCizim:
    def __init__(self, baslik, esik, beklenen, tpl_boyut, fps=30, red_esik=0.5):
        self.baslik, self.esik, self.beklenen = baslik, esik, beklenen
        self.h, self.w = tpl_boyut
        self.fps, self.red_esik = fps, red_esik
        self.parlama = 0

    def __call__(self, frame, kare, izler, sayim, skor, gecis_detay):
        H, W = frame.shape[:2]
        tuval = np.full((H, W + PANEL, 3), 28, np.uint8)
        if kare < 0:
            return tuval
        if gecis_detay and gecis_detay[-1][0] == kare:
            self.parlama = 8

        kat = frame.copy()
        cv2.rectangle(kat, (CIZGI_X - 8, 0), (CIZGI_X + 8, H), (0, 255, 0) if self.parlama else (255, 160, 0), -1)
        frame = cv2.addWeighted(kat, 0.25, frame, 0.75, 0)
        for y in range(0, H, 18):
            cv2.line(frame, (CIZGI_X, y), (CIZGI_X, y + 10), (0, 255, 0) if self.parlama else (255, 200, 0), 2)
        self.parlama = max(self.parlama - 1, 0)

        kabul = [(iz.x, iz.y) for iz in izler if not iz.kayip]
        for x, y, w, h, s in esik_nms(skor, self.w, self.h, self.red_esik):
            cx, cy = x + w / 2, y + h / 2
            if s >= self.esik or any(abs(cx - a) < 20 and abs(cy - b) < 20 for a, b in kabul):
                continue
            cv2.rectangle(frame, (x, y), (x + w, y + h), GRI, 1)
            cv2.putText(frame, f"RED {s:.2f}", (x, y + h + 14), FONT, 0.42, GRI, 1, cv2.LINE_AA)

        for iz in izler:
            g = getattr(iz, "gecmis", [])
            if len(g) > 1:
                cv2.polylines(frame, [np.array(g[-12:], np.int32)], False,
                              YESIL if iz.sayildi else SARI, 2, cv2.LINE_AA)
            if iz.kayip:
                continue
            renk = YESIL if iz.sayildi else SARI
            c = (int(iz.x), int(iz.y))
            cv2.circle(frame, c, self.w // 2 + 2, renk, 2, cv2.LINE_AA)
            cv2.circle(frame, c, 3, renk, -1)
            cv2.putText(frame, f"P{iz.id}", (c[0] - 14, c[1] - self.h // 2 - 8), FONT, 0.5, renk, 1, cv2.LINE_AA)
        tuval[:, :W] = frame

        x0 = W + 18
        cv2.putText(tuval, self.baslik, (x0, 34), FONT, 0.7, BEYAZ, 2, cv2.LINE_AA)
        cv2.putText(tuval, f"esik {self.esik:.2f}  |  {kare / self.fps:5.1f} s  |  kare {kare}",
                    (x0, 58), FONT, 0.45, GRI, 1, cv2.LINE_AA)
        cv2.putText(tuval, "SAYILAN PARCA", (x0, 98), FONT, 0.5, GRI, 1, cv2.LINE_AA)
        cv2.putText(tuval, f"{sayim:02d}", (x0, 168), FONT, 2.6, YESIL, 5, cv2.LINE_AA)
        cv2.putText(tuval, f"/ {self.beklenen}", (x0 + 150, 168), FONT, 1.0, GRI, 2, cv2.LINE_AA)
        cv2.putText(tuval, "son gecisler", (x0, 206), FONT, 0.5, GRI, 1, cv2.LINE_AA)
        for i, (k, _, _) in enumerate(gecis_detay[-6:][::-1]):
            no = len(gecis_detay) - i
            cv2.putText(tuval, f"#{no:02d}  kare {k:3d}  {k / self.fps:5.2f} s", (x0, 230 + 20 * i),
                        FONT, 0.48, YESIL if i == 0 else BEYAZ, 1, cv2.LINE_AA)

        gx, gy, gw, gh = x0, 380, PANEL - 36, 130
        toplam = getattr(self, "toplam_kare", 600)
        cv2.rectangle(tuval, (gx, gy), (gx + gw, gy + gh), (60, 60, 60), 1)
        cv2.putText(tuval, "sayim - zaman", (gx, gy - 8), FONT, 0.45, GRI, 1, cv2.LINE_AA)
        def px(k): return gx + int(k / (toplam - 1) * gw)
        def py(n): return int(gy + gh - n / self.beklenen * (gh - 6))
        cv2.line(tuval, (gx, py(self.beklenen)), (gx + gw, py(self.beklenen)), KIRMIZI, 1)
        cv2.putText(tuval, f"hedef {self.beklenen}", (gx + 4, py(self.beklenen) + 14), FONT, 0.4, KIRMIZI, 1, cv2.LINE_AA)
        pts, n = [(gx, py(0))], 0
        for k, _, _ in gecis_detay:
            pts += [(px(k), py(n)), (px(k), py(n + 1))]
            n += 1
        pts.append((px(kare), py(n)))
        cv2.polylines(tuval, [np.array(pts, np.int32)], False, YESIL, 2, cv2.LINE_AA)
        cv2.line(tuval, (px(kare), gy), (px(kare), gy + gh), (90, 90, 90), 1)
        return tuval