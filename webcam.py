import glob
import cv2
import numpy as np
from collections import Counter


def _label_from_filename(stem: str) -> str:
    if "_" not in stem:
        return stem.upper().replace("_", " ")
    naipe, valor = stem.rsplit("_", 1)
    valor_map = {"A": "ÁS", "J": "VALETE", "Q": "DAMA", "K": "REI"}
    valor_txt = valor_map.get(valor, valor)
    naipe_map = {
        "espadas": "ESPADAS",
        "copas": "COPAS",
        "ouros": "OUROS",
        "paus": "PAUS",
    }
    return f"{valor_txt} DE {naipe_map.get(naipe, naipe.upper())}"


def centro(contorno):
    pts = contorno.reshape(-1, 2)
    return np.mean(pts, axis=0)


def main():
    sift = cv2.SIFT_create(nfeatures=1200)
    bf = cv2.BFMatcher()

    minKPMatch = 10
    min_inliers = 8
    min_area = 800
    max_area = 120000

    clahe = cv2.createCLAHE(2.0, (8, 8))

    referencias = []
    for path in sorted(glob.glob("cartas/*.png")):
        img = cv2.imread(path, 0)
        if img is None:
            continue

        img = clahe.apply(img)
        kp, des = sift.detectAndCompute(img, None)

        stem = path.split("/")[-1].split(".")[0]
        label = _label_from_filename(stem)

        referencias.append((img, kp, des, label))

    cap = cv2.VideoCapture("jogo21.mp4")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = clahe.apply(gray)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        frameKP, frameDesc = sift.detectAndCompute(gray, None)

        if frameDesc is None:
            cv2.imshow("Detector Multi", frame)
            if cv2.waitKey(10) & 0xFF == ord("q"):
                break
            continue

        deteccoes = []

        # --- DETECÇÃO ---
        for refImg, refKP, refDesc, label in referencias:
            if refDesc is None:
                continue

            matches = bf.knnMatch(refDesc, frameDesc, k=2)

            goodMatch = []
            for pair in matches:
                if len(pair) < 2:
                    continue
                m, n = pair
                if m.distance < 0.75 * n.distance:
                    goodMatch.append(m)

            if len(goodMatch) < minKPMatch:
                continue

            qp = np.float32([refKP[m.queryIdx].pt for m in goodMatch]).reshape(-1, 1, 2)
            tp = np.float32([frameKP[m.trainIdx].pt for m in goodMatch]).reshape(-1, 1, 2)

            H, mask = cv2.findHomography(qp, tp, cv2.RANSAC, 5.0)

            if H is None or mask is None:
                continue

            inliers = int(mask.ravel().sum())

            if inliers < min_inliers:
                continue

            score = (inliers * 2) / len(goodMatch)

            h, w = refImg.shape
            refBorda = np.float32([[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]]).reshape(-1, 1, 2)
            frameBorda = cv2.perspectiveTransform(refBorda, H)

            area = cv2.contourArea(frameBorda)

            if area < min_area or area > max_area:
                continue

            deteccoes.append((frameBorda, label, score))

        # --- FILTRO DE SOBREPOSIÇÃO ---
        finais = []

        for det in deteccoes:
            borda, label, score = det
            c = centro(borda)

            duplicado = False
            for f in finais:
                c2 = centro(f[0])
                dist = np.linalg.norm(c - c2)

                if dist < 50:  # distância mínima entre cartas
                    duplicado = True
                    break

            if not duplicado:
                finais.append(det)

        # --- DESENHAR ---
        for borda, label, score in finais:
            pts = np.int32(borda).reshape(-1, 2)

            cv2.polylines(frame, [pts.reshape(-1, 1, 2)], True, (0, 255, 0), 3)

            x = int(pts[:, 0].min())
            y = max(int(pts[:, 1].min()) - 10, 20)

            cv2.putText(frame, label, (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Detector MULTI-CARTAS", frame)

        if cv2.waitKey(10) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()