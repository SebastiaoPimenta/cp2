import os
import glob
import cv2
import numpy as np
from collections import Counter, deque

# --- Card geometry constants (calibrated to arte_cartas reference images) ---
WARP_W, WARP_H = 150, 220   # target warp size for each card
CARD_W, CARD_H = 93, 133    # physical card dimensions in print images
CARD_AREA = CARD_W * CARD_H  # ~12 369 px²


# ---------------------------------------------------------------------------
# Reference loading
# ---------------------------------------------------------------------------

def _label_from_filename(path):
    """Convert an arte_cartas filename to a 2-3 char label, e.g. '10S', 'AC'."""
    name = os.path.splitext(os.path.basename(path))[0]
    if name.lower() == "acediamonds":
        return "AD"
    val_map = {
        'a': 'A', '2': '2', '3': '3', '4': '4', '5': '5',
        '6': '6', '7': '7', '8': '8', '9': '9', '0': '10',
        'j': 'J', 'q': 'Q', 'k': 'K',
    }
    suit_map = {'c': 'C', 'd': 'D', 'h': 'H', 's': 'S'}
    return val_map.get(name[0].lower(), name[0].upper()) + suit_map.get(name[-1].lower(), name[-1].upper())


def _load_references(folder):
    """Load all PNG reference cards from *folder* as grayscale WARP_W×WARP_H images."""
    refs = {}
    for path in glob.glob(os.path.join(folder, "*.png")):
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        if img.ndim == 3 and img.shape[2] == 4:
            alpha = img[:, :, 3:4].astype(np.float32) / 255.0
            rgb = img[:, :, :3].astype(np.float32)
            comp = (rgb * alpha + 255.0 * (1 - alpha)).astype(np.uint8)
            gray = cv2.cvtColor(comp, cv2.COLOR_BGR2GRAY)
        else:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        refs[_label_from_filename(path)] = cv2.resize(gray, (WARP_W, WARP_H))
    return refs


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def _order_points(pts):
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(d)]
    rect[3] = pts[np.argmax(d)]
    return rect


def _warp_to_portrait(gray, src_pts):
    ordered = _order_points(src_pts)
    sw = np.linalg.norm(ordered[1] - ordered[0])
    sh = np.linalg.norm(ordered[3] - ordered[0])
    if sw > sh:  # card is landscape → rotate after warp
        dst = np.array([[0, 0], [WARP_H, 0], [WARP_H, WARP_W], [0, WARP_W]], dtype=np.float32)
        warped = cv2.warpPerspective(gray, cv2.getPerspectiveTransform(ordered, dst), (WARP_H, WARP_W))
        warped = cv2.rotate(warped, cv2.ROTATE_90_COUNTERCLOCKWISE)
    else:
        dst = np.array([[0, 0], [WARP_W, 0], [WARP_W, WARP_H], [0, WARP_H]], dtype=np.float32)
        warped = cv2.warpPerspective(gray, cv2.getPerspectiveTransform(ordered, dst), (WARP_W, WARP_H))
    return warped


def _sub_card_corners(rc, k, n):
    """Return the 4 corner points of the k-th card inside a multi-card rotated rect."""
    (cx, cy), (rw, rh), angle = rc
    box = cv2.boxPoints(rc)
    if rw >= rh:
        p0, p1, p2, p3 = box[0], box[1], box[2], box[3]
        c0 = p0 + k * (p3 - p0) / n
        c1 = p1 + k * (p2 - p1) / n
        c2 = p1 + (k + 1) * (p2 - p1) / n
        c3 = p0 + (k + 1) * (p3 - p0) / n
    else:
        p0, p1, p2, p3 = box[0], box[1], box[2], box[3]
        c0 = p0 + k * (p1 - p0) / n
        c1 = p3 + k * (p2 - p3) / n
        c2 = p3 + (k + 1) * (p2 - p3) / n
        c3 = p0 + (k + 1) * (p1 - p0) / n
    return np.array([c0, c1, c2, c3], dtype=np.float32)


def _find_card_top(white_mask, x1, x2, y_from, y_to, min_white=25):
    """Scan downward to find the first row with enough white pixels (card top edge)."""
    x1c = max(0, x1)
    x2c = min(white_mask.shape[1], x2)
    for y in range(max(0, y_from), min(white_mask.shape[0], y_to)):
        if np.sum(white_mask[y, x1c:x2c] > 0) >= min_white:
            return y
    return y_from


# ---------------------------------------------------------------------------
# Card identification
# ---------------------------------------------------------------------------

def _identify_card(patch, refs, frac=0.75):
    """Match *patch* against all references using top-left corner template matching."""
    ch, cw = int(WARP_H * frac), int(WARP_W * frac)
    best_label, best_score = "?", -1.0
    for rot_code in (None, cv2.ROTATE_180):
        w = patch if rot_code is None else cv2.rotate(patch, rot_code)
        corner = w[:ch, :cw]
        for label, ref in refs.items():
            score = float(cv2.matchTemplate(corner, ref[:ch, :cw], cv2.TM_CCOEFF_NORMED).max())
            if score > best_score:
                best_score, best_label = score, label
    return best_label, best_score


def _detect_cards(img_gray, white_mask, mid, refs, frac=0.75):
    """
    Detect and identify all cards in the frame.

    Returns a list of (cx, label, score, side) where side is 'J1' or 'J2'.
    """
    k3 = np.ones((3, 3), np.uint8)
    cleaned = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, k3, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, k3, iterations=1)
    cnts, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    results = []
    for cnt in cnts:
        ar = cv2.contourArea(cnt)
        if ar < 4000 or ar > 200000:
            continue
        rc = cv2.minAreaRect(cnt)
        (cx0, cy0), (rw, rh), angle = rc
        if max(rw, rh) == 0:
            continue
        if min(rw, rh) / max(rw, rh) < 0.20:  # discard thin/needle shapes
            continue

        # Estimate number of overlapping cards
        n_a = max(1, int(ar / CARD_AREA + 0.7))
        n_l = max(1, round(max(rw, rh) / 133))
        n = max(n_a, n_l)

        if n == 1:
            src = _sub_card_corners(rc, 0, 1)
            patch = _warp_to_portrait(img_gray, src)
            label, score = _identify_card(patch, refs, frac)
            side = "J1" if cx0 < mid else "J2"
            results.append((cx0, label, score, side))
        else:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            spacing = (bw - CARD_W) / max(n - 1, 1)
            for k in range(n):
                x1 = bx + int(k * spacing)
                x2 = x1 + CARD_W
                y_top = _find_card_top(white_mask, x1, x2, max(0, by - 50), by + bh)
                y_bot = min(img_gray.shape[0], y_top + CARD_H)
                crop = img_gray[y_top:y_bot, x1:x2]
                if crop.shape[0] < 30 or crop.shape[1] < 20:
                    continue
                patch = cv2.resize(crop, (WARP_W, WARP_H))
                card_cx = x1 + CARD_W // 2
                label, score = _identify_card(patch, refs, frac)
                side = "J1" if card_cx < mid else "J2"
                results.append((card_cx, label, score, side))

    return results


# ---------------------------------------------------------------------------
# Blackjack logic
# ---------------------------------------------------------------------------

def _card_value(label):
    """Return the blackjack point value of a card (Aces = 11 initially)."""
    v = label[:-1]
    if v in ('J', 'Q', 'K'):
        return 10
    if v == 'A':
        return 11
    return int(v)


def _hand_total(labels):
    """Compute hand total, reducing aces from 11→1 to avoid bust when possible."""
    total = sum(_card_value(l) for l in labels)
    aces = sum(1 for l in labels if l[:-1] == 'A')
    while total > 21 and aces > 0:
        total -= 10
        aces -= 1
    return total


def _winner(t1, t2):
    """Return 'J1', 'J2', 'EMPATE', or '' (game still open)."""
    bust1, bust2 = t1 > 21, t2 > 21
    if bust1 and bust2:
        return "EMPATE"
    if bust1:
        return "J2"
    if bust2:
        return "J1"
    # Declare winner when either player has 21 or is standing (>17)
    if t1 == 21 or t2 == 21 or t1 > 17 or t2 > 17:
        if t1 > t2:
            return "J1"
        if t2 > t1:
            return "J2"
        return "EMPATE"
    return ""


# ---------------------------------------------------------------------------
# HUD drawing
# ---------------------------------------------------------------------------

def _draw_hud(frame, j1_labels, j2_labels, mid):
    h, w = frame.shape[:2]
    t1 = _hand_total(j1_labels) if j1_labels else 0
    t2 = _hand_total(j2_labels) if j2_labels else 0

    cv2.line(frame, (mid, 0), (mid, h), (180, 180, 180), 1)

    # --- Player 1 (left side) ---
    cv2.putText(frame, "JOGADOR 1", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cards_txt1 = " ".join(j1_labels) if j1_labels else "---"
    cv2.putText(frame, cards_txt1, (10, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    col1 = (0, 0, 255) if t1 > 21 else (0, 255, 0)
    cv2.putText(frame, f"Total: {t1}", (10, 84),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, col1, 2)

    # --- Player 2 (right side) ---
    cards_txt2 = " ".join(j2_labels) if j2_labels else "---"
    tw2 = cv2.getTextSize(cards_txt2, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0][0]
    tw_h2 = cv2.getTextSize("JOGADOR 2", cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0]
    tw_t2 = cv2.getTextSize(f"Total: {t2}", cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0]
    cv2.putText(frame, "JOGADOR 2", (w - tw_h2 - 10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(frame, cards_txt2, (w - tw2 - 10, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    col2 = (0, 0, 255) if t2 > 21 else (0, 255, 0)
    cv2.putText(frame, f"Total: {t2}", (w - tw_t2 - 10, 84),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, col2, 2)

    # --- Winner banner ---
    result = _winner(t1, t2) if (j1_labels and j2_labels) else ""
    if result:
        txt = "EMPATE!" if result == "EMPATE" else f"{result} VENCE!"
        col = (0, 255, 255) if result == "EMPATE" else (0, 255, 0)
        tw = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0][0]
        cv2.putText(frame, txt, ((w - tw) // 2, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, col, 3)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main():
    refs = _load_references("arte_cartas")

    # Stability: keep the last 20 detections and use the most frequent result
    buf_j1: deque = deque(maxlen=20)
    buf_j2: deque = deque(maxlen=20)

    cap = cv2.VideoCapture("jogo21.mp4")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (1062, 534))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        white_mask = cv2.inRange(hsv, np.array([0, 0, 200]), np.array([180, 50, 255]))
        mid = frame.shape[1] // 2

        raw = sorted(_detect_cards(gray, white_mask, mid, refs), key=lambda x: x[0])
        j1_frame = [l for cx, l, s, sd in raw if sd == "J1"]
        j2_frame = [l for cx, l, s, sd in raw if sd == "J2"]

        if j1_frame:
            buf_j1.append(tuple(j1_frame))
        if j2_frame:
            buf_j2.append(tuple(j2_frame))

        j1_labels = list(Counter(buf_j1).most_common(1)[0][0]) if buf_j1 else []
        j2_labels = list(Counter(buf_j2).most_common(1)[0][0]) if buf_j2 else []

        _draw_hud(frame, j1_labels, j2_labels, mid)

        cv2.imshow("Blackjack 21", frame)
        if cv2.waitKey(10) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()