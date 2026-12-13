"""First edition of the synthetic benchmark. No external data or fonts."""
from hashlib import sha256
import cv2
import numpy as np

SEED = 150012
MODES = ("clean", "lowres", "sketch", "blueprint", "markup", "combined")
# Outer dimensions, partition offsets and wall thickness in pixels.
PLANS = [(396, 300, 170, 135, 10), (424, 322, 245, 136, 12),
         (412, 356, 155, 212, 8), (376, 344, 198, 124, 10),
         (438, 382, 200, 238, 14), (370, 324, 225, 158, 8),
         (430, 330, 168, 202, 12), (382, 350, 190, 200, 14),
         (394, 364, 230, 212, 10), (436, 354, 260, 160, 12)]


def layout(index):
    w, h, dx, dy, t = PLANS[index]
    x, y = (512-w)//2, (448-h)//2
    x1, y1, u, v = x+w, y+h, x+dx, y+dy
    ink = np.full((448, 512), 255, np.uint8)
    labels = np.zeros_like(ink)
    high, passage = np.zeros_like(ink), np.zeros_like(ink)
    spans = []

    def wall(a, b, width, height):
        ink[b:b+height, a:a+width] = 36
        labels[b:b+height, a:a+width] = 1

    def opening(a, b, length, vertical=False, kind="window"):
        width, height = (t, length) if vertical else (length, t)
        roi = np.s_[b:b+height, a:a+width]
        box = ink[roi]
        box[:] = 255
        if kind == "passage":
            labels[roi] = 0
            passage[roi] = 1
        elif kind == "door":
            labels[roi] = 3
            spans.append((a, b, width, height))
            if vertical:
                cv2.line(ink, (a, b), (a-length, b), 48, 2)
                cv2.ellipse(ink, (a, b), (length, length), 0, 90, 180, 92, 1)
            else:
                cv2.line(ink, (a, b), (a, b-length), 48, 2)
                cv2.ellipse(ink, (a, b), (length, length), 0, 270, 360, 92, 1)
        else:
            if kind == "high":
                high[roi] = 1
            else:
                labels[roi] = 2
            panel = box.T if vertical else box
            panel[[0, t//2, -1]] = 24
            panel[:, [0, -1]] = 24
            if kind == "high":
                panel[t//2, ::2] = 255

    wall(x, y, w, t)
    wall(x, y1-t, w, t)
    wall(x, y, t, h)
    wall(x1-t, y, t, h)
    wall(u, y, t, h)
    wall(x, v, w if index % 3 else dx, t)
    opening(x+35, y, 65 + 4*index)
    opening(x1-t, y+29, 74, True)
    opening(x+38, y1-t, 70)
    opening(u+34, y, 52, kind="high")
    opening(u, y+48, 45, True, "door")
    opening(x+58, v, 40+index, kind="door")
    opening(u, v+31, 48, True, "passage")
    if index % 3:
        opening(u+52, v, 46, kind="door")
    if index % 2:
        opening(x, v+24, 58, True)
    return ink, labels, high, passage, spans


def cases():
    for i in range(len(PLANS)):
        ink, labels, high, passage, spans = layout(i)
        for j, mode in enumerate(MODES):
            rng = np.random.default_rng(SEED + 10*i+j)
            g = ink.copy()
            if mode in ("lowres", "combined"):
                g = cv2.resize(cv2.resize(g, (128, 112), interpolation=cv2.INTER_AREA),
                               (512, 448), interpolation=cv2.INTER_LINEAR)
            if mode in ("sketch", "combined"):
                gray = g * .69 + 58 + rng.normal(0, 12, g.shape)
                g = np.clip(gray, 0, 255).astype(np.uint8)
            if mode == "blueprint":
                image = np.stack([255-g*0.63, 255-g*0.80, 255-g*0.93], axis=2).astype(np.uint8)
            else:
                image = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
            if mode in ("markup", "combined"):
                x, y = (512-PLANS[i][0])//2, (448-PLANS[i][1])//2
                for line_y in (y-20, y+3, 448-y+15):
                    cv2.line(image, (x-8, line_y), (520-x, line_y), (40, 185, 50), 2)
                    cv2.putText(image, str(PLANS[i][0]*20), (222, line_y-3),
                                cv2.FONT_HERSHEY_SIMPLEX, .45, (10, 20, 220), 1)
                cv2.line(image, (x+3, 14), (x+3, 430), (214, 28, 194), 2)
            digest = sha256(b"".join(a.tobytes() for a in (image, labels, high, passage))).hexdigest()
            yield f"p{i+1:02d}-{mode}", digest, image, labels, high, passage, spans
