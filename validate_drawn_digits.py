"""
Final Validation Script:
Simulates drawing digits 0 through 9 in different positions and sizes,
sends them through the preprocessing pipeline to the /predict API,
and records genuine predictions and confidence scores without forcing.
"""

import requests
import numpy as np
from PIL import Image, ImageDraw

BASE_URL = "http://127.0.0.1:5000"

def simulate_canvas_preprocessing(canvas_img):
    arr = np.array(canvas_img, dtype=np.float32)
    # 1. Invert: white canvas (255) -> black (0), black strokes (0) -> white (255)
    stroke = 255.0 - arr
    coords = np.argwhere(stroke > 25)
    if len(coords) == 0:
        return None
    min_y, min_x = coords.min(axis=0)
    max_y, max_x = coords.max(axis=0)
    box_w = max_x - min_x + 1
    box_h = max_y - min_y + 1

    # 2. Scale into 20x20 preserving aspect ratio
    if box_w > box_h:
        scaled_w = 20
        scaled_h = max(1, int(round((box_h / box_w) * 20)))
    else:
        scaled_h = 20
        scaled_w = max(1, int(round((box_w / box_h) * 20)))

    crop = stroke[min_y:max_y+1, min_x:max_x+1]
    pil_crop = Image.fromarray(crop.astype(np.uint8)).resize((scaled_w, scaled_h), Image.Resampling.BILINEAR)

    # 3. Place in 28x28 black canvas
    temp = np.zeros((28, 28), dtype=np.float32)
    off_x = (28 - scaled_w) // 2
    off_y = (28 - scaled_h) // 2
    temp[off_y:off_y+scaled_h, off_x:off_x+scaled_w] = np.array(pil_crop, dtype=np.float32)

    # 4. Center of Mass Shift
    total_mass = np.sum(temp)
    if total_mass > 0:
        y_indices, x_indices = np.indices(temp.shape)
        cy = np.sum(y_indices * temp) / total_mass
        cx = np.sum(x_indices * temp) / total_mass
        shift_y = int(np.round(13.5 - cy))
        shift_x = int(np.round(13.5 - cx))
        shift_y = max(-4, min(4, shift_y))
        shift_x = max(-4, min(4, shift_x))

        shifted = np.zeros((28, 28), dtype=np.float32)
        for y in range(28):
            src_y = y - shift_y
            if 0 <= src_y < 28:
                for x in range(28):
                    src_x = x - shift_x
                    if 0 <= src_x < 28:
                        shifted[y, x] = temp[src_y, src_x]
        final_img = shifted
    else:
        final_img = temp

    return (np.clip(final_img, 0.0, 255.0) / 255.0).tolist()


def draw_digit_canvas(digit, offset_x=0, offset_y=0, scale=1.0, stroke_w=24):
    img = Image.new('L', (280, 280), color=255)
    draw = ImageDraw.Draw(img)

    def t(pt):
        # Apply scale around center (140, 140) and translation
        cx, cy = 140, 140
        x = cx + (pt[0] - cx) * scale + offset_x
        y = cy + (pt[1] - cy) * scale + offset_y
        return (x, y)

    w = int(stroke_w * scale)

    if digit == 0:
        pts = [t((140, 60)), t((90, 100)), t((90, 180)), t((140, 220)), t((190, 180)), t((190, 100)), t((140, 60))]
        draw.line(pts, fill=0, width=w, joint='curve')
    elif digit == 1:
        draw.line([t((120, 90)), t((145, 60)), t((145, 220))], fill=0, width=w)
    elif digit == 2:
        pts = [t((95, 100)), t((135, 65)), t((185, 100)), t((95, 215)), t((195, 215))]
        draw.line(pts, fill=0, width=w, joint='curve')
    elif digit == 3:
        pts = [t((95, 80)), t((185, 80)), t((140, 135)), t((185, 175)), t((135, 220)), t((95, 200))]
        draw.line(pts, fill=0, width=w, joint='curve')
    elif digit == 4:
        draw.line([t((180, 60)), t((85, 160)), t((205, 160))], fill=0, width=w)
        draw.line([t((175, 60)), t((175, 220))], fill=0, width=w)
    elif digit == 5:
        pts = [t((180, 75)), t((105, 75)), t((100, 135)), t((180, 150)), t((175, 215)), t((100, 215))]
        draw.line(pts, fill=0, width=w, joint='curve')
    elif digit == 6:
        pts = [t((170, 75)), t((100, 150)), t((100, 210)), t((175, 210)), t((175, 150)), t((100, 150))]
        draw.line(pts, fill=0, width=w, joint='curve')
    elif digit == 7:
        draw.line([t((85, 75)), t((195, 75)), t((125, 225))], fill=0, width=w)
    elif digit == 8:
        pts1 = [t((140, 65)), t((105, 95)), t((140, 135)), t((175, 95)), t((140, 65))]
        pts2 = [t((140, 135)), t((95, 175)), t((140, 220)), t((185, 175)), t((140, 135))]
        draw.line(pts1, fill=0, width=w, joint='curve')
        draw.line(pts2, fill=0, width=w, joint='curve')
    elif digit == 9:
        pts = [t((180, 135)), t((105, 135)), t((105, 75)), t((180, 75)), t((180, 220)), t((120, 225))]
        draw.line(pts, fill=0, width=w, joint='curve')

    return img


def run_validation():
    # Make sure Flask is responding
    try:
        r = requests.get(f"{BASE_URL}/health", timeout=3)
    except Exception:
        # Start server if needed
        import subprocess
        subprocess.Popen(["python", "app.py"])
        time.sleep(4)

    test_cases = [
        # Digit, size, offset_x, offset_y, description
        (0, 1.0, 0, 0, "Centered standard size"),
        (0, 0.7, 30, -30, "Small offset top-right"),
        (1, 1.0, 0, 0, "Centered standard size"),
        (1, 0.8, -40, 20, "Small offset bottom-left"),
        (2, 1.0, 0, 0, "Centered standard size"),
        (2, 1.1, -20, -10, "Large slightly left"),
        (3, 1.0, 0, 0, "Centered standard size"),
        (3, 0.75, 25, 25, "Small offset bottom-right"),
        (4, 1.0, 0, 0, "Standard drawing (Crucial test)"),
        (4, 0.8, -35, -20, "Small offset top-left"),
        (4, 1.15, 20, 10, "Large offset right"),
        (5, 1.0, 0, 0, "Centered standard size"),
        (5, 0.85, 30, -20, "Offset top-right"),
        (6, 1.0, 0, 0, "Centered standard size"),
        (6, 0.8, -25, 30, "Small offset bottom-left"),
        (7, 1.0, 0, 0, "Centered standard size"),
        (7, 1.1, 20, -20, "Large offset top-right"),
        (8, 1.0, 0, 0, "Centered standard size"),
        (8, 0.8, -30, -20, "Small offset top-left"),
        (9, 1.0, 0, 0, "Centered standard size"),
        (9, 0.85, 25, 20, "Small offset bottom-right"),
    ]

    print(f"Executing {len(test_cases)} validation test cases across digits 0–9:\n")
    correct = 0

    for digit, scale, ox, oy, desc in test_cases:
        canvas = draw_digit_canvas(digit, offset_x=ox, offset_y=oy, scale=scale)
        matrix = simulate_canvas_preprocessing(canvas)

        res = requests.post(f"{BASE_URL}/predict", json={"image": matrix}, timeout=10)
        data = res.json()
        pred = data["prediction"]
        conf = data["confidence"]

        is_match = (pred == digit)
        if is_match:
            correct += 1
            icon = "✅"
        else:
            icon = "❌"

        print(f"{icon} Target Digit {digit} [{desc}]: Predicted -> {pred} (Confidence: {conf*100:.2f}%)")

    total = len(test_cases)
    acc = (correct / total) * 100
    print(f"\nFinal Validation Summary: {correct}/{total} correct ({acc:.1f}% accuracy across varied sizes/positions)")


if __name__ == "__main__":
    run_validation()
