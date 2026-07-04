import cv2
import numpy as np
import os

# ==========================
# Config
# ==========================
IMAGE_PATH = r"/home/nbc/nbc-docprocesssrv-python/pdf_test_none_text_output_images/4DHJ4414 (4)/page_001.png"
OUTPUT_DIR = "/home/nbc/nbc-docprocesssrv-python/detection_output/sketch_cells"
TOP_K = 20

# Sketch detection thresholds
MIN_SKETCH_AREA = 300       # ignore tiny noise / punctuation
MAX_SKETCH_AREA_RATIO = 0.8  # ignore contours that fill nearly the whole cell (leftover border)
MIN_SOLIDITY = 0.0           # 0.0 = keep all; raise (e.g. 0.2) to drop extremely sparse marks
MAX_SOLIDITY = 0.98          # drop near-perfect rectangles (likely borders, not sketches)
MIN_SKETCH_BBOX_WIDTH = 15   # drop bboxes narrower than this (thin noise/lines, not sketches)
MIN_SKETCH_BBOX_HEIGHT = 15  # drop bboxes shorter than this
CELL_DEDUP_IOU_THRESHOLD = 0.7  # merge/drop cell bboxes overlapping more than this (RETR_TREE inner/outer duplicates)

os.makedirs(OUTPUT_DIR, exist_ok=True)



def _bbox_iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(ix2 - ix1, 0), max(iy2 - iy1, 0)
    inter = iw * ih
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union


def dedup_bboxes(boxes, iou_threshold):
    """boxes: list of (area, x, y, w, h) sorted descending by area kept, largest wins."""
    kept = []
    for box in sorted(boxes, key=lambda b: b[0], reverse=True):
        _, x, y, w, h = box
        if any(_bbox_iou((x, y, w, h), (kx, ky, kw, kh)) > iou_threshold for _, kx, ky, kw, kh in kept):
            continue
        kept.append(box)
    return kept

# ==========================
# Load
# ==========================
image = cv2.imread(IMAGE_PATH)
assert image is not None, f"Cannot read: {IMAGE_PATH}"
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
img_h, img_w = image.shape[:2]
img_area = img_h * img_w

# ==========================
# Binarize (inverted so ink = white)
# ==========================
binary = cv2.adaptiveThreshold(
    ~gray,
    255,
    cv2.ADAPTIVE_THRESH_MEAN_C,
    cv2.THRESH_BINARY,
    15,
    -2,
)

# ==========================
# Extract table lines
# ==========================
h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
horizontal = cv2.erode(binary, h_kernel, iterations=1)
horizontal = cv2.dilate(horizontal, h_kernel, iterations=1)

v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
vertical = cv2.erode(binary, v_kernel, iterations=1)
vertical = cv2.dilate(vertical, v_kernel, iterations=1)

table_mask = cv2.bitwise_or(horizontal, vertical)

# ==========================
# Detect table cells via contours on table_mask
# ==========================
contours, _ = cv2.findContours(table_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

cells = []
for cnt in contours:
    x, y, w, h = cv2.boundingRect(cnt)
    area = w * h
    if area < 500:
        continue
    if area > img_area * 0.9:
        continue
    cells.append((area, x, y, w, h))

# ==========================
# Drop duplicate/nested cell bboxes (RETR_TREE yields inner+outer
# contours for the same grid cell) then take top-K by area
# ==========================
cells = dedup_bboxes(cells, CELL_DEDUP_IOU_THRESHOLD)
top_k = sorted(cells, key=lambda c: c[0], reverse=True)[:TOP_K]
print(f"Total cells: {len(cells)}  |  Top-{TOP_K} selected")

# ==========================
# Content mask: binary minus table lines (leaves only ink content)
# ==========================
content_mask = cv2.subtract(binary, table_mask)

# Dilate slightly to connect nearby stroke fragments of a sketch
sketch_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
content_mask = cv2.dilate(content_mask, sketch_kernel, iterations=1)

# ==========================
# Overview image
# ==========================
overview = image.copy()

# ==========================
# Process each top-k cell
# ==========================
for rank, (cell_area, x, y, w, h) in enumerate(top_k):

    # --- draw on overview ---
    cv2.rectangle(overview, (x, y), (x + w, y + h), (0, 0, 255), 2)
    cv2.putText(
        overview, f"#{rank}",
        (x + 4, y + 18),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
        (0, 200, 255), 1, cv2.LINE_AA,
    )

    # --- crop cell region from content mask (no table lines) ---
    pad = 3
    x1 = max(x - pad, 0)
    y1 = max(y - pad, 0)
    x2 = min(x + w + pad, img_w)
    y2 = min(y + h + pad, img_h)

    cell_content = content_mask[y1:y2, x1:x2].copy()
    cell_img     = image[y1:y2, x1:x2].copy()
    cell_w = x2 - x1
    cell_h = y2 - y1
    cell_px_area = cell_w * cell_h

    # --- find contours inside cell content ---
    inner_cnts, _ = cv2.findContours(
        cell_content,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    # --- filter: keep sketch-like contours, drop text noise & border remnants ---
    sketches = []
    for cnt in inner_cnts:
        area = cv2.contourArea(cnt)

        if area < MIN_SKETCH_AREA:
            continue
        if area > cell_px_area * MAX_SKETCH_AREA_RATIO:
            continue

        _, _, sw, sh = cv2.boundingRect(cnt)
        if sw < MIN_SKETCH_BBOX_WIDTH or sh < MIN_SKETCH_BBOX_HEIGHT:
            continue

        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        if hull_area == 0:
            continue
        solidity = area / hull_area

        if solidity < MIN_SOLIDITY or solidity > MAX_SOLIDITY:
            continue

        sketches.append(cnt)

    # --- draw sketch contours on the cell crop ---
    result_cell = cell_img.copy()
    cv2.drawContours(result_cell, sketches, -1, (0, 255, 0), 2)

    for j, cnt in enumerate(sketches):
        sx, sy, sw, sh = cv2.boundingRect(cnt)
        cv2.rectangle(result_cell, (sx, sy), (sx + sw, sy + sh), (0, 140, 255), 1)
        cv2.putText(
            result_cell, f"s{j}",
            (sx, max(sy - 3, 10)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38,
            (255, 60, 0), 1, cv2.LINE_AA,
        )

    label = "sketch" if sketches else "empty"
    out_path = os.path.join(
        OUTPUT_DIR,
        f"rank{rank:02d}_{label}{len(sketches)}.png",
    )
    cv2.imwrite(out_path, result_cell)
    print(
        f"  rank={rank:2d}  bbox=({x},{y},{w},{h})"
        f"  sketches={len(sketches)}  -> {os.path.basename(out_path)}"
    )

# ==========================
# Save overview
# ==========================

overview_path = os.path.join(OUTPUT_DIR, "overview_top_k.png")
cv2.imwrite(overview_path, overview)
print(f"\nOverview: {overview_path}")

# cv2.imshow("Table Mask", table_mask)
# cv2.imshow("Content Mask (no lines)", content_mask)
# cv2.imshow(f"Top-{TOP_K} Overview", overview)
cv2.waitKey(0)
cv2.destroyAllWindows()
