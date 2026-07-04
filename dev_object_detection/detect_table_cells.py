import cv2
import numpy as np
import os

# ==========================
# Config
# ==========================
IMAGE_PATH = "/home/nbc/nbc-docprocesssrv-python/page05_residual.png"
OUTPUT_DIR = "/home/nbc/nbc-docprocesssrv-python/detection_output/cells"
TOP_K = 10  # number of largest cells to process

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================
# Load image
# ==========================
image = cv2.imread(IMAGE_PATH)
assert image is not None, f"Cannot read image: {IMAGE_PATH}"
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

img_h, img_w = image.shape[:2]
img_area = img_h * img_w

# ==========================
# Binarize (invert so lines are white)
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
# Detect horizontal lines
# ==========================
h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
horizontal = cv2.erode(binary, h_kernel, iterations=1)
horizontal = cv2.dilate(horizontal, h_kernel, iterations=1)

# ==========================
# Detect vertical lines
# ==========================
v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
vertical = cv2.erode(binary, v_kernel, iterations=1)
vertical = cv2.dilate(vertical, v_kernel, iterations=1)

# ==========================
# Build table mask & find contours
# ==========================
table_mask = cv2.bitwise_or(horizontal, vertical)

contours, _ = cv2.findContours(
    table_mask,
    cv2.RETR_TREE,
    cv2.CHAIN_APPROX_SIMPLE,
)

# ==========================
# Collect valid cells (filter noise + full-image border)
# ==========================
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
# Top-K cells by area (largest first)
# ==========================
cells_sorted_by_area = sorted(cells, key=lambda c: c[0], reverse=True)
top_k_cells = cells_sorted_by_area[:TOP_K]

print(f"Total valid cells: {len(cells)}  |  Processing top-{TOP_K}")

# ==========================
# For each top-k cell: crop + find inner contours
# ==========================
overview = image.copy()

for rank, (area, x, y, w, h) in enumerate(top_k_cells):

    # --- draw on overview ---
    cv2.rectangle(overview, (x, y), (x + w, y + h), (0, 0, 255), 2)
    cv2.putText(
        overview,
        f"#{rank}",
        (x + 4, y + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 200, 255),
        1,
        cv2.LINE_AA,
    )

    # --- crop cell from original image ---
    pad = 2
    x1 = max(x - pad, 0)
    y1 = max(y - pad, 0)
    x2 = min(x + w + pad, img_w)
    y2 = min(y + h + pad, img_h)
    cell_crop = image[y1:y2, x1:x2].copy()

    # --- find contours inside the cropped cell ---
    cell_gray = cv2.cvtColor(cell_crop, cv2.COLOR_BGR2GRAY)
    _, cell_bin = cv2.threshold(cell_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    inner_contours, _ = cv2.findContours(
        cell_bin,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    # filter tiny noise inside the cell
    min_inner_area = 50
    inner_contours = [c for c in inner_contours if cv2.contourArea(c) >= min_inner_area]

    cell_result = cell_crop.copy()
    cv2.drawContours(cell_result, inner_contours, -1, (0, 255, 0), 1)

    # label each inner contour
    for j, ic in enumerate(inner_contours):
        ix, iy, iw, ih = cv2.boundingRect(ic)
        cv2.putText(
            cell_result,
            str(j),
            (ix, iy - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 100, 0),
            1,
            cv2.LINE_AA,
        )

    out_path = os.path.join(OUTPUT_DIR, f"cell_rank{rank:02d}_inner{len(inner_contours)}.png")
    cv2.imwrite(out_path, cell_result)
    print(f"  rank={rank}  bbox=({x},{y},{w},{h})  inner_contours={len(inner_contours)}  -> {out_path}")

# ==========================
# Save & show overview
# ==========================
overview_path = os.path.join(OUTPUT_DIR, "overview_top_k.png")
cv2.imwrite(overview_path, overview)
print(f"\nOverview saved: {overview_path}")

# cv2.imshow("Table Mask", table_mask)
cv2.imwrite(os.path.join(OUTPUT_DIR, "table_mask.png"), table_mask)

# cv2.imshow(f"Top-{TOP_K} Cells Overview", overview)
cv2.imwrite(os.path.join(OUTPUT_DIR, "overview_top_k.png"), overview)
cv2.waitKey(0)
cv2.destroyAllWindows()
