import cv2
import numpy as np

# ==========================
# Load image
# ==========================
image = cv2.imread("/home/nbc/nbc-docprocesssrv-python/detection_output/page002_annotated.png")
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# ==========================
# Binarize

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
horizontal = binary.copy()

horizontal_kernel = cv2.getStructuringElement(
    cv2.MORPH_RECT,
    (40, 1)
)

horizontal = cv2.erode(horizontal, horizontal_kernel, iterations=1)
horizontal = cv2.dilate(horizontal, horizontal_kernel, iterations=1)

# ==========================
# Detect vertical lines
# ==========================
vertical = binary.copy()

vertical_kernel = cv2.getStructuringElement(
    cv2.MORPH_RECT,
    (1, 40)
)

vertical = cv2.erode(vertical, vertical_kernel, iterations=1)
vertical = cv2.dilate(vertical, vertical_kernel, iterations=1)

# ==========================
# Combine lines
# ==========================
table_mask = cv2.bitwise_or(horizontal, vertical)

# ==========================
# Find contours
# ==========================
contours, hierarchy = cv2.findContours(
    table_mask,
    cv2.RETR_TREE,
    cv2.CHAIN_APPROX_SIMPLE,
)

result = image.copy()

cells = []

img_area = image.shape[0] * image.shape[1]

for cnt in contours:

    x, y, w, h = cv2.boundingRect(cnt)

    area = w * h

    # Ignore tiny contours
    if area < 500:
        continue

    # Ignore the outer table border
    if area > img_area * 0.9:
        continue

    cells.append((x, y, w, h))

# ==========================
# Sort cells
# ==========================
cells = sorted(cells, key=lambda b: (b[1], b[0]))

# ==========================
# Draw detected cells
# ==========================
for i, (x, y, w, h) in enumerate(cells):

    cv2.rectangle(
        result,
        (x, y),
        (x + w, y + h),
        (0, 0, 255),
        2,
    )

    cv2.putText(
        result,
        str(i),
        (x + 5, y + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 0, 0),
        1,
    )

print(f"Detected {len(cells)} cells")

cv2.imshow("Table Mask", table_mask)
cv2.imshow("Detected Cells", result)

cv2.waitKey(0)
cv2.destroyAllWindows()