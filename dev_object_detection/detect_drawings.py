
import os
import json
import cv2
import numpy as np
import fitz  # PyMuPDF


# ─── NMS helper ─────────────────────────────────────────────────────────────

def _nms(boxes: list[tuple], overlap_thresh: float = 0.4) -> list[tuple]:
    """Non-Maximum Suppression — loại bỏ box trùng lặp."""
    if not boxes:
        return []

    rects = np.array(boxes, dtype=float)
    x1, y1 = rects[:, 0], rects[:, 1]
    x2 = rects[:, 0] + rects[:, 2]
    y2 = rects[:, 1] + rects[:, 3]
    areas = rects[:, 2] * rects[:, 3]
    order = areas.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        ix1 = np.maximum(x1[i], x1[order[1:]])
        iy1 = np.maximum(y1[i], y1[order[1:]])
        ix2 = np.minimum(x2[i], x2[order[1:]])
        iy2 = np.minimum(y2[i], y2[order[1:]])
        iw = np.maximum(0, ix2 - ix1)
        ih = np.maximum(0, iy2 - iy1)
        inter = iw * ih
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[np.where(iou <= overlap_thresh)[0] + 1]

    return [tuple(map(int, boxes[k])) for k in keep]


# ─── Main class ──────────────────────────────────────────────────────────────

class DrawingDetector:

    def __init__(
        self,
        dpi: int = 150,
        min_drawing_area: int = 8_000,
        max_aspect_ratio: float = 8.0,
        canny_low: int = 30,
        canny_high: int = 100,
        close_ksize: int = 15,
        dilate_ksize: int = 10,
        dilate_iter: int = 1,
    ):
        self.dpi = dpi
        self.min_drawing_area = min_drawing_area
        self.max_aspect_ratio = max_aspect_ratio
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.close_ksize = close_ksize
        self.dilate_ksize = dilate_ksize
        self.dilate_iter = dilate_iter

    # ── PDF rendering ─────────────────────────────────────────────────────

    def _render_page(self, page: fitz.Page) -> np.ndarray:
        """Render trang PDF thành ảnh BGR (numpy array)."""
        zoom = self.dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, 3
        )
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


    def _preprocess(self, bgr: np.ndarray) -> np.ndarray:
        """Grayscale + CLAHE + GaussianBlur. Output: grayscale 8-bit."""
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        return gray


    def _detect(self, gray: np.ndarray) -> list[tuple]:

        edges = cv2.Canny(gray, self.canny_low, self.canny_high)

        close_k = cv2.getStructuringElement(
            cv2.MORPH_RECT, (self.close_ksize, self.close_ksize)
        )
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, close_k)

        dilate_k = cv2.getStructuringElement(
            cv2.MORPH_RECT, (self.dilate_ksize, self.dilate_ksize)
        )
        dilated = cv2.dilate(closed, dilate_k, iterations=self.dilate_iter)

        contours, _ = cv2.findContours(
            dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        boxes = []
        page_area = gray.shape[0] * gray.shape[1]

        for cnt in contours:
            area = cv2.contourArea(cnt)

            if area < self.min_drawing_area:
                continue

            if area > page_area * 0.90:
                continue

            x, y, w, h = cv2.boundingRect(cnt)

            ratio = max(w, h) / (min(w, h) + 1e-6)
            if ratio > self.max_aspect_ratio:
                continue

            boxes.append((x, y, w, h))

        return boxes


    def _annotate(
        self,
        bgr: np.ndarray,
        boxes: list[tuple],
        color: tuple = (0, 200, 0),
        thickness: int = 3,
    ) -> np.ndarray:
        result = bgr.copy()
        for i, (x, y, w, h) in enumerate(boxes):
            cv2.rectangle(result, (x, y), (x + w, y + h), color, thickness)
            cv2.putText(
                result,
                f"Drawing {i + 1}",
                (x, max(y - 8, 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
                cv2.LINE_AA,
            )
        return result


    def detect_page(self, bgr: np.ndarray) -> dict:

        gray = self._preprocess(bgr)
        edges = cv2.Canny(gray, self.canny_low, self.canny_high)

        raw_boxes = self._detect(gray)
        final_boxes = _nms(raw_boxes, overlap_thresh=0.4)
        annotated = self._annotate(bgr, final_boxes)

        return {
            "boxes": final_boxes,
            "annotated": annotated,
            "edges": edges,
        }

    def process_pdf(
        self,
        pdf_path: str,
        output_dir: str,
        save_annotated: bool = True,
        save_edges: bool = False,
        save_json: bool = True,
    ) -> list[dict]:

        os.makedirs(output_dir, exist_ok=True)

        pdf = fitz.open(pdf_path)
        results = []

        print(f"[INFO] Đang xử lý: {pdf_path}  ({len(pdf)} trang)")

        for page in pdf:
            page_num = page.number + 1
            print(f"  [PAGE {page_num}] Rendering...", end=" ", flush=True)

            bgr = self._render_page(page)
            result = self.detect_page(bgr)

            boxes = result["boxes"]
            print(f"→ {len(boxes)} bản vẽ")

            crops = []
            for i, (x, y, w, h) in enumerate(boxes):
                crop_path = os.path.join(
                    output_dir, f"page{page_num:03d}_drawing{i + 1:02d}.png"
                )
                cv2.imwrite(crop_path, bgr[y : y + h, x : x + w])
                crops.append(crop_path)

            annotated_path = None
            if save_annotated:
                annotated_path = os.path.join(
                    output_dir, f"page{page_num:03d}_annotated.png"
                )
                cv2.imwrite(annotated_path, result["annotated"])

            edges_path = None
            if save_edges:
                edges_path = os.path.join(
                    output_dir, f"page{page_num:03d}_edges.png"
                )
                cv2.imwrite(edges_path, result["edges"])

            results.append(
                {
                    "page": page_num,
                    "detections": len(boxes),
                    "boxes": [{"x": x, "y": y, "w": w, "h": h} for x, y, w, h in boxes],
                    "crops": crops,
                    "annotated": annotated_path,
                    "edges": edges_path,
                }
            )

        pdf.close()

        if save_json:
            report_path = os.path.join(output_dir, "detection_report.json")
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(
                    {"source_pdf": os.path.abspath(pdf_path), "pages": results},
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
            print(f"[INFO] Report đã lưu: {report_path}")

        return results



def detect_from_image(
    image_path: str,
    output_dir: str,
    detector: "DrawingDetector | None" = None,
    save_annotated: bool = True,
    save_edges: bool = False,
    save_crops: bool = True,
    save_json: bool = True,
) -> dict:

    if detector is None:
        detector = DrawingDetector()

    os.makedirs(output_dir, exist_ok=True)

    bgr = cv2.imread(image_path)
    if bgr is None:
        raise FileNotFoundError(f"Không đọc được ảnh: {image_path}")

    basename = os.path.splitext(os.path.basename(image_path))[0]
    print(f"[INFO] Xử lý ảnh: {image_path}  ({bgr.shape[1]}×{bgr.shape[0]} px)")

    gray = detector._preprocess(bgr)
    edges = cv2.Canny(gray, detector.canny_low, detector.canny_high)

    raw_boxes = detector._detect(gray)
    final_boxes = _nms(raw_boxes, overlap_thresh=0.4)

    print(f"  → Detect được {len(final_boxes)} bản vẽ")

    crops = []
    if save_crops:
        for i, (x, y, w, h) in enumerate(final_boxes):
            crop_path = os.path.join(output_dir, f"{basename}_drawing{i + 1:02d}.png")
            cv2.imwrite(crop_path, bgr[y : y + h, x : x + w])
            crops.append(crop_path)
            print(f"    Crop {i + 1}: {crop_path}")

    annotated_path = None
    if save_annotated:
        annotated = detector._annotate(bgr, final_boxes)
        annotated_path = os.path.join(output_dir, f"{basename}_annotated.png")
        cv2.imwrite(annotated_path, annotated)
        print(f"  Annotated: {annotated_path}")

    edges_path = None
    if save_edges:
        edges_path = os.path.join(output_dir, f"{basename}_edges.png")
        cv2.imwrite(edges_path, edges)
        print(f"  Edges: {edges_path}")

    result = {
        "source_image": os.path.abspath(image_path),
        "detections": len(final_boxes),
        "boxes": [{"x": x, "y": y, "w": w, "h": h} for x, y, w, h in final_boxes],
        "crops": crops,
        "annotated": annotated_path,
        "edges": edges_path,
    }

    if save_json:
        report_path = os.path.join(output_dir, f"{basename}_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"  Report: {report_path}")

    return result


def detect_from_image_dir(
    image_dir: str,
    output_dir: str,
    exts: tuple = (".png", ".jpg", ".jpeg", ".bmp", ".tiff"),
    detector: "DrawingDetector | None" = None,
    **kwargs,
) -> list[dict]:

    if detector is None:
        detector = DrawingDetector()

    files = sorted(
        f for f in os.listdir(image_dir)
        if os.path.splitext(f)[1].lower() in exts
    )

    if not files:
        print(f"[WARN] Không tìm thấy ảnh nào trong: {image_dir}")
        return []

    print(f"[INFO] Tìm thấy {len(files)} ảnh trong {image_dir}")
    results = []
    for fname in files:
        try:
            r = detect_from_image(
                image_path=os.path.join(image_dir, fname),
                output_dir=output_dir,
                detector=detector,
                **kwargs,
            )
            results.append(r)
        except Exception as e:
            print(f"  [ERROR] {fname}: {e}")

    # Tổng hợp report
    summary_path = os.path.join(output_dir, "batch_report.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n[INFO] Batch report: {summary_path}")

    total = sum(r["detections"] for r in results)
    print(f"[INFO] Tổng bản vẽ detect được: {total} / {len(files)} ảnh")
    return results


# ─── Entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    detector = DrawingDetector(
        dpi=150,
        min_drawing_area=8_000,
        max_aspect_ratio=8.0,
        canny_low=30,
        canny_high=100,
        close_ksize=15,
        dilate_ksize=30,
        dilate_iter=2,
    )
    imdir = "/home/nbc/nbc-docprocesssrv-python/result.png"

    
    result = detect_from_image(
        image_path=imdir,
        output_dir="detection_output",
        detector=detector,
        save_annotated=True,
        save_edges=True,
        save_crops=True,
        save_json=True,
    )
    print("\n=== KẾT QUẢ ===")
    print(f"Detect được: {result['detections']} bản vẽ")
    for b in result["boxes"]:
        print(f"  Box: x={b['x']}, y={b['y']}, w={b['w']}, h={b['h']}")
