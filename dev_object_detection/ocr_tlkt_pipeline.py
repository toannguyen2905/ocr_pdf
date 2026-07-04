r"""Pipeline OCR_tlkt: PDF gốc -> xóa text/ảnh -> tô trắng viền line bảng
(pdfplumber) -> render ảnh -> tìm bản vẽ kĩ thuật (contour) -> gộp bbox ->
json metadata + PDF vẽ bbox trên file gốc.

Theo flow trong sadasdasfas.drawio.png:

    PDF -> [remove text, image] -> PDF no text --------------------------+ bbox text
                |    |                    |                              v
                |    |        dùng pdfplumber tô trắng viền     tạo file json
                |    |        line bảng và get vị trí bảng      meta data trên
                |    |              |            \-> table box ->  file pdf gốc
                |    |        pdf no text, no line                       |
                |    |              |                                    +-> json metadata full file pdf
                |    |        rebuild pages image                        +-> file pdf được vẽ bbox
                |    |              |
                |    |    loop dùng contour tìm bản vẽ kĩ thuật
                |    |              |
                |    |    bboxs bản vẽ kĩ thuật -------------------------^
                |    |
                +----+-> bbox của image real được chèn vào ---------------^

Bước "remove text, image" xóa text VÀ ảnh raster thật (ảnh được chèn/nhúng
vào PDF), nhưng vẫn giữ nguyên đường vector (line art/bản vẽ kĩ thuật dạng
vector). Vị trí ảnh bị xóa được lưu lại thành "bbox của image real được chèn
vào" và gộp vào metadata cuối — vì vị trí ảnh đã biết chính xác, không cần
contour để tìm. Bước contour ở cuối chỉ để tìm bản vẽ kĩ thuật dạng vector còn
sót lại sau khi đã xóa text/ảnh/line bảng.

Mỗi ảnh real tách ra ở bước 1 còn được đưa qua model YOLO (yolo11s, exp-6.pt)
để tìm object bên trong ảnh đó (Bước 1b). Bbox object YOLO được quy đổi về
toạ độ trang PDF gốc và gộp vào metadata + PDF vẽ bbox cùng 4 loại bbox còn
lại (text, image, table, drawing).

Tham khảo:
  - Logic xóa text (PyMuPDF) từ remove_text_and_table_lines.py
  - Logic detect contour (OpenCV) từ techpack_visual_extractor_mk.py, dùng ở
    Bước 3-4 để tìm bản vẽ kĩ thuật

Input khai báo trực tiếp bằng biến trong main(), không dùng tham số dòng lệnh.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pdfplumber
import pymupdf

BBox = Tuple[float, float, float, float]  # (x0, y0, x1, y1) toạ độ PDF (point)


def _cells_touch(a: BBox, b: BBox, tol: float) -> bool:
    """True nếu cell a và b (mỗi cell = 1 ô lưới 4 cạnh) tiếp xúc nhau qua
    một CẠNH chung (không tính chạm nhau ở góc/1 điểm)."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b

    # cạnh trái/phải trùng nhau (kề ngang) và có đoạn chung theo trục y
    if abs(ax1 - bx0) <= tol or abs(ax0 - bx1) <= tol:
        if min(ay1, by1) - max(ay0, by0) > tol:
            return True

    # cạnh trên/dưới trùng nhau (kề dọc) và có đoạn chung theo trục x
    if abs(ay1 - by0) <= tol or abs(ay0 - by1) <= tol:
        if min(ax1, bx1) - max(ax0, bx0) > tol:
            return True

    return False


def _group_touching_cells(cells: List[BBox], tol: float = 1.5) -> List[List[BBox]]:
    """Gộp các cell thành từng cụm (Union-Find) theo quan hệ "tiếp xúc cạnh"
    (_cells_touch). Mỗi cụm là 1 nhóm cell liền kề nhau tạo thành lưới bảng
    thật; cell không tiếp xúc cell nào khác sẽ tự thành 1 cụm riêng (size 1)."""
    n = len(cells)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    for i in range(n):
        for j in range(i + 1, n):
            if _cells_touch(cells[i], cells[j], tol):
                union(i, j)

    groups: Dict[int, List[BBox]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(cells[i])
    return list(groups.values())


@dataclass
class Config:
    render_dpi: int = 200

    # Bước 2: tô trắng viền line bảng (pdfplumber). pad phải lớn hơn nửa độ
    # dày nét vẽ thực tế của đường kẻ để che hết hoàn toàn — thực tế gặp nét
    # kẻ dày tới 2.4pt (nửa dày ~1.2pt), pad=1.0 để lại 1 lát mỏng còn sót.
    table_line_pad: float = 3.0

    # Bước 3-4: tìm bản vẽ kĩ thuật bằng contour trên ảnh render
    obj_dilate_px: int = 12
    min_obj_side: int = 50
    min_obj_area: int = 6000
    min_fill: float = 0.003
    max_area_frac: float = 0.85
    max_dim_frac: float = 0.96
    min_aspect: float = 0.12
    max_aspect: float = 7.0

    # YOLO: detect object bên trong từng ảnh real đã tách ra ở bước 1
    yolo_model_path: str = "/home/nbc/dev_object_detect/exp-6.pt"
    yolo_conf: float = 0.25

    @property
    def scale(self) -> float:
        return self.render_dpi / 72.0


def _render_page(page: pymupdf.Page, cfg: Config) -> np.ndarray:
    """Render một trang PDF thành ảnh RGB ở dpi cấu hình."""
    pix = page.get_pixmap(matrix=pymupdf.Matrix(cfg.scale, cfg.scale), alpha=False)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)


def _bbox_px_to_pdf(b: Tuple[float, float, float, float], cfg: Config) -> BBox:
    x0, y0, x1, y1 = b
    return (x0 / cfg.scale, y0 / cfg.scale, x1 / cfg.scale, y1 / cfg.scale)


# ─── Bước 1: xóa text + ảnh, lấy bbox text + bbox ảnh real ───────────────────

def remove_text_and_images(
    input_pdf: Path, output_pdf: Path
) -> Tuple[Dict[int, List[BBox]], Dict[int, List[BBox]]]:
    """Xóa toàn bộ text và ảnh raster THẬT (ảnh được chèn/nhúng vào PDF), giữ
    nguyên đường vector (line art / bản vẽ kĩ thuật dạng vector) để các bước
    sau (tìm bảng, tìm bản vẽ kĩ thuật) chỉ còn phải xử lý line.

    Trả về (bbox text, bbox ảnh real) theo từng trang (toạ độ PDF gốc) — dùng
    ở bước tạo metadata cuối cùng. Vị trí ảnh đã biết chính xác từ PyMuPDF nên
    không cần contour để dò lại.
    """
    if input_pdf.resolve() == output_pdf.resolve():
        raise ValueError("File đầu vào và file đầu ra phải khác nhau.")

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    text_bboxes: Dict[int, List[BBox]] = {}
    image_bboxes: Dict[int, List[BBox]] = {}

    with pymupdf.open(input_pdf) as doc:
        for page in doc:
            page_num = page.number + 1

            boxes: List[BBox] = []
            for block in page.get_text("blocks"):
                x0, y0, x1, y1, text, _block_no, block_type = block
                if block_type != 0 or not text.strip():
                    continue
                boxes.append((x0, y0, x1, y1))
            if boxes:
                text_bboxes[page_num] = boxes

            img_boxes: List[BBox] = []
            for img in page.get_images(full=True):
                xref = img[0]
                for rect in page.get_image_rects(xref):
                    img_boxes.append((rect.x0, rect.y0, rect.x1, rect.y1))
            if img_boxes:
                image_bboxes[page_num] = img_boxes

            page.add_redact_annot(page.rect, fill=False, cross_out=False)
            page.apply_redactions(
                images=pymupdf.PDF_REDACT_IMAGE_REMOVE,
                graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                text=pymupdf.PDF_REDACT_TEXT_REMOVE,
            )
        doc.save(output_pdf, garbage=4, clean=True, deflate=True)

    total_text = sum(len(v) for v in text_bboxes.values())
    total_img = sum(len(v) for v in image_bboxes.values())
    print(f"  Đã xóa text/ảnh, thu {total_text} bbox text, {total_img} bbox ảnh -> {output_pdf}")
    return text_bboxes, image_bboxes


# ─── Bước 1b: chạy YOLO trên từng ảnh real đã tách ra ────────────────────────

def detect_objects_with_yolo(
    source_pdf: Path,
    image_bboxes: Dict[int, List[BBox]],
    cfg: Config,
) -> Dict[int, List[BBox]]:
    """Với mỗi ảnh real đã tách ra ở bước 1 (image_bboxes), cắt đúng vùng ảnh
    đó ra từ trang PDF gốc rồi chạy model YOLO (yolo11s, exp-6.pt) để tìm
    object bên trong. Bbox object YOLO trả về (toạ độ local trong ảnh crop)
    được cộng offset vị trí ảnh trên trang để quy đổi về toạ độ PDF gốc,
    dùng chung hệ toạ độ với text/table/drawing box.
    """
    from ultralytics import YOLO

    model = YOLO(cfg.yolo_model_path)
    object_bboxes: Dict[int, List[BBox]] = {}

    with pymupdf.open(source_pdf) as doc:
        for page in doc:
            page_num = page.number + 1
            boxes = image_bboxes.get(page_num, [])
            if not boxes:
                continue

            render = _render_page(page, cfg)
            img_h, img_w = render.shape[:2]
            found: List[BBox] = []

            for bbox in boxes:
                x0, y0, x1, y1 = bbox
                px0 = max(0, int(x0 * cfg.scale))
                py0 = max(0, int(y0 * cfg.scale))
                px1 = min(img_w, int(x1 * cfg.scale))
                py1 = min(img_h, int(y1 * cfg.scale))
                if px1 <= px0 or py1 <= py0:
                    continue

                crop = render[py0:py1, px0:px1]
                results = model.predict(crop, conf=cfg.yolo_conf, verbose=False)
                for result in results:
                    for det_box in result.boxes:
                        bx0, by0, bx1, by1 = det_box.xyxy[0].tolist()
                        found.append(_bbox_px_to_pdf(
                            (px0 + bx0, py0 + by0, px0 + bx1, py0 + by1), cfg
                        ))

            if found:
                object_bboxes[page_num] = found
            print(f"  Trang {page_num}: {len(found)} object YOLO trong {len(boxes)} ảnh")

    total = sum(len(v) for v in object_bboxes.values())
    print(f"  YOLO tìm được tổng {total} object")
    return object_bboxes


# ─── Bước 2: xóa line bảng + lấy vị trí bảng ("table box") ───────────────────

def _find_table_cells_by_pdfplumber(pdf_path: Path) -> Dict[int, List[BBox]]:
    """Dùng pdfplumber tìm bảng (find_tables, vertical/horizontal_strategy=
    "lines") rồi lấy TỪNG CELL (ô lưới) của các bảng đó. Thuật toán tìm cell
    của pdfplumber vốn dựa trên tìm giao điểm giữa các cạnh ngang/dọc rồi
    ghép thành hình chữ nhật nhỏ nhất khép kín — tương đương ý tưởng đồ thị
    "mỗi đầu mút cạnh là 1 node, chỉ giữ cạnh thuộc chu trình hình chữ nhật",
    nên mỗi cell trả về đã được đảm bảo là 1 hình chữ nhật hợp lệ.

    Trả về list cell (CHƯA gộp cụm) theo từng trang, toạ độ PDF gốc.
    """
    table_settings = {"vertical_strategy": "lines", "horizontal_strategy": "lines"}
    cell_bboxes: Dict[int, List[BBox]] = {}

    with pdfplumber.open(pdf_path) as plumber_pdf:
        for page_index, plumber_page in enumerate(plumber_pdf.pages):
            page_num = page_index + 1
            tables = plumber_page.find_tables(table_settings=table_settings)
            cells: List[BBox] = [
                tuple(cell)
                for table in tables
                for cell in table.cells
                if cell is not None
            ]
            if cells:
                cell_bboxes[page_num] = cells

    return cell_bboxes


def _cell_border_rects(cell: BBox, pad: float) -> List[pymupdf.Rect]:
    """Trả về 4 dải hình chữ nhật MỎNG bao quanh 4 cạnh (trên/dưới/trái/
    phải) của 1 cell — chỉ để tô trắng ĐÈ LÊN ĐƯỜNG KẺ, KHÔNG tô cả vùng bên
    trong cell, để giữ nguyên nội dung/vector khác (nếu có) nằm trong cell."""
    x0, y0, x1, y1 = cell
    return [
        pymupdf.Rect(x0 - pad, y0 - pad, x1 + pad, y0 + pad),  # cạnh trên
        pymupdf.Rect(x0 - pad, y1 - pad, x1 + pad, y1 + pad),  # cạnh dưới
        pymupdf.Rect(x0 - pad, y0 - pad, x0 + pad, y1 + pad),  # cạnh trái
        pymupdf.Rect(x1 - pad, y0 - pad, x1 + pad, y1 + pad),  # cạnh phải
    ]


def _find_axis_aligned_edges_by_pdfplumber(pdf_path: Path) -> Dict[int, List[BBox]]:
    """Lấy TOÀN BỘ line/rect ngang-dọc thô của pdfplumber (page.lines +
    page.rects, CHƯA qua suy luận cell) theo từng trang.

    Dùng để tô trắng thêm những đoạn kẻ/tick mark ngắn nằm bên trong 1 bảng
    hợp lệ nhưng bản thân không tự khép kín thành 1 cell hoàn chỉnh (thiếu
    cạnh đối diện để pdfplumber ghép thành hình chữ nhật) — nên không nằm
    trong bbox của bất kỳ cell nào ở _find_table_cells_by_pdfplumber, dẫn
    đến không được tô trắng dù nó rõ ràng là 1 phần của bảng.

    Chỉ lấy edge NGANG/DỌC (bỏ line chéo) vì bản vẽ kĩ thuật/annotation
    (VD mũi tên) thường là nét chéo — pdfplumber.lines/rects vốn chỉ trả về
    edge ngang/dọc từ content stream chính, KHÔNG bao gồm annotation (mũi
    tên trong PDF thường là 1 annotation riêng, không nằm trong page.lines).

    Trả về list bbox (x0,y0,x1,y1) của từng edge theo từng trang.
    """
    edge_bboxes: Dict[int, List[BBox]] = {}

    with pdfplumber.open(pdf_path) as plumber_pdf:
        for page_index, plumber_page in enumerate(plumber_pdf.pages):
            page_num = page_index + 1
            edges: List[BBox] = []
            for e in list(plumber_page.lines) + list(plumber_page.rects):
                x0, x1 = sorted((e["x0"], e["x1"]))
                y0, y1 = sorted((e["top"], e["bottom"]))
                edges.append((x0, y0, x1, y1))
            if edges:
                edge_bboxes[page_num] = edges

    return edge_bboxes


def _bbox_inside(inner: BBox, outer: BBox, tol: float) -> bool:
    """True nếu bbox `inner` nằm trọn trong bbox `outer` (có bù tol)."""
    ix0, iy0, ix1, iy1 = inner
    ox0, oy0, ox1, oy1 = outer
    return ix0 >= ox0 - tol and iy0 >= oy0 - tol and ix1 <= ox1 + tol and iy1 <= oy1 + tol


def remove_table_lines_and_get_tables(
    pdf_path: Path, output_pdf: Path, cfg: Config
) -> Dict[int, List[BBox]]:
    """Tìm line bảng bằng pdfplumber (_find_table_cells_by_pdfplumber) — lúc
    này trang chỉ còn line vector vì đã xóa text/ảnh ở bước 1 — rồi CHE các
    đường kẻ khung bảng đó bằng các dải hình chữ nhật TÔ TRẮNG vẽ đè lên
    (không dùng redact annotation, không đụng/xóa trực tiếp vector gốc —
    line bảng vẫn còn nguyên trong PDF nhưng bị che bởi khối trắng vẽ sau
    đó, nên các bước sau (render ảnh, tìm bản vẽ kĩ thuật) không còn thấy nó
    nữa).

    CHỈ tô trắng viền MỎNG của từng cell (_cell_border_rects), KHÔNG tô kín
    cả vùng bbox cell/cụm bảng — để giữ nguyên nội dung bên trong cell (nếu
    có vector khác không phải đường kẻ bảng nằm trong đó thì không bị xoá
    theo).

    Lấy TỪNG CELL (ô lưới, pdfplumber đã đảm bảo là hình chữ nhật hợp lệ),
    gộp cell thành từng cụm theo quan hệ "tiếp xúc cạnh" với cell khác
    (_group_touching_cells). Chỉ che (tô trắng viền) những cụm có >= 2 cell
    tiếp xúc nhau — tức lưới bảng thật. Cell đứng riêng lẻ, không cạnh nào
    chạm cell khác (không có "cell cha") thì bỏ qua, không tô — vì đây rất
    có thể là 1 hình chữ nhật vector đơn lẻ (một phần bản vẽ kĩ thuật, 1
    khung/frame), không phải line bảng thật.

    Sau đó quét thêm toàn bộ line/rect thô của pdfplumber
    (_find_axis_aligned_edges_by_pdfplumber) nằm TRỌN trong bbox 1 cụm bảng
    hợp lệ, tô trắng luôn — bù cho những đoạn kẻ/tick mark ngắn không tự
    khép kín thành cell (thiếu cạnh đối diện) nên bị bỏ sót ở bước tô viền
    cell. Chỉ lấy edge ngang/dọc nên không đụng tới nét chéo (bản vẽ kĩ
    thuật/mũi tên thường vẽ chéo, với PDF thực tế còn thường là annotation
    riêng — không nằm trong page.lines/rects của pdfplumber).

    Vì chỉ vẽ đè khối trắng lên trên (không redact vector), cách này tránh
    hoàn toàn các vấn đề đã gặp với PyMuPDF redaction: REMOVE_IF_TOUCHED xóa
    lan sang path vector kéo dài ra ngoài bảng (bản vẽ kĩ thuật bị xóa
    theo), còn REMOVE_IF_COVERED trên nhiều redact annotation nhỏ chồng
    nhau lại không ổn định (thực nghiệm thấy PyMuPDF bỏ sót không xóa tuỳ
    số lượng annotation khác trên trang). Tô trắng không phụ thuộc 2 vấn đề
    đó vì không thao tác lên vector path nào cả.

    Trả về bbox từng cụm bảng hợp lệ theo từng trang (toạ độ PDF gốc) — dùng
    cho metadata, KHÔNG phải vùng bị tô trắng (chỉ viền cell mới bị tô).
    """
    if pdf_path.resolve() == output_pdf.resolve():
        raise ValueError("PDF nguồn và PDF output phải khác nhau.")

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    pad = cfg.table_line_pad
    cells_by_page = _find_table_cells_by_pdfplumber(pdf_path)
    edges_by_page = _find_axis_aligned_edges_by_pdfplumber(pdf_path)
    table_bboxes: Dict[int, List[BBox]] = {}

    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            page_num = page.number + 1
            all_cells = cells_by_page.get(page_num, [])
            if not all_cells:
                print(f"  Trang {page_num}: không tìm thấy bảng, bỏ qua")
                continue

            groups = _group_touching_cells(all_cells, tol=max(pad, 1.5))

            bboxes: List[BBox] = []
            n_skipped = 0
            for group in groups:
                if len(group) < 2:
                    n_skipped += 1
                    continue
                x0 = min(c[0] for c in group)
                y0 = min(c[1] for c in group)
                x1 = max(c[2] for c in group)
                y1 = max(c[3] for c in group)
                bboxes.append((x0, y0, x1, y1))

                for cell in group:
                    for rect in _cell_border_rects(cell, pad):
                        page.draw_rect(
                            rect, color=None, fill=(1, 1, 1), fill_opacity=1, overlay=True
                        )

            if not bboxes:
                print(
                    f"  Trang {page_num}: {len(all_cells)} cell nhưng toàn cô lập, bỏ qua"
                )
                continue

            n_extra = 0
            for edge in edges_by_page.get(page_num, []):
                if any(_bbox_inside(edge, b, tol=2.0) for b in bboxes):
                    ex0, ey0, ex1, ey1 = edge
                    rect = pymupdf.Rect(ex0 - pad, ey0 - pad, ex1 + pad, ey1 + pad)
                    page.draw_rect(rect, color=None, fill=(1, 1, 1), fill_opacity=1, overlay=True)
                    n_extra += 1

            table_bboxes[page_num] = bboxes

            print(
                f"  Trang {page_num}: tô trắng viền {len(bboxes)} cụm bảng "
                f"({len(all_cells)} cell, bỏ qua {n_skipped} cell cô lập, "
                f"+{n_extra} line lẻ trong bảng)"
            )

        doc.save(output_pdf, garbage=4, clean=True, deflate=True)

    print(f"  Đã tạo PDF không text, không line bảng -> {output_pdf}")
    return table_bboxes


# ─── Bước 3-4: rebuild ảnh trang + contour tìm bản vẽ kĩ thuật ───────────────

def find_technical_drawings(pdf_path: Path, cfg: Config) -> Dict[int, List[BBox]]:
    """Loop qua từng trang: render ảnh rồi dùng contour (OpenCV) tìm bản vẽ
    kĩ thuật còn sót lại (chỉ còn line vector vì text/ảnh/line bảng đã bị xóa).

    Trả về bbox bản vẽ kĩ thuật theo từng trang, quy đổi lại về toạ độ PDF gốc.
    """
    drawing_bboxes: Dict[int, List[BBox]] = {}

    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            page_num = page.number + 1
            img = _render_page(page, cfg)
            img_h, img_w = img.shape[:2]

            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            _, binary = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)

            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (cfg.obj_dilate_px, cfg.obj_dilate_px))
            dilated = cv2.dilate(binary, kernel, iterations=1)
            contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            page_px = img_w * img_h
            boxes_px: List[Tuple[int, int, int, int]] = []
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                if w < cfg.min_obj_side or h < cfg.min_obj_side or w * h < cfg.min_obj_area:
                    continue
                if w * h / page_px > cfg.max_area_frac:
                    continue
                if w > img_w * cfg.max_dim_frac or h > img_h * cfg.max_dim_frac:
                    continue
                aspect = w / max(h, 1)
                if not (cfg.min_aspect <= aspect <= cfg.max_aspect):
                    continue
                fill = (binary[y:y + h, x:x + w] > 0).sum() / (w * h)
                if fill < cfg.min_fill:
                    continue
                boxes_px.append((x, y, x + w, y + h))

            if boxes_px:
                drawing_bboxes[page_num] = [_bbox_px_to_pdf(b, cfg) for b in boxes_px]
            print(f"  Trang {page_num}: {len(boxes_px)} bản vẽ kĩ thuật")

    return drawing_bboxes


# ─── Bước 5: tạo json metadata + vẽ bbox lên PDF gốc ─────────────────────────

def _round_bbox(b: BBox) -> List[float]:
    return [round(v, 2) for v in b]


def build_metadata(
    source_pdf: Path,
    text_bboxes: Dict[int, List[BBox]],
    image_bboxes: Dict[int, List[BBox]],
    table_bboxes: Dict[int, List[BBox]],
    drawing_bboxes: Dict[int, List[BBox]],
    yolo_object_bboxes: Dict[int, List[BBox]],
) -> dict:
    """Gộp bbox text, bbox ảnh real, table box, bbox bản vẽ kĩ thuật (vector)
    và bbox object YOLO (tách từ trong ảnh real) thành metadata trên file PDF
    gốc -> "json metadata full file pdf" trong flow."""
    all_pages = sorted(
        set(text_bboxes) | set(image_bboxes) | set(table_bboxes)
        | set(drawing_bboxes) | set(yolo_object_bboxes)
    )
    return {
        "source_pdf": str(source_pdf),
        "pages": [
            {
                "page": p,
                "text_boxes": [_round_bbox(b) for b in text_bboxes.get(p, [])],
                "image_boxes": [_round_bbox(b) for b in image_bboxes.get(p, [])],
                "table_boxes": [_round_bbox(b) for b in table_bboxes.get(p, [])],
                "drawing_boxes": [_round_bbox(b) for b in drawing_bboxes.get(p, [])],
                "yolo_object_boxes": [_round_bbox(b) for b in yolo_object_bboxes.get(p, [])],
            }
            for p in all_pages
        ],
    }


def draw_bboxes_on_original(
    source_pdf: Path,
    text_bboxes: Dict[int, List[BBox]],
    image_bboxes: Dict[int, List[BBox]],
    table_bboxes: Dict[int, List[BBox]],
    drawing_bboxes: Dict[int, List[BBox]],
    yolo_object_bboxes: Dict[int, List[BBox]],
    output_pdf: Path,
) -> None:
    """Vẽ 5 loại bbox lên chính PDF gốc: text (xám), ảnh real (cam), table
    (xanh dương), bản vẽ kĩ thuật vector (đỏ), object YOLO (tím) -> "file pdf
    được vẽ bbox" trong flow."""
    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    with pymupdf.open(source_pdf) as doc:
        for page in doc:
            page_num = page.number + 1
            for b in text_bboxes.get(page_num, []):
                page.draw_rect(pymupdf.Rect(b), color=(0.5, 0.5, 0.5), width=0.75)
            for b in image_bboxes.get(page_num, []):
                page.draw_rect(pymupdf.Rect(b), color=(1.0, 0.55, 0.0), width=1.2)
            for b in table_bboxes.get(page_num, []):
                page.draw_rect(pymupdf.Rect(b), color=(0.1, 0.3, 1.0), width=1.2)
            for b in drawing_bboxes.get(page_num, []):
                page.draw_rect(pymupdf.Rect(b), color=(0.9, 0.1, 0.1), width=1.5)
            for b in yolo_object_bboxes.get(page_num, []):
                page.draw_rect(pymupdf.Rect(b), color=(0.6, 0.0, 0.8), width=1.5)
        doc.save(output_pdf, garbage=4, clean=True, deflate=True)

    print(f"  Đã vẽ bbox lên PDF gốc -> {output_pdf}")


# ─── Pipeline chính ───────────────────────────────────────────────────────────

def run(input_pdf: Path, out_dir: Path, cfg: Config | None = None) -> dict:
    cfg = cfg or Config()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = input_pdf.stem

    no_text_pdf = out_dir / f"{stem}_no_text_no_image.pdf"
    no_lines_pdf = out_dir / f"{stem}_no_text_no_lines.pdf"
    metadata_path = out_dir / f"{stem}_metadata.json"
    bbox_pdf_path = out_dir / f"{stem}_bbox.pdf"

    print(f"PDF: {input_pdf.name}")

    print("Bước 1: xóa text, ảnh real...")
    text_bboxes, image_bboxes = remove_text_and_images(input_pdf, no_text_pdf)

    print("Bước 1b: chạy YOLO trên từng ảnh real đã tách ra...")
    yolo_object_bboxes = detect_objects_with_yolo(input_pdf, image_bboxes, cfg)

    print("Bước 2: tô trắng viền đường kẻ bảng, lấy vị trí bảng (pdfplumber)...")
    table_bboxes = remove_table_lines_and_get_tables(no_text_pdf, no_lines_pdf, cfg)

    print("Bước 3-4: render ảnh trang, tìm bản vẽ kĩ thuật vector (contour)...")
    drawing_bboxes = find_technical_drawings(no_lines_pdf, cfg)

    print("Bước 5: tạo metadata json + vẽ bbox lên PDF gốc...")
    metadata = build_metadata(input_pdf, text_bboxes, image_bboxes, table_bboxes, drawing_bboxes, yolo_object_bboxes)
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    draw_bboxes_on_original(
        input_pdf, text_bboxes, image_bboxes, table_bboxes, drawing_bboxes, yolo_object_bboxes, bbox_pdf_path
    )

    print(f"Xong. Metadata: {metadata_path}")
    print(f"Xong. PDF bbox: {bbox_pdf_path}")
    return metadata


def main() -> None:
    input_pdf = Path("/home/nbc/dev_object_detect/pdf_2/MAGGIE.pdf")
    out_dir = Path("/home/nbc/dev_object_detect/dev_object_detection/ocr_tlkt_output") / input_pdf.stem
    run(input_pdf, out_dir)


if __name__ == "__main__":
    main()
