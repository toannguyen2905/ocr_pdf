"""Pipeline tìm bbox bản vẽ trong PDF techpack:

  1. Xóa toàn bộ text (PyMuPDF), giữ nguyên ảnh và đường vector.
  2. Tìm bảng + cell bằng pdfplumber (trên PDF đã xóa text).
  3. Xóa đường viền của từng cell (chỉ xóa line, không xóa nội dung cell) —
     khớp theo bbox từng cell thay vì bbox cả bảng.
  4. Render trang (đã sạch text + line cell) thành ảnh, dùng OpenCV
     (find_objects, port từ techpack_visual_extractor_mk.py) để tìm bbox
     bản vẽ.
  5. Vẽ ngược các bbox đó (vector rect) lên một bản copy của PDF gốc.

Input khai báo trực tiếp bằng biến trong main(), không dùng tham số dòng lệnh.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import pdfplumber
import pymupdf
from PIL import Image

BBox = Tuple[int, int, int, int]  # (x0, y0, x1, y1) pixel coords


# ─── Config ───────────────────────────────────────────────────────────────────


@dataclass
class Config:
    render_dpi: int = 200

    # Object detection (trên ảnh đã sạch text + line cell)
    obj_dilate_px: int = 12
    min_obj_side: int = 50
    min_obj_area: int = 6000
    min_fill: float = 0.003
    bloat_fill: float = 0.010
    max_area_frac: float = 0.85
    max_dim_frac: float = 0.96
    min_aspect: float = 0.12
    max_aspect: float = 7.0
    split_frac: float = 0.35
    min_gap_px: int = 10
    gap_frac: float = 0.015

    @property
    def scale(self) -> float:
        return self.render_dpi / 72.0


def _area(b: BBox) -> int:
    return (b[2] - b[0]) * (b[3] - b[1])


def _intersect_area(a: BBox, b: BBox) -> int:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    return max(0, ix1 - ix0) * max(0, iy1 - iy0)


def _overlap_frac(a: BBox, b: BBox) -> float:
    aa = _area(a)
    return _intersect_area(a, b) / aa if aa > 0 else 0.0


# ─── Bước 1: xóa text ─────────────────────────────────────────────────────────


def remove_all_text(input_pdf: Path, output_pdf: Path) -> None:
    """Xóa toàn bộ text, giữ nguyên ảnh và đường vector."""
    if input_pdf.resolve() == output_pdf.resolve():
        raise ValueError("File đầu vào và file đầu ra phải khác nhau.")

    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    with pymupdf.open(input_pdf) as doc:
        for page in doc:
            page.add_redact_annot(page.rect, fill=False, cross_out=False)
            page.apply_redactions(
                images=pymupdf.PDF_REDACT_IMAGE_NONE,
                graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                text=pymupdf.PDF_REDACT_TEXT_REMOVE,
            )
        doc.save(output_pdf, garbage=4, clean=True, deflate=True)

    print(f"Đã tạo PDF không có text: {output_pdf}")


# ─── Bước 2: tìm bảng + cell ──────────────────────────────────────────────────


def find_tables_and_cells(
    pdf_path: Path, max_cell_area_frac: float = 0.15
) -> dict[int, list[dict]]:
    """Tìm bảng và cell trong PDF đã xóa text.

    `max_cell_area_frac` lọc bỏ các "cell" bất thường lớn: pdfplumber đôi khi
    gộp khung viền trang (frame) với bảng header thành một "bảng" có một cell
    khổng lồ trùm lên toàn bộ nội dung bên dưới (kể cả bản vẽ). Cell nào chiếm
    hơn `max_cell_area_frac` diện tích trang bị coi là dò sai và loại bỏ, để
    không dùng nó làm căn cứ xóa đường viền ở bước sau.

    Trả về dict {page_index (0-based): [{"bbox": table_bbox, "cells": [...]}]}.
    """
    table_settings = {"vertical_strategy": "lines", "horizontal_strategy": "lines"}
    results: dict[int, list[dict]] = {}

    with pdfplumber.open(pdf_path) as pdf:
        for page_index, page in enumerate(pdf.pages):
            tables = page.find_tables(table_settings=table_settings)
            if not tables:
                continue

            page_area = page.width * page.height
            page_tables = []
            dropped = 0
            for table in tables:
                cells = []
                for cell in table.cells:
                    x0, y0, x1, y1 = cell
                    if (x1 - x0) * (y1 - y0) / page_area > max_cell_area_frac:
                        dropped += 1
                        continue
                    cells.append(tuple(cell))
                if cells:
                    page_tables.append({"bbox": tuple(table.bbox), "cells": cells})

            if not page_tables:
                continue
            results[page_index] = page_tables
            n_cells = sum(len(t["cells"]) for t in page_tables)
            msg = f"Trang {page_index + 1}: tìm thấy {len(tables)} bảng, {n_cells} cell"
            if dropped:
                msg += f" (loại {dropped} cell bất thường lớn)"
            print(msg)

    return results


# ─── Bước 3: xóa đường viền của từng cell ─────────────────────────────────────


def remove_cell_lines(
    pdf_path: Path,
    output_pdf: Path,
    table_results: dict[int, list[dict]],
    pad: float = 1.0,
    max_line_thickness: float = 3.0,
) -> None:
    """Xóa đường kẻ (line/rect) tạo viền cell, khớp theo bbox từng cell —
    không phải bbox cả bảng — để chỉ xóa line, không đụng tới nội dung cell.

    Về `pad`: xem giải thích trong remove_text_and_table_lines.py — pdfplumber
    trả về Rect suy biến (empty) cho đường ngang/dọc, phải pad TRƯỚC khi kiểm
    tra giao nhau.

    Về `max_line_thickness`: `plumber_page.rects` không chỉ chứa các đường kẻ
    mỏng mà đôi khi còn chứa chính khung viền ngoài của cả bảng/trang — một
    rect to bằng cả vùng bảng. Rect đó "chứa" mọi cell hợp lệ nên vẫn khớp
    điều kiện giao nhau, nhưng nếu dùng chính bbox khổng lồ của nó làm vùng
    redact thì sẽ xóa sạch mọi hình vẽ nằm trong đó. Một đường viền cell thật
    sự luôn mỏng ở ít nhất một chiều (ngang hoặc dọc); rect nào dày ở cả hai
    chiều bị coi là khung/container, không phải đường kẻ, và bị bỏ qua.
    """
    if pdf_path.resolve() == output_pdf.resolve():
        raise ValueError("PDF nguồn và PDF output phải khác nhau.")

    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    with pdfplumber.open(pdf_path) as plumber_pdf, pymupdf.open(pdf_path) as doc:
        for page_index, plumber_page in enumerate(plumber_pdf.pages):
            tables = table_results.get(page_index)
            if not tables:
                print(f"Trang {page_index + 1}: không có bảng, bỏ qua")
                continue

            cell_bboxes = [
                pymupdf.Rect(cell) for table in tables for cell in table["cells"]
            ]
            page = doc[page_index]
            removed = 0

            for edge in list(plumber_page.lines) + list(plumber_page.rects):
                x0, x1 = sorted((edge["x0"], edge["x1"]))
                y0, y1 = sorted((edge["top"], edge["bottom"]))

                if min(x1 - x0, y1 - y0) > max_line_thickness:
                    continue  # không phải đường kẻ mỏng — bỏ qua (xem docstring)

                edge_rect = pymupdf.Rect(x0 - pad, y0 - pad, x1 + pad, y1 + pad)

                if not any(edge_rect.intersects(cell) for cell in cell_bboxes):
                    continue

                page.add_redact_annot(edge_rect, fill=False, cross_out=False)
                removed += 1

            if removed:
                page.apply_redactions(
                    images=pymupdf.PDF_REDACT_IMAGE_NONE,
                    graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED,
                    text=pymupdf.PDF_REDACT_TEXT_REMOVE,
                )
            print(f"Trang {page_index + 1}: xóa {removed} đường viền cell")

        doc.save(output_pdf, garbage=4, clean=True, deflate=True)

    print(f"Đã tạo PDF không có text & không có đường viền cell: {output_pdf}")


# ─── Bước 4: render trang + tìm bbox bản vẽ (OpenCV) ─────────────────────────


def render_page(page: pymupdf.Page, cfg: Config) -> Image.Image:
    pix = page.get_pixmap(matrix=pymupdf.Matrix(cfg.scale, cfg.scale), alpha=False)
    return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)


def _find_bands(sums: np.ndarray, min_gap: int, threshold: int) -> List[Tuple[int, int]]:
    bands: List[Tuple[int, int]] = []
    in_content, start = False, 0
    for i, s in enumerate(sums):
        if s > threshold:
            if not in_content:
                start, in_content = i, True
        elif in_content:
            bands.append((start, i))
            in_content = False
    if in_content:
        bands.append((start, len(sums)))
    if len(bands) <= 1:
        return bands
    merged = [list(bands[0])]
    for lo, hi in bands[1:]:
        if lo - merged[-1][1] < min_gap:
            merged[-1][1] = hi
        else:
            merged.append([lo, hi])
    return [tuple(m) for m in merged]  # type: ignore[return-value]


def _split_blob(
    binary: np.ndarray, x: int, y: int, w: int, h: int, cfg: Config, depth: int = 0
) -> List[BBox]:
    """Chia đệ quy các blob lớn dựa trên khoảng trống hàng/cột."""
    if depth >= 4 or w < cfg.min_obj_side or h < cfg.min_obj_side:
        return [(x, y, x + w, y + h)]
    roi = binary[y : y + h, x : x + w]

    h_bands = _find_bands((roi > 0).sum(axis=1), cfg.min_gap_px, max(2, int(w * cfg.gap_frac)))
    if len(h_bands) >= 2:
        result = [
            child
            for r0, r1 in h_bands
            if r1 - r0 >= cfg.min_obj_side
            for child in _split_blob(binary, x, y + r0, w, r1 - r0, cfg, depth + 1)
        ]
        return result or [(x, y, x + w, y + h)]

    v_bands = _find_bands((roi > 0).sum(axis=0), cfg.min_gap_px, max(2, int(h * cfg.gap_frac)))
    if len(v_bands) >= 2:
        result = [
            child
            for c0, c1 in v_bands
            if c1 - c0 >= cfg.min_obj_side
            for child in _split_blob(binary, x + c0, y, c1 - c0, h, cfg, depth + 1)
        ]
        return result or [(x, y, x + w, y + h)]

    return [(x, y, x + w, y + h)]


def _extra_area_density(binary: np.ndarray, small: BBox, large: BBox) -> float:
    """Mật độ pixel tối của vùng thuộc 'large' nhưng nằm ngoài 'small'."""
    sx0, sy0, sx1, sy1 = small
    bx0, by0, bx1, by1 = large
    region = (binary[by0:by1, bx0:bx1] > 0).astype(np.uint8).copy()
    ox0 = max(sx0, bx0) - bx0
    ox1 = min(sx1, bx1) - bx0
    oy0 = max(sy0, by0) - by0
    oy1 = min(sy1, by1) - by0
    overlap_area = 0
    if ox1 > ox0 and oy1 > oy0:
        region[oy0:oy1, ox0:ox1] = 0
        overlap_area = (ox1 - ox0) * (oy1 - oy0)
    non_overlap = _area(large) - overlap_area
    return float(region.sum()) / non_overlap if non_overlap > 0 else 0.0


def _dedup_bloat(bboxes: List[BBox], binary: np.ndarray, cfg: Config) -> List[BBox]:
    """Loại bỏ box lớn chỉ bị phình to do đường kẻ ghi chú/kích thước mỏng."""
    sorted_idx = sorted(range(len(bboxes)), key=lambda i: _area(bboxes[i]))
    to_drop: set = set()
    for ii, i in enumerate(sorted_idx):
        if i in to_drop:
            continue
        for jj in range(ii + 1, len(sorted_idx)):
            j = sorted_idx[jj]
            if j not in to_drop and _overlap_frac(bboxes[i], bboxes[j]) > 0.75:
                if _extra_area_density(binary, bboxes[i], bboxes[j]) < cfg.bloat_fill:
                    to_drop.add(j)
    return [v for i, v in enumerate(bboxes) if i not in to_drop]


def _passes_size_filter(b: BBox, img_w: int, img_h: int, cfg: Config) -> bool:
    w, h = b[2] - b[0], b[3] - b[1]
    page_px = img_w * img_h
    return (
        w >= cfg.min_obj_side
        and h >= cfg.min_obj_side
        and _area(b) >= cfg.min_obj_area
        and _area(b) / page_px <= cfg.max_area_frac
        and w <= img_w * cfg.max_dim_frac
        and h <= img_h * cfg.max_dim_frac
        and cfg.min_aspect <= w / max(h, 1) <= cfg.max_aspect
    )


def find_objects(render: Image.Image, cfg: Config) -> List[BBox]:
    """Tìm bbox bản vẽ trên ảnh đã sạch text + line cell (OpenCV contour)."""
    img_w, img_h = render.size
    gray = cv2.cvtColor(np.array(render), cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (cfg.obj_dilate_px, cfg.obj_dilate_px))
    dilated = cv2.dilate(binary, kernel, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    page_px = img_w * img_h
    candidates: List[BBox] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < cfg.min_obj_side or h < cfg.min_obj_side or w * h < cfg.min_obj_area:
            continue
        if w * h / page_px > cfg.split_frac:
            candidates.extend(_split_blob(binary, x, y, w, h, cfg))
        else:
            candidates.append((x, y, x + w, y + h))

    filtered = [
        b
        for b in candidates
        if _passes_size_filter(b, img_w, img_h, cfg)
        and (binary[b[1] : b[3], b[0] : b[2]] > 0).sum() / _area(b) >= cfg.min_fill
    ]
    deduped = _dedup_bloat(filtered, binary, cfg)
    print(
        f"    Bản vẽ (contour): {len(contours)} raw → {len(candidates)} split "
        f"→ {len(filtered)} filtered → {len(deduped)} deduped"
    )
    return deduped


# ─── Bước 5: vẽ ngược bbox lên bản copy PDF gốc ───────────────────────────────


def draw_object_bboxes(
    original_pdf: Path,
    marked_pdf: Path,
    objects_by_page: dict[int, list[BBox]],
    cfg: Config,
) -> None:
    if original_pdf.resolve() == marked_pdf.resolve():
        raise ValueError("PDF gốc và PDF đánh dấu phải có tên khác nhau.")

    marked_pdf.parent.mkdir(parents=True, exist_ok=True)

    with pymupdf.open(original_pdf) as doc:
        for page_index, objects in objects_by_page.items():
            page = doc[page_index]
            for bbox in objects:
                x0, y0, x1, y1 = (v / cfg.scale for v in bbox)
                page.draw_rect(
                    pymupdf.Rect(x0, y0, x1, y1),
                    color=(1, 0, 0),
                    width=1.5,
                    overlay=True,
                )
        doc.save(marked_pdf, garbage=4, clean=True, deflate=True)

    print(f"Đã tạo PDF có đánh dấu bbox bản vẽ: {marked_pdf}")


# ─── main ─────────────────────────────────────────────────────────────────────


def main() -> None:
    cfg = Config()
    input_pdf = Path("/home/nbc/dev_object_detect/pdf_test/MAGGIE.pdf")

    no_text_pdf = input_pdf.with_name(f"{input_pdf.stem}_no_text.pdf")
    no_cell_lines_pdf = input_pdf.with_name(f"{input_pdf.stem}_no_cell_lines.pdf")
    marked_pdf = input_pdf.with_name(f"{input_pdf.stem}_drawing_bboxes.pdf")

    # Bước 1-3: xóa text, tìm bảng/cell, xóa đường viền cell.
    remove_all_text(input_pdf, no_text_pdf)
    table_results = find_tables_and_cells(no_text_pdf)
    remove_cell_lines(no_text_pdf, no_cell_lines_pdf, table_results)

    # Bước 4: render trang đã sạch, tìm bbox bản vẽ.
    objects_by_page: dict[int, list[BBox]] = {}
    with pymupdf.open(no_cell_lines_pdf) as doc:
        for page_index, page in enumerate(doc):
            print(f"\n──── Trang {page_index + 1}/{len(doc)} ────")
            render = render_page(page, cfg)
            objects = find_objects(render, cfg)
            if objects:
                objects_by_page[page_index] = objects

    # Bước 5: vẽ ngược bbox lên bản copy của PDF gốc.
    draw_object_bboxes(input_pdf, marked_pdf, objects_by_page, cfg)


if __name__ == "__main__":
    main()
