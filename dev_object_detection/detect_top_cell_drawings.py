"""Xóa text, tìm bảng, lấy top-k cell lớn nhất mỗi bảng rồi detect bản vẽ bên trong.

Luồng:
    1. remove_all_text() (từ remove_text_then_extract_tables.py) -> PDF sạch, không text.
    2. extract_tables() (cùng module) -> danh sách bảng + cell trên PDF sạch.
    3. top_k_cells_per_table() -> lấy k cell lớn nhất (theo diện tích) của từng bảng.
    4. detect_drawings_in_top_cells() -> crop từng cell, dùng DrawingDetector
       (detect_drawings.py) để tìm bản vẽ bên trong.
    5. draw_top_cells_and_drawings() -> vẽ bbox bảng / cell top-k / bản vẽ lên PDF sạch.

Ví dụ:
    python detect_top_cell_drawings.py file.pdf
    python detect_top_cell_drawings.py file.pdf --top-k 3 --dpi 300
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from detect_drawings import DrawingDetector
from remove_text_then_extract_tables import extract_tables, remove_all_text


def top_k_cells_per_table(
    table_results: list[dict], k: int = 5, max_aspect_ratio: float = 5.0
) -> list[dict]:
    """Lấy k cell lớn nhất (theo diện tích width x height) của từng bảng.

    Loại trước các cell quá dẹp (dải mỏng full-width/full-height, tỉ lệ
    max(w,h)/min(w,h) > max_aspect_ratio) vì chúng thường là dòng tiêu đề/ghi
    chú chứ không phải cell chứa hình vẽ, dù diện tích thô của chúng có thể lớn.
    """
    top_cells: list[dict] = []

    for table_result in table_results:
        cells_with_area = []
        for cell_index, cell_bbox in enumerate(table_result["cells"]):
            width = cell_bbox[2] - cell_bbox[0]
            height = cell_bbox[3] - cell_bbox[1]
            aspect_ratio = max(width, height) / (min(width, height) + 1e-6)
            if aspect_ratio > max_aspect_ratio:
                continue
            cells_with_area.append((cell_index, cell_bbox, width * height))

        cells_with_area.sort(key=lambda item: item[2], reverse=True)

        for rank, (cell_index, cell_bbox, area) in enumerate(cells_with_area[:k], start=1):
            top_cells.append(
                {
                    "page": table_result["page"],
                    "table": table_result["table"],
                    "cell_index": cell_index,
                    "bbox": cell_bbox,
                    "area": area,
                    "rank": rank,
                    "drawings": [],
                }
            )

    return top_cells


def _render_cell_bgr(page: pymupdf.Page, bbox: tuple, dpi: int) -> np.ndarray:
    """Render đúng vùng cell (clip) thành ảnh BGR để đưa vào DrawingDetector."""
    zoom = dpi / 72.0
    mat = pymupdf.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, clip=pymupdf.Rect(bbox), alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def detect_drawings_in_top_cells(
    pdf_path: Path,
    top_cells: list[dict],
    dpi: int = 300,
    detector: DrawingDetector | None = None,
) -> None:
    """Detect bản vẽ trong từng cell top-k; ghi toạ độ PDF (points) vào top_cells."""
    if detector is None:
        detector = DrawingDetector(dpi=dpi)

    zoom = dpi / 72.0

    with pymupdf.open(pdf_path) as doc:
        for cell in top_cells:
            page = doc[cell["page"] - 1]
            bgr = _render_cell_bgr(page, cell["bbox"], dpi)
            boxes = detector.detect_page(bgr)["boxes"]

            x0, y0, _, _ = cell["bbox"]
            cell["drawings"] = [
                (x0 + x / zoom, y0 + y / zoom, x0 + (x + w) / zoom, y0 + (y + h) / zoom)
                for x, y, w, h in boxes
            ]

            print(
                f"Trang {cell['page']} - Bảng {cell['table']} - "
                f"Cell {cell['cell_index']} (top {cell['rank']}): "
                f"{len(cell['drawings'])} bản vẽ"
            )


def draw_top_cells_and_drawings(
    source_pdf: Path,
    marked_pdf: Path,
    table_results: list[dict],
    top_cells: list[dict],
) -> None:
    """Vẽ bbox bảng (đỏ), cell top-k (tím) và bản vẽ detect được (cam) lên PDF."""
    if source_pdf.resolve() == marked_pdf.resolve():
        raise ValueError("PDF sạch và PDF đánh dấu phải có tên khác nhau.")

    marked_pdf.parent.mkdir(parents=True, exist_ok=True)

    with pymupdf.open(source_pdf) as doc:
        for table_result in table_results:
            page = doc[table_result["page"] - 1]
            page.draw_rect(
                pymupdf.Rect(table_result["bbox"]),
                color=(1, 0, 0),
                width=2,
                overlay=True,
            )

        for cell in top_cells:
            page = doc[cell["page"] - 1]
            cell_rect = pymupdf.Rect(cell["bbox"])
            page.draw_rect(cell_rect, color=(0.6, 0, 0.8), width=1.5, overlay=True)
            page.insert_text(
                pymupdf.Point(cell_rect.x0 + 2, cell_rect.y0 + 9),
                f"T{cell['table']}-C{cell['cell_index']}-Top{cell['rank']}",
                fontsize=6,
                color=(0.6, 0, 0.8),
                overlay=True,
            )

            for drawing_bbox in cell["drawings"]:
                page.draw_rect(
                    pymupdf.Rect(drawing_bbox),
                    color=(1, 0.5, 0),
                    width=1.2,
                    overlay=True,
                )

        doc.save(marked_pdf, garbage=4, clean=True, deflate=True)

    total_drawings = sum(len(cell["drawings"]) for cell in top_cells)
    print(
        f"\nĐã tạo PDF đánh dấu {len(top_cells)} cell top-k / "
        f"{total_drawings} bản vẽ: {marked_pdf}"
    )
from pathlib import Path


def main() -> None:
    # =====================
    # Cấu hình
    # =====================
    input_pdf = Path(r"/home/nbc/dev_object_detect/pdf_test/4LSJ4401 (1).pdf")

    top_k = 5
    dpi = 300
    max_cell_aspect_ratio = 5.0

    output_pdf = input_pdf.with_name(f"{input_pdf.stem}_no_text.pdf")
    marked_pdf = input_pdf.with_name(
        f"{input_pdf.stem}_no_text_top_cells_marked.pdf"
    )

    # =====================
    # Xử lý
    # =====================
    remove_all_text(input_pdf, output_pdf)

    table_results = extract_tables(output_pdf)

    top_cells = top_k_cells_per_table(
        table_results,
        k=top_k,
        max_aspect_ratio=max_cell_aspect_ratio,
    )

    detect_drawings_in_top_cells(
        output_pdf,
        top_cells,
        dpi=dpi,
    )

    draw_top_cells_and_drawings(
        output_pdf,
        marked_pdf,
        table_results,
        top_cells,
    )


if __name__ == "__main__":
    main()