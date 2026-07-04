"""Xóa toàn bộ text (PyMuPDF), sau đó xóa toàn bộ đường kẻ tạo khung bảng
(tìm đường kẻ bằng pdfplumber, xóa bằng PyMuPDF).

Input khai báo trực tiếp bằng biến trong main(), không dùng tham số dòng lệnh.
"""

from __future__ import annotations

from pathlib import Path

import pdfplumber
import pymupdf


def remove_all_text(input_pdf: Path, output_pdf: Path) -> None:
    """Bước 1: xóa toàn bộ text, giữ nguyên ảnh và đường vector."""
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


def remove_table_lines(pdf_path: Path, output_pdf: Path, pad: float = 1.0) -> None:
    """Bước 2: tìm bảng bằng pdfplumber, xóa các đường kẻ (line/rect) tạo khung
    bảng đó bằng PyMuPDF. Chỉ xóa đường kẻ nằm trong bbox của bảng đã tìm thấy,
    tránh ảnh hưởng tới hình vẽ/ảnh khác trên trang.

    Lưu ý về `pad`: pdfplumber trả về đường ngang có top == bottom và đường dọc
    có x0 == x1, tạo ra Rect suy biến (empty) trong PyMuPDF. Rect empty luôn cho
    intersects() == False, nên phải pad TRƯỚC khi kiểm tra giao nhau, không thể
    pad sau.
    """
    if pdf_path.resolve() == output_pdf.resolve():
        raise ValueError("PDF nguồn và PDF output phải khác nhau.")

    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    table_settings = {"vertical_strategy": "lines", "horizontal_strategy": "lines"}

    with pdfplumber.open(pdf_path) as plumber_pdf, pymupdf.open(pdf_path) as doc:
        for page_index, plumber_page in enumerate(plumber_pdf.pages):
            tables = plumber_page.find_tables(table_settings=table_settings)
            if not tables:
                print(f"Trang {page_index + 1}: không tìm thấy bảng, bỏ qua")
                continue

            table_bboxes = [pymupdf.Rect(table.bbox) for table in tables]
            page = doc[page_index]
            removed = 0

            for edge in list(plumber_page.lines) + list(plumber_page.rects):
                # sort để phòng trường hợp pdfplumber trả về ngược thứ tự
                x0, x1 = sorted((edge["x0"], edge["x1"]))
                y0, y1 = sorted((edge["top"], edge["bottom"]))

                # pad ngay từ đầu để rect không bị suy biến (empty)
                edge_rect = pymupdf.Rect(x0 - pad, y0 - pad, x1 + pad, y1 + pad)

                if not any(edge_rect.intersects(bbox) for bbox in table_bboxes):
                    continue

                page.add_redact_annot(edge_rect, fill=False, cross_out=False)
                removed += 1

            if removed:
                page.apply_redactions(
                    images=pymupdf.PDF_REDACT_IMAGE_NONE,
                    graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED,
                    text=pymupdf.PDF_REDACT_TEXT_REMOVE,
                )
            print(f"Trang {page_index + 1}: xóa {removed} đường kẻ bảng")

        doc.save(output_pdf, garbage=4, clean=True, deflate=True)

    print(f"Đã tạo PDF không có text & không có line bảng: {output_pdf}")


def main() -> None:
    input_pdf = Path("/home/nbc/dev_object_detect/pdf_2/MAGGIE.pdf")

    no_text_pdf = input_pdf.with_name(f"{input_pdf.stem}_no_text.pdf")
    no_lines_pdf = input_pdf.with_name(f"{input_pdf.stem}_no_text_no_lines.pdf")

    remove_all_text(input_pdf, no_text_pdf)
    remove_table_lines(no_text_pdf, no_lines_pdf)


if __name__ == "__main__":
    main()