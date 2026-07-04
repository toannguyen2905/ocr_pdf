
from __future__ import annotations

import argparse
from pathlib import Path

import pdfplumber
import pymupdf


def remove_all_text(input_pdf: Path, output_pdf: Path) -> None:
    """Bước 1: xóa text, nhưng giữ nguyên ảnh và đường vector của bảng."""
    if input_pdf.resolve() == output_pdf.resolve():
        raise ValueError("File đầu vào và file đầu ra phải khác nhau.")

    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    with pymupdf.open(input_pdf) as doc:
        if not doc.is_pdf:
            raise ValueError(f"Không phải file PDF: {input_pdf}")

        for page in doc:
            # Redact toàn trang để xóa mọi text. fill=False tránh phủ nền trắng.
            page.add_redact_annot(page.rect, fill=False, cross_out=False)
            page.apply_redactions(
                images=pymupdf.PDF_REDACT_IMAGE_NONE,
                graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                text=pymupdf.PDF_REDACT_TEXT_REMOVE,
            )

        doc.save(output_pdf, garbage=4, clean=True, deflate=True)

    print(f"Đã tạo PDF không có text: {output_pdf}")


def extract_tables(pdf_path: Path) -> list[dict]:
    """Bước 2: dùng pdfplumber tìm bảng trong PDF đã xóa text."""
    results: list[dict] = []

    table_settings = {
        "vertical_strategy": "lines",
        "horizontal_strategy": "lines",
    }

    with pdfplumber.open(pdf_path) as pdf:
        for page_index, page in enumerate(pdf.pages):
            # Dùng đường kẻ vì PDF lúc này không còn text.
            tables = page.find_tables(table_settings=table_settings)
            print(
                f"\nTrang {page_index + 1}: "
                f"tìm thấy {len(tables)} bảng"
            )

            for table_index, table in enumerate(tables):
                data = table.extract()
                row_count = len(data)
                col_count = max((len(row) for row in data), default=0)
                # Đánh số cell theo thứ tự trên -> dưới, trái -> phải.
                cells = sorted(table.cells, key=lambda cell: (cell[1], cell[0]))
                table_result = {
                    "page": page_index + 1,
                    "table": table_index,
                    "bbox": tuple(table.bbox),
                    "cells": [tuple(cell) for cell in cells],
                    "row_count": row_count,
                    "col_count": col_count,
                    "data": data,
                }
                results.append(table_result)

                print(f"\n--- Bảng {table_index} ---")
                print(f"Bbox: {table.bbox}")
                print(f"Số hàng/cột: {row_count} x {col_count}")
                for row in data:
                    print(row)

    return results


def draw_table_bboxes(
    source_pdf: Path,
    marked_pdf: Path,
    table_results: list[dict],
) -> None:
    """Bước 3: vẽ bbox toàn bảng, từng cell và số thứ tự cell."""
    if source_pdf.resolve() == marked_pdf.resolve():
        raise ValueError("PDF sạch và PDF đánh dấu phải có tên khác nhau.")

    marked_pdf.parent.mkdir(parents=True, exist_ok=True)

    with pymupdf.open(source_pdf) as doc:
        for table_result in table_results:
            page = doc[table_result["page"] - 1]
            table_index = table_result["table"]

            # Khung đỏ, nét đậm bao quanh toàn bộ bảng.
            page.draw_rect(
                pymupdf.Rect(table_result["bbox"]),
                color=(1, 0, 0),
                width=2,
                overlay=True,
            )

            # Khung xanh cho cell; nhãn xanh dương chỉ thứ tự bảng và cell.
            for cell_index, cell_bbox in enumerate(table_result["cells"]):
                cell_rect = pymupdf.Rect(cell_bbox)
                page.draw_rect(
                    cell_rect,
                    color=(0, 0.75, 0),
                    width=0.8,
                    overlay=True,
                )
                page.insert_text(
                    pymupdf.Point(cell_rect.x0 + 2, cell_rect.y0 + 7),
                    f"T{table_index}-C{cell_index}",
                    fontsize=6,
                    color=(0, 0, 1),
                    overlay=True,
                )

        doc.save(marked_pdf, garbage=4, clean=True, deflate=True)

    print(f"\nĐã tạo PDF có đánh dấu bảng/cell: {marked_pdf}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Xóa toàn bộ text khỏi PDF rồi nhận diện bảng."
    )
    parser.add_argument("input_pdf", type=Path, help="Đường dẫn PDF đầu vào")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="PDF sau khi xóa text (mặc định: <tên_file>_no_text.pdf)",
    )
    parser.add_argument(
        "--marked-output",
        type=Path,
        help="PDF có bbox bảng/cell (mặc định: <tên_file>_marked.pdf)",
    )
    return parser.parse_args()


def main() -> None:
    input_pdf: Path = Path(r"/home/nbc/dev_object_detect/pdf_2/MAGGIE.pdf")


    output_pdf: Path = input_pdf.with_name(
        f"{input_pdf.stem}_no_text.pdf"
    )
    marked_pdf: Path = input_pdf.with_name(
        f"{input_pdf.stem}_no_text_marked.pdf"
    )

    remove_all_text(input_pdf, output_pdf)
    table_results = extract_tables(output_pdf)
    draw_table_bboxes(output_pdf, marked_pdf, table_results)


if __name__ == "__main__":
    main()
