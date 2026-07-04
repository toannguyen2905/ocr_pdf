"""Dùng DrawingDetector (detect_drawings.py) để detect bản vẽ trên toàn bộ các
trang của 1 PDF, sau đó vẽ lại bbox detect được lên file PDF output.

Input khai báo trực tiếp bằng biến trong main(), không dùng tham số dòng lệnh.
"""

from __future__ import annotations

from pathlib import Path

import pymupdf

from detect_drawings import DrawingDetector


def detect_and_draw_bboxes(
    pdf_path: Path,
    output_pdf: Path,
    detector: DrawingDetector | None = None,
) -> None:
    """Detect bản vẽ trên từng trang bằng DrawingDetector rồi vẽ bbox lên PDF."""
    if pdf_path.resolve() == output_pdf.resolve():
        raise ValueError("PDF nguồn và PDF output phải khác nhau.")

    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    if detector is None:
        detector = DrawingDetector()

    zoom = detector.dpi / 72.0

    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            bgr = detector._render_page(page)
            boxes = detector.detect_page(bgr)["boxes"]

            for x, y, w, h in boxes:
                rect = pymupdf.Rect(x / zoom, y / zoom, (x + w) / zoom, (y + h) / zoom)
                page.draw_rect(rect, color=(0, 0.8, 0), width=1.5, overlay=True)

            print(f"Trang {page.number + 1}: {len(boxes)} bản vẽ")

        doc.save(output_pdf, garbage=4, clean=True, deflate=True)

    print(f"Đã tạo PDF có bbox bản vẽ: {output_pdf}")


def main() -> None:
    input_pdf = Path(

        r"/home/nbc/dev_object_detect/pdf_test/4LSJ4401 (1)_no_text_no_lines.pdf"
    )
    output_pdf = input_pdf.with_name(f"{input_pdf.stem}_drawings_marked.pdf")

    detect_and_draw_bboxes(input_pdf, output_pdf)


if __name__ == "__main__":
    main()
