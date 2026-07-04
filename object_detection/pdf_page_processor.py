"""
B1: PDF Page Processor

Pipeline per PDF page:
  1. get image   (pymupdf) — extract embedded raster images
  2. get text    (pymupdf) — extract text spans with position/style info
  3. remove real image     — blank-out raster XObjects, keep vector drawings
  4. remove text           — strip BT...ET blocks from content streams

Outputs
-------
raw_pdf        : original PDF path (never modified)
processing_pdf : cleaned PDF — no text, no raster images (vector drawings only)
pages          : per-page list of extracted images and text spans
"""

import io
import json
import os
import re

import fitz  # PyMuPDF

# Constant for apply_redactions(images=...) — remove image data under redact rect
_REDACT_IMAGE_REMOVE = getattr(fitz, "PDF_REDACT_IMAGE_REMOVE", 1)


class PDFPageProcessor:
    """
    B1 PDF page processing pipeline.

    Usage
    -----
    processor = PDFPageProcessor()
    result = processor.process("/path/to/input.pdf", "/path/to/output_dir")

    result keys:
        raw_pdf        : str — absolute path to the original PDF
        processing_pdf : str — absolute path to cleaned PDF
        pages          : list of dicts, one per page:
            page_num    : int (1-based)
            images      : list of image info dicts (raster images found on page)
            text_items  : list of text span dicts
            image_paths : list of saved image file paths
    """

    def __init__(self, dpi: int = 150):
        self.dpi = dpi

    # ------------------------------------------------------------------
    # Step 1 — extract raster images
    # ------------------------------------------------------------------

    def extract_images(self, page: fitz.Page, pdf: fitz.Document) -> list[dict]:
        """
        Return all raster images embedded on *page*.

        Each dict contains:
            xref         : PDF object cross-reference number
            bbox         : [x0, y0, x1, y1] on the page (PDF user-space coords)
            width        : image pixel width
            height       : image pixel height
            ext          : file extension ("png", "jpeg", ...)
            image_bytes  : raw image bytes
        """
        images = []
        seen_xrefs: set[int] = set()

        for img_info in page.get_images(full=True):
            xref: int = img_info[0]
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)

            try:
                base = pdf.extract_image(xref)
            except Exception:
                continue

            rects = page.get_image_rects(img_info)
            bbox = list(rects[0]) if rects else []

            images.append(
                {
                    "xref": xref,
                    "bbox": bbox,
                    "width": base.get("width", 0),
                    "height": base.get("height", 0),
                    "ext": base.get("ext", "png"),
                    "image_bytes": base.get("image", b""),
                }
            )

        return images

    # ------------------------------------------------------------------
    # Step 2 — extract text
    # ------------------------------------------------------------------

    def extract_text(self, page: fitz.Page) -> list[dict]:
        """
        Return all text spans on *page* with position and style metadata.

        Each dict contains:
            text   : str
            bbox   : [x0, y0, x1, y1]
            origin : [x, y] baseline origin
            font   : font name
            size   : font size (pt)
            color  : packed int RGB color
            flags  : font flags bitmask
        """
        page_dict = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
        text_items = []

        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:  # 0 = text block
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text = span.get("text", "").strip()
                    if not text:
                        continue
                    text_items.append(
                        {
                            "text": span.get("text", ""),
                            "bbox": list(span.get("bbox", [])),
                            "origin": list(span.get("origin", [])),
                            "font": span.get("font", ""),
                            "size": span.get("size", 12),
                            "color": span.get("color", 0),
                            "flags": span.get("flags", 0),
                        }
                    )

        return text_items

    # ------------------------------------------------------------------
    # Step 4 — remove text from processing PDF
    # ------------------------------------------------------------------

    @staticmethod
    def _strip_bt_et(stream: bytes) -> bytes:
        """Remove every BT ... ET block from a PDF content stream."""
        try:
            text = stream.decode("latin1")
        except Exception:
            return stream
        text = re.sub(r"BT\b.*?\bET", "", text, flags=re.S)
        return text.encode("latin1")

    def _remove_text_from_page(self, pdf: fitz.Document, page: fitz.Page) -> None:
        # Delete visible annotations (FreeText, Popup, etc.)
        annot = page.first_annot
        while annot:
            nxt = annot.next
            page.delete_annot(annot)
            annot = nxt

        # Strip BT...ET from every content stream on this page
        contents = page.get_contents() or []
        for xref in contents:
            try:
                stream = pdf.xref_stream(xref)
                if stream is None:
                    continue
                pdf.update_stream(xref, self._strip_bt_et(stream))
            except Exception:
                pass

    def _remove_text_from_form_xobjects(self, pdf: fitz.Document) -> None:
        """Strip BT...ET from all Form XObjects embedded in the document."""
        for xref in range(1, pdf.xref_length()):
            try:
                obj = pdf.xref_object(xref, compressed=False)
                if "/Subtype /Form" not in obj:
                    continue
                stream = pdf.xref_stream(xref)
                if stream is None:
                    continue
                pdf.update_stream(xref, self._strip_bt_et(stream))
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Step 3 — remove raster images from processing PDF
    # ------------------------------------------------------------------

    def _remove_images_from_page(self, page: fitz.Page) -> None:
        """
        Redact (blank-out) all raster image areas on *page*.
        Vector paths and line-art are unaffected.
        """
        img_list = page.get_images(full=True)
        if not img_list:
            return

        added = False
        for img_info in img_list:
            rects = page.get_image_rects(img_info)
            for rect in rects:
                if not rect.is_empty:
                    page.add_redact_annot(rect)
                    added = True

        if added:
            page.apply_redactions(images=_REDACT_IMAGE_REMOVE)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def process(self, input_pdf: str, output_dir: str) -> dict:
        """
        Run the B1 pipeline on *input_pdf*.

        Parameters
        ----------
        input_pdf  : path to the source PDF (never modified)
        output_dir : directory where outputs are written

        Returns
        -------
        {
            "raw_pdf"        : str,   # absolute path to source PDF
            "processing_pdf" : str,   # absolute path to cleaned PDF
            "pages"          : list,  # per-page results (see class docstring)
        }
        """
        os.makedirs(output_dir, exist_ok=True)

        pdf = fitz.open(input_pdf)
        pages_data: list[dict] = []

        print(f"[B1] Processing: {input_pdf}  ({len(pdf)} pages)")

        # ── Phase 1: extract images + text from original ──────────────
        for page in pdf:
            page_num = page.number + 1
            print(f"  [PAGE {page_num}] Extracting...", end=" ", flush=True)

            images = self.extract_images(page, pdf)
            text_items = self.extract_text(page)

            # Save raster images to disk
            image_paths: list[str] = []
            for i, img in enumerate(images):
                img_path = os.path.join(
                    output_dir,
                    f"page{page_num:03d}_image{i + 1:02d}.{img['ext']}",
                )
                with open(img_path, "wb") as fh:
                    fh.write(img.pop("image_bytes"))
                img["path"] = img_path
                image_paths.append(img_path)

            print(f"images={len(images)}  text_spans={len(text_items)}")

            pages_data.append(
                {
                    "page_num": page_num,
                    "images": images,
                    "text_items": text_items,
                    "image_paths": image_paths,
                }
            )

        pdf.close()

        # ── Phase 2: build processing PDF (no text, no raster images) ─
        processing_pdf_path = os.path.join(output_dir, "processing.pdf")
        proc_pdf = fitz.open(input_pdf)

        for proc_page in proc_pdf:
            self._remove_text_from_page(proc_pdf, proc_page)
            self._remove_images_from_page(proc_page)

        self._remove_text_from_form_xobjects(proc_pdf)

        proc_pdf.save(
            processing_pdf_path,
            garbage=4,
            clean=True,
            deflate=True,
        )
        proc_pdf.close()

        print(f"[B1] Processing PDF saved: {processing_pdf_path}")

        # ── Phase 3: write JSON report ────────────────────────────────
        report: dict = {
            "source_pdf": os.path.abspath(input_pdf),
            "processing_pdf": os.path.abspath(processing_pdf_path),
            "pages": pages_data,
        }
        report_path = os.path.join(output_dir, "page_data.json")
        with open(report_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)

        return {
            "raw_pdf": os.path.abspath(input_pdf),
            "processing_pdf": os.path.abspath(processing_pdf_path),
            "pages": pages_data,
        }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: python pdf_page_processor.py <input.pdf> <output_dir>")
        sys.exit(1)

    result = PDFPageProcessor().process(sys.argv[1], sys.argv[2])

    print("\n=== RESULT ===")
    print(f"raw_pdf        : {result['raw_pdf']}")
    print(f"processing_pdf : {result['processing_pdf']}")
    for p in result["pages"]:
        print(
            f"  page {p['page_num']:3d}  "
            f"images={len(p['images'])}  "
            f"text_spans={len(p['text_items'])}"
        )
