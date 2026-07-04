import fitz
import json
from pathlib import Path


def _color_to_rgb(color: int) -> tuple:
    """Convert packed int color to (r, g, b) float tuple in [0, 1]."""
    r = ((color >> 16) & 0xFF) / 255.0
    g = ((color >> 8) & 0xFF) / 255.0
    b = (color & 0xFF) / 255.0
    return (r, g, b)


class RestoreText:
    def __init__(self):
        pass

    def restore(self, input_pdf: str, json_file: str, output_pdf: str):
        """
        Restore removed text back into the PDF using the saved JSON map.

        Args:
            input_pdf:  Path to the text-removed PDF.
            json_file:  Path to the JSON file produced by RemoveText.process().
            output_pdf: Path to save the restored PDF.
        """
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        pdf = fitz.open(input_pdf)

        for page_info in data.get("pages", []):
            page_num = page_info["page_num"]
            if page_num >= len(pdf):
                continue

            page = pdf[page_num]

            for item in page_info.get("text_items", []):
                text = item.get("text", "")
                origin = item.get("origin", [])
                font = item.get("font", "helv")
                size = item.get("size", 12)
                color_int = item.get("color", 0)

                if not text or len(origin) < 2:
                    continue

                color_rgb = _color_to_rgb(color_int)

                # Normalise font name to a base embedded font when the original
                # is not available; fitz accepts "helv", "tiro", "cour", etc.
                base_font = _resolve_base_font(font)

                try:
                    page.insert_text(
                        fitz.Point(origin[0], origin[1]),
                        text,
                        fontname=base_font,
                        fontsize=size,
                        color=color_rgb,
                    )
                except Exception as e:
                    print(f"[page {page_num}] Could not insert '{text}': {e}")

        pdf.save(output_pdf, garbage=4, clean=True, deflate=True)
        pdf.close()
        print(f"Restored PDF saved to: {output_pdf}")

    def visualize(self, input_pdf: str, json_file: str, output_pdf: str):
        """
        Draw red bounding boxes on the PDF at positions where text was removed.
        Useful for debugging without needing font matching.
        """
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        pdf = fitz.open(input_pdf)

        for page_info in data.get("pages", []):
            page_num = page_info["page_num"]
            if page_num >= len(pdf):
                continue

            page = pdf[page_num]

            for item in page_info.get("text_items", []):
                bbox = item.get("bbox", [])
                text = item.get("text", "")
                if len(bbox) < 4:
                    continue

                rect = fitz.Rect(bbox)
                page.draw_rect(rect, color=(1, 0, 0), width=0.5)

                # Label with the original text as a tooltip annotation
                annot = page.add_freetext_annot(
                    rect,
                    text,
                    fontsize=max(4, item.get("size", 6) * 0.6),
                    text_color=(1, 0, 0),
                    fill_color=(1, 1, 0.8),
                )
                annot.update()

        pdf.save(output_pdf, garbage=4, clean=True, deflate=True)
        pdf.close()
        print(f"Visualized PDF saved to: {output_pdf}")

    def query(self, json_file: str, page_num: int = None) -> list:
        """
        Return text items from the JSON map.

        Args:
            json_file: Path to the JSON map file.
            page_num:  If given, return items for that page only.

        Returns:
            List of dicts with keys: page_num, text, bbox, origin, font, size, color.
        """
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        results = []
        for page_info in data.get("pages", []):
            pn = page_info["page_num"]
            if page_num is not None and pn != page_num:
                continue
            for item in page_info.get("text_items", []):
                results.append({"page_num": pn, **item})

        return results


# ---------------------------------------------------------------------------
# Font name helpers
# ---------------------------------------------------------------------------

_BASE_FONTS = {
    "helv": ["helv", "helvetica", "arial", "swiss"],
    "tiro": ["tiro", "times", "timesnewroman", "serif"],
    "cour": ["cour", "courier", "mono", "courier new"],
    "zadb": ["zadb", "zapfdingbats"],
    "symb": ["symb", "symbol"],
}


def _resolve_base_font(font_name: str) -> str:
    """Map an embedded font name to a fitz base-14 font name."""
    lower = font_name.lower()
    for base, patterns in _BASE_FONTS.items():
        for pat in patterns:
            if pat in lower:
                return base
    return "helv"


if __name__ == "__main__":
    import sys

    rt = RestoreText()

    if len(sys.argv) >= 4:
        mode = sys.argv[1]  # "restore" | "visualize"
        input_pdf = sys.argv[2]
        json_file = sys.argv[3]
        output_pdf = sys.argv[4] if len(sys.argv) > 4 else "restored_output.pdf"

        if mode == "restore":
            rt.restore(input_pdf, json_file, output_pdf)
        elif mode == "visualize":
            rt.visualize(input_pdf, json_file, output_pdf)
        else:
            print("Usage: python restore_text.py [restore|visualize] input.pdf map.json output.pdf")
    else:
        # Demo: visualize
        rt.visualize(
            "output.pdf",
            "output_text_map.json",
            "visualized_output.pdf",
        )
