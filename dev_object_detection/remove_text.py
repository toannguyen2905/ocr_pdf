import fitz
import re
import json
import os


class RemoveText:
    def __init__(self):
        pass

    def remove_bt_et(self, stream: bytes) -> bytes:
        try:
            text = stream.decode("latin1")
        except Exception:
            return stream

        # Remove every BT ... ET block
        text = re.sub(
            r"BT\b.*?\bET",
            "",
            text,
            flags=re.S,
        )

        return text.encode("latin1")

    def remove_annotations(self, page):
        annot = page.first_annot
        while annot:
            nxt = annot.next
            page.delete_annot(annot)
            annot = nxt

    def remove_page_stream(self, pdf, page):

        contents = page.get_contents()

        if not contents:
            return

        if not isinstance(contents, list):
            contents = [contents]

        for xref in contents:

            try:
                stream = pdf.xref_stream(xref)

                if stream is None:
                    continue

                new_stream = self.remove_bt_et(stream)

                pdf.update_stream(xref, new_stream)

            except Exception as e:
                print(e)

    def remove_form_xobjects(self, pdf):

        xref_len = pdf.xref_length()

        for xref in range(1, xref_len):

            try:

                obj = pdf.xref_object(xref, compressed=False)

                if "/Subtype /Form" not in obj:
                    continue

                stream = pdf.xref_stream(xref)

                if stream is None:
                    continue

                new_stream = self.remove_bt_et(stream)

                pdf.update_stream(xref, new_stream)

            except Exception:
                pass

    def extract_text_info(self, page, page_num: int) -> dict:
        """Extract all text spans with position info from a page before removal."""
        page_dict = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
        text_items = []

        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:  # type 0 = text block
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

        return {
            "page_num": page_num,
            "page_width": page.rect.width,
            "page_height": page.rect.height,
            "text_items": text_items,
        }

    def process(self, input_pdf, output_pdf, output_json=None):

        pdf = fitz.open(input_pdf)
        pages_text_info = []

        for page in pdf:
            if output_json is not None:
                page_info = self.extract_text_info(page, page.number)
                pages_text_info.append(page_info)

            self.remove_annotations(page)
            self.remove_page_stream(pdf, page)

        self.remove_form_xobjects(pdf)

        pdf.save(
            output_pdf,
            garbage=4,
            clean=True,
            deflate=True,
        )

        pdf.close()

        if output_json is not None:
            data = {
                "source_pdf": os.path.abspath(input_pdf),
                "output_pdf": os.path.abspath(output_pdf),
                "pages": pages_text_info,
            }
            with open(output_json, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            print(f"Text info saved to: {output_json}")


if __name__ == "__main__":

    RemoveText().process(
        r"/home/nbc/dev_object_detect/pdf_test/08102025 - PROTO 2 COMMENTS - NOMI STUDIO DRESS (1).pdf",
        "output.pdf",
    
        "output_text_map.json",
        
    )

