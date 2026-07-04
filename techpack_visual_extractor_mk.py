#!/usr/bin/env python3
"""
TechPack Visual Extractor — MarkItDown variant
===============================================
Per-PDF:
  0. Keep original PDF; render each page for final visualization base
  1. Strip annotations → clean PDF + annotation data

Per page (using clean PDF):
  2. Find tables on clean page render via OpenCV h+v line detection
  3. Mask content-stream text (char-level); preserve dark table borders/lines
  4. Find objects on text-masked residual via OpenCV contour detection
  5. IoU deduplication between tables and objects (keep larger bbox)
  6. Visualise all on the ORIGINAL render (annotations visible as in the real PDF):
       stream text (gray) | annotation text (orange) | objects (colour) | tables (blue)
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import fitz
import numpy as np
from dotenv import load_dotenv
from markitdown import MarkItDown
from PIL import Image, ImageDraw

fitz.TOOLS.mupdf_display_errors(False)
load_dotenv()

# ─── Types ────────────────────────────────────────────────────────────────────

BBox    = Tuple[int, int, int, int]       # (x0, y0, x1, y1) pixel coords
TextBox = Tuple[Tuple[int, int, int, int], str]  # (bbox, text_content)

# ─── Config ───────────────────────────────────────────────────────────────────

@dataclass
class Config:
    pdf_path: str
    out_dir: str
    render_dpi: int = 200
    process_pages: Optional[List[int]] = None  # None = all pages

    # Table detection (on raw image, before text masking)
    # Min line length = page dimension // frac  (e.g. width // 10 = 10% of width)
    table_h_frac: int = 10
    table_v_frac: int = 12
    table_join_px: int = 6        # dilation to connect nearby grid components
    min_table_side: int = 100     # px — ignore tiny noise blobs
    min_table_area_frac: float = 0.10  # table must cover ≥10% of page area

    # Text masking
    text_dilate_px: int = 5       # fills inter-character / inter-word gaps

    # Object detection (on text-masked residual)
    obj_dilate_px: int = 12       # connects nearby vector strokes into one blob
    min_obj_side: int = 50        # px
    min_obj_area: int = 6000      # px²
    min_fill: float = 0.003       # ≥0.3% dark pixels — filters blank regions
    bloat_fill: float = 0.010     # extra-area density below this → bloated box
    max_area_frac: float = 0.85   # ignore near-full-page blobs
    max_dim_frac: float = 0.96
    min_aspect: float = 0.12
    max_aspect: float = 7.0
    split_frac: float = 0.35      # blobs > 35% of page trigger projection split
    min_gap_px: int = 10
    gap_frac: float = 0.015       # row/col with < 1.5% dark pixels = gap

    # Deduplication
    iou_thresh: float = 0.8       # table-object IoU above this → keep larger

    # Occlusion filtering (dual-render comparison)
    occlude_px_diff: int = 10          # per-pixel grayscale diff to count as "changed by stamp"
    occlude_cover_frac: float = 0.20  # fraction of bbox changed before text is suppressed


    @property
    def scale(self) -> float:
        return self.render_dpi / 72.0


_COLORS = [
    "#E6194B", "#3CB44B", "#4363D8", "#F58231", "#911EB4",
    "#42D4F4", "#F032E6", "#BFEF45", "#469990", "#9A6324",
    "#800000", "#808000", "#000075", "#A9A9A9",
]

# ─── BBox helpers ─────────────────────────────────────────────────────────────

def _area(b: BBox) -> int:
    return (b[2] - b[0]) * (b[3] - b[1])


def _intersect_area(a: BBox, b: BBox) -> int:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    return max(0, ix1 - ix0) * max(0, iy1 - iy0)


def _iou(a: BBox, b: BBox) -> float:
    inter = _intersect_area(a, b)
    if inter == 0:
        return 0.0
    return inter / (_area(a) + _area(b) - inter)


def _overlap_frac(a: BBox, b: BBox) -> float:
    """Fraction of bbox a that overlaps with bbox b."""
    aa = _area(a)
    return _intersect_area(a, b) / aa if aa > 0 else 0.0


# ─── Preprocessing: strip annotations ───────────────────────────────────────

# Annotation types that represent QA text comments (safe to strip).
# Stamps, Widgets, Ink, and other content-level types are intentionally excluded.
_TEXT_ANNOT_TYPES = {"Text", "FreeText", "Highlight", "Underline", "StrikeOut", "Squiggly"}

# Maximum fraction of page area an annotation may cover to still be treated as a text note.
# Anything larger is assumed to be embedded content (e.g. a spec-table stamp) and is kept.
_MAX_ANNOT_AREA_FRAC = 0.20


def strip_annotations(pdf_path: str, out_dir: str) -> Tuple[str, dict]:
    """
    Strip only small text-type annotations (FreeText, Highlight, etc. that cover
    < 20% of the page). Large content annotations such as Stamp overlays are kept
    in the clean PDF because they are actual page content, not QA comments.

    Returns:
        clean_pdf_path  — PDF with only text-comment annotations removed
        annotations     — dict keyed by 1-based page number; each entry is a list
                          of stripped annotation records (type, content, bbox, etc.)
    """
    doc = fitz.open(pdf_path)
    annotations: dict = {}

    for page in doc:
        page_area = page.rect.width * page.rect.height
        page_annots = []
        for annot in list(page.annots()):
            r = annot.rect
            annot_area_frac = (r.x1 - r.x0) * (r.y1 - r.y0) / page_area if page_area > 0 else 0

            is_text_type = annot.type[1] in _TEXT_ANNOT_TYPES
            is_small     = annot_area_frac < _MAX_ANNOT_AREA_FRAC

            if not (is_text_type and is_small):
                # Keep — large annotation or non-text type (embedded content)
                continue

            info = annot.info
            page_annots.append({
                "type_id": annot.type[0],
                "type":    annot.type[1],
                "content": info.get("content", ""),
                "title":   info.get("title", ""),
                "rect":    [r.x0, r.y0, r.x1, r.y1],
            })
            page.delete_annot(annot)

        if page_annots:
            annotations[page.number + 1] = page_annots

    clean_path = os.path.join(out_dir, "clean.pdf")
    doc.save(clean_path)
    doc.close()

    total_annots = sum(len(v) for v in annotations.values())
    print(f"  Stripped {total_annots} text annotation(s) from {len(annotations)} page(s) → {clean_path}")
    return clean_path, annotations


# ─── Step 0: MarkItDown text extraction ──────────────────────────────────────

def extract_text_markitdown(pdf_path: str) -> str:
    """Extract full document text as markdown (runs once per PDF)."""
    return MarkItDown().convert(pdf_path).text_content


# ─── Step 1: Render page ─────────────────────────────────────────────────────

def render_page(page: fitz.Page, cfg: Config) -> Image.Image:
    pix = page.get_pixmap(matrix=fitz.Matrix(cfg.scale, cfg.scale), alpha=False)
    return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)


def render_page_no_stamps(page: fitz.Page, cfg: Config) -> Image.Image:
    """Render with annots=False — content stream only, no Stamp overlays."""
    pix = page.get_pixmap(matrix=fitz.Matrix(cfg.scale, cfg.scale), alpha=False, annots=False)
    return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)


# ─── Step 2: Find tables on RAW image ────────────────────────────────────────

def find_tables_opencv(
    render: Image.Image, cfg: Config
) -> Tuple[List[BBox], np.ndarray, np.ndarray]:
    """
    Detect tables by isolating long horizontal + vertical lines on the raw
    (unmasked) image. Running before text masking keeps cell content visible,
    giving a stronger grid detection signal.

    Returns:
        tables   — list of detected table bboxes
        h_lines  — binary image of isolated horizontal line pixels (page-level)
        v_lines  — binary image of isolated vertical line pixels (page-level)
    The line images are returned so callers can count interior grid bands per table
    without recomputing the morphological operations.
    """
    img_w, img_h = render.size
    gray = cv2.cvtColor(np.array(render), cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)

    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (img_w // cfg.table_h_frac, 1))
    h_lines  = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, h_kernel, iterations=2)

    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, img_h // cfg.table_v_frac))
    v_lines  = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, v_kernel, iterations=2)

    grid   = cv2.add(h_lines, v_lines)
    join_k = cv2.getStructuringElement(cv2.MORPH_RECT, (cfg.table_join_px, cfg.table_join_px))
    grid   = cv2.dilate(grid, join_k, iterations=3)

    contours, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_area = img_w * img_h * cfg.min_table_area_frac
    tables: List[BBox] = [
        (x, y, x + w, y + h)
        for cnt in contours
        for x, y, w, h in [cv2.boundingRect(cnt)]
        if w >= cfg.min_table_side and h >= cfg.min_table_side and w * h >= min_area
    ]
    print(f"    Tables  (h+v lines): {len(tables)}")
    return tables, h_lines, v_lines


def _is_grid_table(
    table: BBox,
    h_lines: np.ndarray,
    v_lines: np.ndarray,
    min_h_bands: int = 3,
    min_v_bands: int = 3,
    border_margin: int = 5,
    min_span_frac: float = 0.5,
) -> bool:
    """
    Return True if the table bbox contains a genuine 2D cell grid — i.e. at least
    min_h_bands *spanning* horizontal line bands AND min_v_bands *spanning* vertical
    line bands, where "spanning" means the line covers ≥ min_span_frac of the
    table interior width (for h-lines) or height (for v-lines).

    The span filter is the critical discriminator:
    - Real table row dividers run wall-to-wall across the table → counted.
    - Dimension annotation lines, stitch diagrams, etc. span only a small fraction
      of the table width → NOT counted.

    This separates real spec/measurement tables (many full-width rows × columns) from:
    - Simple section borders (just 4 outer lines, 0 interior bands)
    - Columnar lists (full-width h-dividers but no spanning v-lines)
    - Drawing sections (short dimension lines, none spanning ≥50% of table width)

    Uses the pre-computed page-level h_lines / v_lines images from
    find_tables_opencv so no morphological re-computation is needed.
    """
    x0, y0, x1, y1 = table
    m = border_margin
    h_roi = h_lines[max(0, y0 + m):max(0, y1 - m), max(0, x0 + m):max(0, x1 - m)]
    v_roi = v_lines[max(0, y0 + m):max(0, y1 - m), max(0, x0 + m):max(0, x1 - m)]
    if h_roi.size == 0 or v_roi.size == 0:
        return False

    roi_w = h_roi.shape[1]  # interior width
    roi_h = v_roi.shape[0]  # interior height

    def _count_spanning_bands(roi: np.ndarray, span_size: int, reduce_axis: int) -> int:
        """Count distinct bands where line coverage ≥ min_span_frac of span_size."""
        threshold = max(1, int(min_span_frac * span_size))
        coverage = (roi > 0).sum(axis=reduce_axis)  # per-row or per-col pixel count
        count, in_band = 0, False
        for v in coverage:
            if v >= threshold:
                if not in_band:
                    count += 1
                    in_band = True
            else:
                in_band = False
        return count

    # h-lines: each row band must span ≥50% of the interior width
    h_bands = _count_spanning_bands(h_roi, roi_w, reduce_axis=1)
    # v-lines: each column band must span ≥50% of the interior height
    v_bands = _count_spanning_bands(v_roi, roi_h, reduce_axis=0)

    is_grid = h_bands >= min_h_bands and v_bands >= min_v_bands
    if is_grid:
        print(f"    Grid table: {h_bands} h-bands × {v_bands} v-bands → cell-object suppression active")
    return is_grid


# ─── Step 3: Mask text pixels ────────────────────────────────────────────────

def build_residual(render: Image.Image, page: fitz.Page, cfg: Config) -> Image.Image:
    """
    Erase text at character level (PyMuPDF rawdict) leaving vector graphics,
    photos and table grid lines intact.

    Dark pixels that are NOT inside a character bbox are treated as structural
    elements (table borders, dimension lines) and are never filled white, even
    if they fall inside the dilation halo around a nearby character.
    """
    img_w, img_h = render.size
    arr  = np.array(render)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    char_mask = np.zeros((img_h, img_w), dtype=np.uint8)
    for block in page.get_text("rawdict", flags=fitz.TEXT_PRESERVE_WHITESPACE).get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                for char in span.get("chars", []):
                    b = char["bbox"]
                    x0 = max(0,     int(b[0] * cfg.scale) - 1)
                    y0 = max(0,     int(b[1] * cfg.scale) - 1)
                    x1 = min(img_w, int(b[2] * cfg.scale) + 1)
                    y1 = min(img_h, int(b[3] * cfg.scale) + 1)
                    if x1 > x0 and y1 > y0:
                        char_mask[y0:y1, x0:x1] = 255

    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (cfg.text_dilate_px, cfg.text_dilate_px))
    erase_mask = cv2.dilate(char_mask, kern, iterations=1)

    # Protect dark pixels that are NOT character glyphs (table borders, vector lines).
    # Only fill white where either: (a) inside a char bbox, or (b) dilation extension
    # over a light (non-structural) pixel.
    structural = (gray < 160) & (char_mask == 0)
    erase_mask[structural] = 0

    arr[erase_mask > 0] = 255
    return Image.fromarray(arr)


# ─── Step 4: Find objects on residual ────────────────────────────────────────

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


def _split_blob(binary: np.ndarray, x: int, y: int, w: int, h: int,
                cfg: Config, depth: int = 0) -> List[BBox]:
    """Recursively split large blobs using row/column projection gaps."""
    if depth >= 4 or w < cfg.min_obj_side or h < cfg.min_obj_side:
        return [(x, y, x + w, y + h)]
    roi = binary[y:y + h, x:x + w]

    h_bands = _find_bands((roi > 0).sum(axis=1), cfg.min_gap_px, max(2, int(w * cfg.gap_frac)))
    if len(h_bands) >= 2:
        result = [
            child
            for r0, r1 in h_bands if r1 - r0 >= cfg.min_obj_side
            for child in _split_blob(binary, x, y + r0, w, r1 - r0, cfg, depth + 1)
        ]
        return result or [(x, y, x + w, y + h)]

    v_bands = _find_bands((roi > 0).sum(axis=0), cfg.min_gap_px, max(2, int(h * cfg.gap_frac)))
    if len(v_bands) >= 2:
        result = [
            child
            for c0, c1 in v_bands if c1 - c0 >= cfg.min_obj_side
            for child in _split_blob(binary, x + c0, y, c1 - c0, h, cfg, depth + 1)
        ]
        return result or [(x, y, x + w, y + h)]

    return [(x, y, x + w, y + h)]


def _extra_area_density(binary: np.ndarray, small: BBox, large: BBox) -> float:
    """Dark-pixel density of the region of 'large' that lies outside 'small'."""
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
    """Drop large boxes that are merely bloated by thin annotation/dimension lines."""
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


def find_objects(residual: Image.Image, cfg: Config) -> List[BBox]:
    img_w, img_h = residual.size
    gray = cv2.cvtColor(np.array(residual), cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)

    kernel  = cv2.getStructuringElement(cv2.MORPH_RECT, (cfg.obj_dilate_px, cfg.obj_dilate_px))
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
        b for b in candidates
        if _passes_size_filter(b, img_w, img_h, cfg)
        and (binary[b[1]:b[3], b[0]:b[2]] > 0).sum() / _area(b) >= cfg.min_fill
    ]
    deduped = _dedup_bloat(filtered, binary, cfg)
    print(f"    Objects (contours): {len(contours)} raw → {len(candidates)} split "
          f"→ {len(filtered)} filtered → {len(deduped)} deduped")
    return deduped


# ─── Step 5: IoU deduplication ───────────────────────────────────────────────

def deduplicate_by_iou(
    tables: List[BBox], objects: List[BBox], iou_thresh: float, contain_thresh: float = 0.5,
    max_cell_frac: float = 0.25, grid_flags: Optional[List[bool]] = None,
) -> Tuple[List[BBox], List[BBox]]:
    """
    Remove overlapping table-object pairs by three rules:
      1. IoU >= iou_thresh              → keep the larger bbox, drop the smaller.
      2. overlap_frac(table, obj) >= contain_thresh → table wins, drop object.
         Handles bloated objects that envelop a table bbox.
      3. table is a real 2D grid (grid_flags[ti] = True from _is_grid_table)
         AND overlap_frac(obj, table) >= contain_thresh (object is inside the table)
         AND area(obj)/area(table) < max_cell_frac (object is cell-sized, not primary content)
         → object is a residual cell artifact inside a real spec table; drop it.
         Simple section borders and columnar lists are NOT flagged as grids, so
         their contained objects (garment drawings, fabric swatches, etc.) are kept.
    """
    tables_to_drop: set = set()
    objects_to_drop: set = set()

    for ti, t in enumerate(tables):
        is_grid = bool(grid_flags[ti]) if grid_flags is not None else False
        for oi, o in enumerate(objects):
            iou = _iou(t, o)
            if iou >= iou_thresh:
                if _area(t) >= _area(o):
                    objects_to_drop.add(oi)
                else:
                    tables_to_drop.add(ti)
            elif _overlap_frac(t, o) >= contain_thresh:
                # ≥50% of the table sits inside this object → object is a bloated
                # version of the same region; keep the precise table detection.
                objects_to_drop.add(oi)
            elif (is_grid
                  and _overlap_frac(o, t) >= contain_thresh
                  and _area(t) > 0
                  and _area(o) / _area(t) < max_cell_frac):
                # Object is a cell artifact inside a real grid table → drop.
                # Only fires when _is_grid_table confirmed interior h-bands AND v-bands.
                objects_to_drop.add(oi)

    filtered_tables  = [t for i, t in enumerate(tables)  if i not in tables_to_drop]
    filtered_objects = [o for i, o in enumerate(objects) if i not in objects_to_drop]

    dropped_t, dropped_o = len(tables_to_drop), len(objects_to_drop)
    if dropped_t or dropped_o:
        print(f"    IoU/containment dedup: dropped {dropped_t} table(s), {dropped_o} object(s)")

    return filtered_tables, filtered_objects


# ─── Text bbox helpers ───────────────────────────────────────────────────────

def _stream_text_bboxes(page: fitz.Page, cfg: Config, img_w: int, img_h: int) -> List[BBox]:
    """Block-level bboxes for content-stream text.
    Skips image blocks and blocks whose text is empty or all whitespace."""
    out: List[BBox] = []
    for block in page.get_text("blocks"):
        if block[6] != 0:        # skip image blocks
            continue
        if not block[4].strip(): # skip empty / whitespace-only text
            continue
        b = block[:4]
        x0 = max(0,     int(b[0] * cfg.scale))
        y0 = max(0,     int(b[1] * cfg.scale))
        x1 = min(img_w, int(b[2] * cfg.scale))
        y1 = min(img_h, int(b[3] * cfg.scale))
        if x1 > x0 and y1 > y0:
            out.append((x0, y0, x1, y1))
    return out


def _annot_bboxes(page_annots: List[dict], cfg: Config, img_w: int, img_h: int) -> List[BBox]:
    """Convert saved annotation rects (PDF coords) back to pixel BBoxes.
    Skips annotations whose content string is empty or all whitespace."""
    out: List[BBox] = []
    for annot in page_annots:
        if not annot.get("content", "").strip():
            continue
        r = annot["rect"]
        x0 = max(0,     int(r[0] * cfg.scale))
        y0 = max(0,     int(r[1] * cfg.scale))
        x1 = min(img_w, int(r[2] * cfg.scale))
        y1 = min(img_h, int(r[3] * cfg.scale))
        if x1 > x0 and y1 > y0:
            out.append((x0, y0, x1, y1))
    return out


# ─── Occlusion / stamp filters ───────────────────────────────────────────────

def _stamp_bboxes_for_page(page: fitz.Page, cfg: Config, img_w: int, img_h: int) -> List[BBox]:
    """Return pixel bboxes of large non-text annotations (Stamps) kept in clean PDF."""
    page_area = page.rect.width * page.rect.height
    out: List[BBox] = []
    for annot in page.annots():
        r = annot.rect
        area_frac = (r.x1 - r.x0) * (r.y1 - r.y0) / page_area if page_area > 0 else 0
        if annot.type[1] not in _TEXT_ANNOT_TYPES and area_frac >= _MAX_ANNOT_AREA_FRAC:
            x0 = max(0,     int(r.x0 * cfg.scale))
            y0 = max(0,     int(r.y0 * cfg.scale))
            x1 = min(img_w, int(r.x1 * cfg.scale))
            y1 = min(img_h, int(r.y1 * cfg.scale))
            if x1 > x0 and y1 > y0:
                out.append((x0, y0, x1, y1))
    if out:
        print(f"    Stamp annotation(s): {len(out)} large content annotation(s) on this page")
    return out


def _filter_in_stamps(bboxes: List[BBox], stamp_bboxes: List[BBox], contain_thresh: float = 0.5) -> List[BBox]:
    """Suppress annotation bboxes where >= contain_thresh of the area falls inside a Stamp."""
    if not stamp_bboxes:
        return bboxes
    kept: List[BBox] = []
    for b in bboxes:
        if any(_overlap_frac(b, s) >= contain_thresh for s in stamp_bboxes):
            continue
        kept.append(b)
    dropped = len(bboxes) - len(kept)
    if dropped:
        print(f"    Stamp containment: suppressed {dropped} annotation box(es) inside Stamp area")
    return kept


def _filter_occluded(
    bboxes: List[BBox],
    arr_stamps: np.ndarray,
    arr_no_stamps: np.ndarray,
    cfg: Config,
) -> List[BBox]:
    """
    Drop text boxes that are visually hidden by an opaque annotation (e.g. Stamp).

    Compares two grayscale renders of the same page:
      arr_stamps    — content stream + Stamp annotations (what you see)
      arr_no_stamps — content stream only (annots=False)

    For each bbox: if >= occlude_cover_frac of pixels differ by >= occlude_px_diff,
    an opaque layer has covered that region → suppress the text box.
    Transparent annotations leave pixels unchanged, so they are never suppressed.
    """
    kept: List[BBox] = []
    img_h, img_w = arr_stamps.shape
    for bbox in bboxes:
        x0, y0, x1, y1 = bbox
        x0 = max(0, x0); y0 = max(0, y0)
        x1 = min(img_w, x1); y1 = min(img_h, y1)
        if x1 <= x0 or y1 <= y0:
            kept.append(bbox)
            continue
        region_stamps    = arr_stamps[y0:y1, x0:x1].astype(np.int16)
        region_no_stamps = arr_no_stamps[y0:y1, x0:x1].astype(np.int16)
        diff = np.abs(region_stamps - region_no_stamps)
        changed_frac = float((diff > cfg.occlude_px_diff).sum()) / diff.size
        if changed_frac >= cfg.occlude_cover_frac:
            continue  # hidden by opaque overlay
        kept.append(bbox)
    dropped = len(bboxes) - len(kept)
    if dropped:
        print(f"    Occlusion filter: suppressed {dropped} hidden text box(es)")
    return kept


# ─── Step 6: Visualise ───────────────────────────────────────────────────────

def _hex_rgb(h: str) -> Tuple[int, int, int]:
    return int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)


def draw_overlay(
    img: Image.Image,
    tables: List[BBox],
    objects: List[BBox],
    stream_texts: List[BBox],
    annot_texts: List[BBox],
) -> Image.Image:
    overlay = img.copy()
    draw = ImageDraw.Draw(overlay, "RGBA")

    # Layer 1 — content-stream text blocks (light gray, bottom layer)
    for x0, y0, x1, y1 in stream_texts:
        draw.rectangle([x0, y0, x1, y1], outline=(120, 120, 120, 160), width=1,
                       fill=(200, 200, 200, 20))

    # Layer 2 — annotation text (orange)
    for i, (x0, y0, x1, y1) in enumerate(annot_texts):
        draw.rectangle([x0, y0, x1, y1], outline=(255, 140, 0, 220), width=2,
                       fill=(255, 165, 0, 40))
        tag = f"A{i}"
        tb = draw.textbbox((x0 + 4, y0 + 4), tag)
        draw.rectangle(tb, fill=(255, 140, 0, 220))
        draw.text((x0 + 4, y0 + 4), tag, fill="white")

    # Layer 3 — detected objects (coloured)
    for i, (x0, y0, x1, y1) in enumerate(objects):
        r, g, b = _hex_rgb(_COLORS[i % len(_COLORS)])
        draw.rectangle([x0, y0, x1, y1], outline=(r, g, b, 230), width=3,
                       fill=(r, g, b, 28))
        tag = f"O{i}"
        tb = draw.textbbox((x0 + 4, y0 + 4), tag)
        draw.rectangle(tb, fill=(r, g, b, 230))
        draw.text((x0 + 4, y0 + 4), tag, fill="white")

    # Layer 4 — tables (blue, top layer)
    for i, (x0, y0, x1, y1) in enumerate(tables):
        draw.rectangle([x0, y0, x1, y1], outline=(30, 100, 255, 230), width=4,
                       fill=(30, 100, 255, 25))
        tag = f"T{i}"
        tb = draw.textbbox((x0 + 6, y0 + 6), tag)
        draw.rectangle(tb, fill=(30, 100, 255, 230))
        draw.text((x0 + 6, y0 + 6), tag, fill="white")

    return overlay


# ─── Output helpers ──────────────────────────────────────────────────────────

def _bbox_to_dict(b: BBox, img_w: int, img_h: int) -> dict:
    x0, y0, x1, y1 = b
    return {
        "bbox_px":   {"x0": x0, "y0": y0, "x1": x1, "y1": y1},
        "bbox_norm": {
            "x0": round(x0 / img_w, 4), "y0": round(y0 / img_h, 4),
            "x1": round(x1 / img_w, 4), "y1": round(y1 / img_h, 4),
        },
        "size": f"{x1-x0}×{y1-y0}",
    }


def _save_page_results(
    p: int,
    render: Image.Image,
    residual: Image.Image,
    tables: List[BBox],
    objects: List[BBox],
    stream_texts: List[BBox],
    annot_texts: List[BBox],
    out_dir: str,
) -> dict:
    img_w, img_h = render.size

    residual.save(os.path.join(out_dir, f"page{p:02d}_residual.png"))

    overlay = draw_overlay(render, tables, objects, stream_texts, annot_texts)
    overlay.save(os.path.join(out_dir, f"page{p:02d}_numbered.png"))

    combined = Image.new("RGB", (img_w * 2 + 10, img_h), (180, 180, 180))
    combined.paste(render, (0, 0))
    combined.paste(overlay, (img_w + 10, 0))
    combined.save(os.path.join(out_dir, f"page{p:02d}_comparison.png"))

    regions = {
        "page": p,
        "tables":       [{"table_id":   i, "source": "opencv_lines",    **_bbox_to_dict(b, img_w, img_h)} for i, b in enumerate(tables)],
        "objects":      [{"object_id":  i, "source": "opencv_contour",  **_bbox_to_dict(b, img_w, img_h)} for i, b in enumerate(objects)],
        "stream_texts": [{"text_id":    i, "source": "pdf_stream",      **_bbox_to_dict(b, img_w, img_h)} for i, b in enumerate(stream_texts)],
        "annot_texts":  [{"annot_id":   i, "source": "pdf_annotation",  **_bbox_to_dict(b, img_w, img_h)} for i, b in enumerate(annot_texts)],
    }
    with open(os.path.join(out_dir, f"page{p:02d}_regions.json"), "w") as f:
        json.dump(regions, f, indent=2)

    return {
        "page": p,
        "table_count": len(tables), "object_count": len(objects),
        "stream_text_count": len(stream_texts), "annot_count": len(annot_texts),
    }


# ─── Per-page processing ─────────────────────────────────────────────────────

def process_page(
    page_clean: fitz.Page,
    page_orig: fitz.Page,
    page_num: int,
    total: int,
    cfg: Config,
    page_annotations: List[dict],
) -> dict:
    p = page_num + 1
    print(f"\n──── Page {p}/{total} ────")

    # Render both: original (visualization base) and clean (processing base)
    render_orig     = render_page(page_orig,  cfg)
    render_clean    = render_page(page_clean, cfg)       # content + Stamps
    render_no_stamps = render_page_no_stamps(page_clean, cfg)  # content only
    img_w, img_h = render_orig.size
    print(f"  Rendered : {img_w}×{img_h}px")

    # Step 2: table detection on clean render (no annotation noise)
    tables, h_lines_img, v_lines_img = find_tables_opencv(render_clean, cfg)
    # Classify each detected table: True = real 2D grid (has interior h- AND v-bands)
    grid_flags = [_is_grid_table(t, h_lines_img, v_lines_img) for t in tables]
    # Step 3: text masking — preserves dark table borders/lines
    residual = build_residual(render_clean, page_clean, cfg)
    # Step 4: object detection on text-masked residual
    objects  = find_objects(residual, cfg)
    raw_obj_count = len(objects)
    tables, objects = deduplicate_by_iou(tables, objects, cfg.iou_thresh, grid_flags=grid_flags)
    objects_suppressed = raw_obj_count - len(objects)

    stream_texts = _stream_text_bboxes(page_clean, cfg, img_w, img_h)
    annot_texts  = _annot_bboxes(page_annotations, cfg, img_w, img_h)

    # Suppress text boxes hidden by opaque Stamp annotations
    arr_stamps    = cv2.cvtColor(np.array(render_clean),     cv2.COLOR_RGB2GRAY)
    arr_no_stamps = cv2.cvtColor(np.array(render_no_stamps), cv2.COLOR_RGB2GRAY)
    stamp_bboxes  = _stamp_bboxes_for_page(page_clean, cfg, img_w, img_h)
    # Stream text: pixel comparison (handles transparency correctly)
    stream_texts = _filter_occluded(stream_texts, arr_stamps, arr_no_stamps, cfg)
    # Annotation text: spatial containment in Stamp bbox (FreeText were stripped so
    # pixel comparison sees nothing; test whether the annotation location is inside Stamp)
    annot_texts  = _filter_in_stamps(annot_texts, stamp_bboxes)

    print(f"  Tables: {len(tables)}  |  Objects: {len(objects)}  "
          f"|  Stream text: {len(stream_texts)}  |  Annotations: {len(annot_texts)}")
    # Final overlay drawn on the ORIGINAL render — annotation text is visible as in the real PDF
    result = _save_page_results(p, render_orig, residual, tables, objects, stream_texts, annot_texts, cfg.out_dir)
    result["grid_table_count"] = sum(grid_flags)
    result["objects_suppressed"] = objects_suppressed
    return result


# ─── Entry points ─────────────────────────────────────────────────────────────

def run(cfg: Config) -> dict:
    """Process a PDF with the given config. Can be called programmatically."""
    os.makedirs(cfg.out_dir, exist_ok=True)

    # Preprocessing: remove annotations → work on a clean PDF from here on
    print("Stripping annotations...")
    clean_pdf_path, annotations = strip_annotations(cfg.pdf_path, cfg.out_dir)
    annot_path = os.path.join(cfg.out_dir, "annotations.json")
    with open(annot_path, "w", encoding="utf-8") as f:
        json.dump({"source_pdf": Path(cfg.pdf_path).name, "pages": annotations}, f, indent=2)
    print(f"  Annotations saved → {annot_path}\n")

    # Step 0: extract text from clean PDF (no annotation noise)
    print("Extracting text with MarkItDown...")
    markdown_text = extract_text_markitdown(clean_pdf_path)
    md_path = os.path.join(cfg.out_dir, "extracted_text.md")
    Path(md_path).write_text(markdown_text, encoding="utf-8")
    print(f"  Saved → {md_path}  ({len(markdown_text)} chars)\n")

    # Open both PDFs:
    #   clean → annotation-free; used for table detection, text masking, object detection
    #   orig  → original file;   rendered as the base image for final visualization
    doc_clean = fitz.open(clean_pdf_path)
    doc_orig  = fitz.open(cfg.pdf_path)
    total  = len(doc_clean)
    pages  = list(range(total)) if cfg.process_pages is None else cfg.process_pages

    print(f"PDF    : {Path(cfg.pdf_path).name}")
    print(f"Pages  : {total} total | processing {len(pages)}")
    print(f"DPI    : {cfg.render_dpi}  |  scale: {cfg.scale:.4f}")
    print(f"Output : {cfg.out_dir}\n")

    summary = [
        process_page(doc_clean[i], doc_orig[i], i, total, cfg, annotations.get(i + 1, []))
        for i in pages
    ]
    doc_orig.close()
    doc_clean.close()

    summary_data = {"pdf": Path(cfg.pdf_path).name, "pages": summary}
    with open(os.path.join(cfg.out_dir, "extraction_summary.json"), "w") as f:
        json.dump(summary_data, f, indent=2)

    print(f"\n{'='*50}")
    print(f"Done.  Output : {cfg.out_dir}")
    return summary_data


def batch_run(tlkt_dir: str, out_base_dir: str) -> List[dict]:
    """Process every PDF in tlkt_dir, writing each to out_base_dir/{stem}/."""
    results: List[dict] = []
    pdfs = sorted(Path(tlkt_dir).glob("*.pdf"))
    print(f"\nFound {len(pdfs)} PDF(s) in {tlkt_dir}")
    for pdf_path in pdfs:
        stem = pdf_path.stem
        out_dir = str(Path(out_base_dir) / stem)
        print(f"\n{'='*60}")
        print(f"Processing: {pdf_path.name}")
        print(f"{'='*60}")
        cfg = Config(pdf_path=str(pdf_path), out_dir=out_dir)
        try:
            summary = run(cfg)
            results.append({"pdf": pdf_path.name, "status": "ok", **summary})
        except Exception as e:
            print(f"  ERROR: {e}")
            results.append({"pdf": pdf_path.name, "status": f"error: {e}", "pages": []})
    return results


def evaluate(out_base_dir: str, batch_results: List[dict]) -> None:
    """Write evaluation.md and evaluation.csv summarising all PDFs in batch_results."""
    import csv

    md_rows = []
    csv_rows = []

    for r in batch_results:
        pdf_name = r.get("pdf", "unknown")
        status   = r.get("status", "ok")

        if not status.startswith("ok") or not r.get("pages"):
            md_rows.append({
                "pdf": pdf_name, "pages": 0,
                "total_tables": 0, "grid_tables": 0,
                "objects_suppressed": 0, "total_objects": 0,
                "total_texts": 0, "flags": "⚠ error",
            })
            continue

        pages = r["pages"]
        total_tables     = sum(p["table_count"]           for p in pages)
        total_grids      = sum(p.get("grid_table_count", 0) for p in pages)
        total_objects    = sum(p["object_count"]           for p in pages)
        total_suppressed = sum(p.get("objects_suppressed", 0) for p in pages)
        total_texts      = sum(p["stream_text_count"] + p["annot_count"] for p in pages)

        flags = []
        for p in pages:
            # Only warn if grid suppression does NOT explain the zero objects
            if (p["object_count"] == 0
                    and p["annot_count"] > 0
                    and p.get("grid_table_count", 0) == 0):
                flags.append("⚠ no-objects")
                break
        total_raw = total_objects + total_suppressed
        if total_raw > 0 and total_suppressed / total_raw > 0.8:
            flags.append("⚠ high-suppress")

        md_rows.append({
            "pdf": pdf_name,
            "pages": len(pages),
            "total_tables": total_tables,
            "grid_tables": total_grids,
            "objects_suppressed": total_suppressed,
            "total_objects": total_objects,
            "total_texts": total_texts,
            "flags": " ".join(flags) or "ok",
        })

        for p in pages:
            csv_rows.append({
                "pdf":                pdf_name,
                "page":               p["page"],
                "tables":             p["table_count"],
                "grid_tables":        p.get("grid_table_count", 0),
                "objects":            p["object_count"],
                "objects_suppressed": p.get("objects_suppressed", 0),
                "stream_texts":       p["stream_text_count"],
                "annot_texts":        p["annot_count"],
            })

    md_path = os.path.join(out_base_dir, "evaluation.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# TechPack Extractor — Batch Evaluation\n\n")
        f.write("| PDF | Pages | Tables | Grid Tables | Suppressed | Objects | Texts | Flags |\n")
        f.write("|-----|-------|--------|-------------|------------|---------|-------|-------|\n")
        for row in md_rows:
            f.write(
                f"| {row['pdf']} | {row['pages']} | {row['total_tables']} | "
                f"{row['grid_tables']} | {row['objects_suppressed']} | "
                f"{row['total_objects']} | {row['total_texts']} | {row['flags']} |\n"
            )
    print(f"\nEvaluation report  → {md_path}")

    csv_path = os.path.join(out_base_dir, "evaluation.csv")
    fieldnames = ["pdf", "page", "tables", "grid_tables", "objects",
                  "objects_suppressed", "stream_texts", "annot_texts"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"Per-page CSV       → {csv_path}")


def collect_batch_results(out_base_dir: str) -> List[dict]:
    """Read existing extraction_summary.json files to rebuild batch_results without re-processing."""
    results: List[dict] = []
    for subdir in sorted(Path(out_base_dir).iterdir()):
        summary_file = subdir / "extraction_summary.json"
        if not summary_file.exists():
            continue
        with open(summary_file, encoding="utf-8") as f:
            data = json.load(f)
        results.append({"pdf": data["pdf"], "status": "ok", **data})
    return results


if __name__ == "__main__":
    TLKT_DIR = os.path.join(os.path.dirname(__file__), "/home/nbc/dev_object_detect/pdf_2")
    OUT_DIR  = os.path.join(os.path.dirname(__file__), "extractor_output_mk")
    import sys
    if "--evaluate-only" in sys.argv:
        results = collect_batch_results(OUT_DIR)
    else:
        results = batch_run(TLKT_DIR, OUT_DIR)
    evaluate(OUT_DIR, results)
