"""Generate a publication-grade Microsoft Word (.docx) and Markdown (.md) manuscript
strictly formatted to the Elsevier journal template provided by the user, populated
exclusively from the verified frozen v2 A-DL-IID experimental release (1,287 runs,
8 tables, 9 figure captions, 50 verified references).

Outputs:
  - research/publication/A_DL_IID_Elsevier_Manuscript.docx
  - research/publication/A_DL_IID_Elsevier_Manuscript.md
"""

from __future__ import annotations

import csv
import re
import struct
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[2]
PUB_DIR = ROOT / "research/publication"
TABLES_DIR = PUB_DIR / "final_tables"
FIGS_DIR = PUB_DIR / "final_figures"
DOCX_OUT = PUB_DIR / "A_DL_IID_Elsevier_Manuscript.docx"
DOCX_FIGS_OUT = PUB_DIR / "A_DL_IID_Elsevier_Manuscript_WITH_FIGURES.docx"
MD_OUT = PUB_DIR / "A_DL_IID_Elsevier_Manuscript.md"


# ---------------------------------------------------------------------------
# Minimal, standards-compliant OOXML (.docx) writer (zero external deps)
# ---------------------------------------------------------------------------

CONTENT_TYPES_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
  <Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/>
</Types>
"""

RELS_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>
"""

DOC_RELS_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/settings" Target="settings.xml"/>
</Relationships>
"""

SETTINGS_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:settings xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:defaultTabStop w:val="720"/>
  <w:characterSpacingControl w:val="doNotCompress"/>
</w:settings>
"""

STYLES_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:docDefaults>
    <w:rPrDefault>
      <w:rPr>
        <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>
        <w:sz w:val="22"/>
        <w:szCs w:val="22"/>
        <w:color w:val="1A1A1A"/>
      </w:rPr>
    </w:rPrDefault>
    <w:pPrDefault>
      <w:pPr>
        <w:spacing w:after="120" w:line="276" w:lineRule="auto"/>
      </w:pPr>
    </w:pPrDefault>
  </w:docDefaults>

  <w:style w:type="paragraph" w:default="1" w:styleId="Normal">
    <w:name w:val="Normal"/>
    <w:pPr>
      <w:jc w:val="both"/>
      <w:spacing w:after="120" w:line="276" w:lineRule="auto"/>
    </w:pPr>
  </w:style>

  <w:style w:type="paragraph" w:styleId="Title">
    <w:name w:val="Title"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr>
      <w:jc w:val="left"/>
      <w:spacing w:before="0" w:after="160" w:line="280" w:lineRule="auto"/>
    </w:pPr>
    <w:rPr>
      <w:b/>
      <w:sz w:val="32"/>
      <w:szCs w:val="32"/>
      <w:color w:val="111111"/>
    </w:rPr>
  </w:style>

  <w:style w:type="paragraph" w:styleId="Heading1">
    <w:name w:val="heading 1"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr>
      <w:keepNext/>
      <w:jc w:val="left"/>
      <w:spacing w:before="260" w:after="100" w:line="260" w:lineRule="auto"/>
      <w:outlineLvl w:val="0"/>
    </w:pPr>
    <w:rPr>
      <w:b/>
      <w:sz w:val="26"/>
      <w:szCs w:val="26"/>
      <w:color w:val="112B4A"/>
    </w:rPr>
  </w:style>

  <w:style w:type="paragraph" w:styleId="Heading2">
    <w:name w:val="heading 2"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr>
      <w:keepNext/>
      <w:jc w:val="left"/>
      <w:spacing w:before="200" w:after="80" w:line="260" w:lineRule="auto"/>
      <w:outlineLvl w:val="1"/>
    </w:pPr>
    <w:rPr>
      <w:b/>
      <w:sz w:val="23"/>
      <w:szCs w:val="23"/>
      <w:color w:val="1A3C63"/>
    </w:rPr>
  </w:style>

  <w:style w:type="paragraph" w:styleId="TableCaption">
    <w:name w:val="Table Caption"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr>
      <w:keepNext/>
      <w:jc w:val="left"/>
      <w:spacing w:before="200" w:after="80" w:line="240" w:lineRule="auto"/>
    </w:pPr>
    <w:rPr>
      <w:b/>
      <w:sz w:val="20"/>
      <w:szCs w:val="20"/>
    </w:rPr>
  </w:style>

  <w:style w:type="paragraph" w:styleId="Reference">
    <w:name w:val="Reference"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr>
      <w:jc w:val="both"/>
      <w:ind w:left="420" w:hanging="420"/>
      <w:spacing w:after="80" w:line="250" w:lineRule="auto"/>
    </w:pPr>
    <w:rPr>
      <w:sz w:val="20"/>
      <w:szCs w:val="20"/>
    </w:rPr>
  </w:style>
</w:styles>
"""


def _runs_from_inline(text: str, base_sz: int | None = None, base_bold: bool = False, base_italic: bool = False, color: str | None = None) -> str:
    """Parse lightweight inline markup: **bold**, *italic*, ^sup^, ~sub~ into OOXML <w:r> runs."""
    # Tokenize **...**, *...*, ^...^, ~...~
    pattern = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|\^[^^]+\^|~[^~]+~)")
    parts = pattern.split(text)
    xml_parts: list[str] = []
    for part in parts:
        if not part:
            continue
        b = base_bold
        it = base_italic
        vert = None
        content = part
        if part.startswith("**") and part.endswith("**"):
            b = True
            content = part[2:-2]
        elif part.startswith("*") and part.endswith("*"):
            it = True
            content = part[1:-1]
        elif part.startswith("^") and part.endswith("^"):
            vert = "superscript"
            content = part[1:-1]
        elif part.startswith("~") and part.endswith("~"):
            vert = "subscript"
            content = part[1:-1]

        rpr_items: list[str] = []
        if b:
            rpr_items.append("<w:b/>")
        if it:
            rpr_items.append("<w:i/>")
        if vert:
            rpr_items.append(f'<w:vertAlign w:val="{vert}"/>')
        if base_sz is not None:
            rpr_items.append(f'<w:sz w:val="{base_sz}"/><w:szCs w:val="{base_sz}"/>')
        if color:
            rpr_items.append(f'<w:color w:val="{color}"/>')

        rpr = f"<w:rPr>{''.join(rpr_items)}</w:rPr>" if rpr_items else ""
        xml_parts.append(f'<w:r>{rpr}<w:t xml:space="preserve">{escape(content)}</w:t></w:r>')
    return "".join(xml_parts)


class DocxBuilder:
    def __init__(self) -> None:
        self.blocks: list[str] = []
        self.md_lines: list[str] = []
        self.images: list[tuple[str, str, bytes]] = []  # (rId, media_filename, png_bytes)

    def _strip_markup_for_md(self, text: str) -> str:
        # Convert ^x^ and ~x~ to clean Markdown/HTML superscripts/subscripts
        t = re.sub(r"\^([^^]+)\^", r"<sup>\1</sup>", text)
        t = re.sub(r"~([^~]+)~", r"<sub>\1</sub>", t)
        return t

    def add_title(self, text: str) -> None:
        self.blocks.append(
            f'<w:p><w:pPr><w:pStyle w:val="Title"/></w:pPr>{_runs_from_inline(text, base_sz=32, base_bold=True, color="111111")}</w:p>'
        )
        self.md_lines.append(f"# {self._strip_markup_for_md(text)}\n")

    def add_meta_line(self, text: str, italic: bool = False, space_after: int = 60) -> None:
        self.blocks.append(
            f'<w:p><w:pPr><w:jc w:val="left"/><w:spacing w:after="{space_after}" w:line="250" w:lineRule="auto"/></w:pPr>'
            f'{_runs_from_inline(text, base_sz=21, base_italic=italic, color="333333")}</w:p>'
        )
        self.md_lines.append(f"{self._strip_markup_for_md(text)}  ")

    def add_h1(self, text: str, page_break_before: bool = False) -> None:
        pb = "<w:pageBreakBefore/>" if page_break_before else ""
        self.blocks.append(
            f'<w:p><w:pPr><w:pStyle w:val="Heading1"/>{pb}</w:pPr>{_runs_from_inline(text, base_sz=26, base_bold=True, color="112B4A")}</w:p>'
        )
        self.md_lines.append(f"\n## {self._strip_markup_for_md(text)}\n")

    def add_h2(self, text: str) -> None:
        self.blocks.append(
            f'<w:p><w:pPr><w:pStyle w:val="Heading2"/></w:pPr>{_runs_from_inline(text, base_sz=23, base_bold=True, color="1A3C63")}</w:p>'
        )
        self.md_lines.append(f"\n### {self._strip_markup_for_md(text)}\n")

    def add_para(self, text: str, jc: str = "both", space_after: int = 120) -> None:
        self.blocks.append(
            f'<w:p><w:pPr><w:jc w:val="{jc}"/><w:spacing w:after="{space_after}" w:line="276" w:lineRule="auto"/></w:pPr>'
            f'{_runs_from_inline(text)}</w:p>'
        )
        self.md_lines.append(f"{self._strip_markup_for_md(text)}\n")

    def add_equation(self, eq_text: str, eq_num: str) -> None:
        # Clean centered display equation with right-aligned equation number
        self.blocks.append(
            '<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="80" w:after="100" w:line="260" w:lineRule="auto"/></w:pPr>'
            f'{_runs_from_inline(eq_text, base_sz=21, base_italic=False, color="111111")}'
            f'<w:r><w:rPr><w:sz w:val="20"/><w:color w:val="555555"/></w:rPr><w:t xml:space="preserve">      ({escape(eq_num)})</w:t></w:r>'
            "</w:p>"
        )
        self.md_lines.append(f"> {self._strip_markup_for_md(eq_text)}  ({eq_num})\n")

    def add_bullet(self, text: str, prefix: str = "• ") -> None:
        self.blocks.append(
            '<w:p><w:pPr><w:jc w:val="both"/><w:ind w:left="420" w:hanging="240"/>'
            '<w:spacing w:after="80" w:line="264" w:lineRule="auto"/></w:pPr>'
            f'<w:r><w:rPr><w:b/></w:rPr><w:t xml:space="preserve">{escape(prefix)}</w:t></w:r>'
            f'{_runs_from_inline(text)}</w:p>'
        )
        self.md_lines.append(f"- {self._strip_markup_for_md(text)}")

    def add_reference(self, ref_text: str) -> None:
        self.blocks.append(
            f'<w:p><w:pPr><w:pStyle w:val="Reference"/></w:pPr>{_runs_from_inline(ref_text, base_sz=19)}</w:p>'
        )
        self.md_lines.append(f"{self._strip_markup_for_md(ref_text)}\n")

    def add_table(self, caption: str, headers: list[str], rows: list[list[str]], footnote: str | None = None, font_half_pt: int = 16) -> None:
        # Caption
        self.blocks.append(
            f'<w:p><w:pPr><w:pStyle w:val="TableCaption"/></w:pPr>{_runs_from_inline(caption, base_sz=20, base_bold=True, color="112B4A")}</w:p>'
        )
        self.md_lines.append(f"\n**{self._strip_markup_for_md(caption)}**\n")
        self.md_lines.append("| " + " | ".join(headers) + " |")
        self.md_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for r in rows:
            self.md_lines.append("| " + " | ".join(r) + " |")
        if footnote:
            self.md_lines.append(f"\n*{self._strip_markup_for_md(footnote)}*\n")

        # Table XML — full usable width 9,360 twips (6.5 in on Letter with 1-in margins)
        ncols = len(headers)
        first_w = int(9360 * (0.24 if ncols >= 7 else 0.28))
        other_w = (9360 - first_w) // max(ncols - 1, 1)
        col_widths = [first_w] + [other_w] * (ncols - 1)

        tbl_pr = (
            "<w:tblPr>"
            '<w:tblW w:w="9360" w:type="dxa"/>'
            '<w:tblLayout w:type="autofit"/>'
            "<w:tblBorders>"
            '<w:top w:val="single" w:sz="8" w:space="0" w:color="112B4A"/>'
            '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="112B4A"/>'
            '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="D0D7DE"/>'
            '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
            "</w:tblBorders>"
            "<w:tblCellMar>"
            '<w:top w:w="60" w:type="dxa"/><w:bottom w:w="60" w:type="dxa"/>'
            '<w:left w:w="75" w:type="dxa"/><w:right w:w="75" w:type="dxa"/>'
            "</w:tblCellMar>"
            "</w:tblPr>"
        )
        grid = "<w:tblGrid>" + "".join(f'<w:gridCol w:w="{w}"/>' for w in col_widths) + "</w:tblGrid>"

        row_xmls: list[str] = []
        # Header row
        hdr_cells: list[str] = []
        for idx, h in enumerate(headers):
            jc = "left" if idx == 0 else "center"
            hdr_cells.append(
                "<w:tc>"
                f'<w:tcPr><w:tcW w:w="{col_widths[idx]}" w:type="dxa"/>'
                '<w:shd w:val="clear" w:color="auto" w:fill="EAF0F7"/>'
                '<w:tcBorders><w:bottom w:val="single" w:sz="6" w:space="0" w:color="112B4A"/></w:tcBorders>'
                '<w:vAlign w:val="center"/></w:tcPr>'
                f'<w:p><w:pPr><w:jc w:val="{jc}"/><w:spacing w:after="0" w:line="220" w:lineRule="auto"/></w:pPr>'
                f'{_runs_from_inline(h, base_sz=font_half_pt, base_bold=True, color="112B4A")}</w:p>'
                "</w:tc>"
            )
        row_xmls.append("<w:tr><w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>" + "".join(hdr_cells) + "</w:tr>")

        # Body rows
        for r_idx, row in enumerate(rows):
            bg = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
            cells: list[str] = []
            for idx, val in enumerate(row):
                jc = "left" if idx == 0 else "center"
                cells.append(
                    "<w:tc>"
                    f'<w:tcPr><w:tcW w:w="{col_widths[idx]}" w:type="dxa"/>'
                    f'<w:shd w:val="clear" w:color="auto" w:fill="{bg}"/>'
                    '<w:vAlign w:val="center"/></w:tcPr>'
                    f'<w:p><w:pPr><w:jc w:val="{jc}"/><w:spacing w:after="0" w:line="216" w:lineRule="auto"/></w:pPr>'
                    f'{_runs_from_inline(val, base_sz=font_half_pt)}</w:p>'
                    "</w:tc>"
                )
            row_xmls.append("<w:tr><w:trPr><w:cantSplit/></w:trPr>" + "".join(cells) + "</w:tr>")

        self.blocks.append(f"<w:tbl>{tbl_pr}{grid}{''.join(row_xmls)}</w:tbl>")

        if footnote:
            self.blocks.append(
                '<w:p><w:pPr><w:jc w:val="left"/><w:spacing w:before="40" w:after="160" w:line="230" w:lineRule="auto"/></w:pPr>'
                f'{_runs_from_inline(footnote, base_sz=17, base_italic=True, color="444444")}</w:p>'
            )
        else:
            self.blocks.append('<w:p><w:pPr><w:spacing w:after="120"/></w:pPr></w:p>')

    def add_figure_image(self, img_path: Path, alt_name: str, max_width_in: float = 6.2, max_height_in: float = 7.0) -> None:
        """Embed a high-resolution PNG natively via OOXML DrawingML preserving exact aspect ratio."""
        data = img_path.read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n", f"Not a valid PNG: {img_path}"
        w_px, h_px = struct.unpack(">II", data[16:24])
        emu_per_in = 914400
        cx = int(max_width_in * emu_per_in)
        cy = int(cx * (h_px / max(w_px, 1)))
        max_cy = int(max_height_in * emu_per_in)
        if cy > max_cy:
            cy = max_cy
            cx = int(cy * (w_px / max(h_px, 1)))

        idx = len(self.images) + 1
        rid = f"rIdImg{idx}"
        media_name = f"fig{idx:02d}.png"
        self.images.append((rid, media_name, data))

        drawing = (
            '<w:p><w:pPr><w:keepNext/><w:jc w:val="center"/><w:spacing w:before="140" w:after="60"/></w:pPr>'
            "<w:r><w:drawing>"
            '<wp:inline distT="0" distB="0" distL="0" distR="0">'
            f'<wp:extent cx="{cx}" cy="{cy}"/>'
            '<wp:effectExtent l="0" t="0" r="0" b="0"/>'
            f'<wp:docPr id="{idx}" name="{escape(alt_name)}"/>'
            "<wp:cNvGraphicFramePr>"
            '<a:graphicFrameLocks noChangeAspect="1"/>'
            "</wp:cNvGraphicFramePr>"
            "<a:graphic>"
            '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            "<pic:pic>"
            "<pic:nvPicPr>"
            f'<pic:cNvPr id="{idx}" name="{escape(media_name)}"/>'
            "<pic:cNvPicPr/>"
            "</pic:nvPicPr>"
            "<pic:blipFill>"
            f'<a:blip r:embed="{rid}"/>'
            "<a:stretch><a:fillRect/></a:stretch>"
            "</pic:blipFill>"
            "<pic:spPr>"
            f'<a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
            "</pic:spPr>"
            "</pic:pic>"
            "</a:graphicData>"
            "</a:graphic>"
            "</wp:inline>"
            "</w:drawing></w:r></w:p>"
        )
        self.blocks.append(drawing)

    def write(self, docx_path: Path, md_path: Path | None = None) -> None:
        sect_pr = (
            "<w:sectPr>"
            '<w:pgSz w:w="12240" w:h="15840"/>'
            '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="720" w:footer="720" w:gutter="0"/>'
            "</w:sectPr>"
        )
        doc_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document'
            ' xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
            ' xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
            ' xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"'
            ' xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'
            ' xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f"<w:body>{''.join(self.blocks)}{sect_pr}</w:body>"
            "</w:document>"
        )
        img_rels = "".join(
            f'  <Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{media_name}"/>\n'
            for rid, media_name, _ in self.images
        )
        doc_rels_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
            '  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>\n'
            '  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/settings" Target="settings.xml"/>\n'
            f"{img_rels}"
            "</Relationships>\n"
        )
        with zipfile.ZipFile(docx_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", CONTENT_TYPES_XML)
            zf.writestr("_rels/.rels", RELS_XML)
            zf.writestr("word/_rels/document.xml.rels", doc_rels_xml)
            zf.writestr("word/styles.xml", STYLES_XML)
            zf.writestr("word/settings.xml", SETTINGS_XML)
            zf.writestr("word/document.xml", doc_xml)
            for _, media_name, data in self.images:
                zf.writestr(f"word/media/{media_name}", data)

        if md_path is not None:
            md_path.write_text("\n".join(self.md_lines) + "\n", encoding="utf-8")


def _load_csv(name: str) -> tuple[list[str], list[list[str]]]:
    with open(TABLES_DIR / name, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    # Replace ASCII "+/-" and "--" cleanly with typographic "±" and "–"
    clean_hdr = [c.replace("+/-", "±").replace("--", "–") for c in rows[0]]
    clean_rows = [[c.replace("+/-", "±").replace("--", "–").replace("->", "→") for c in r] for r in rows[1:]]
    return clean_hdr, clean_rows


def _load_references_from_manuscript() -> list[str]:
    text = (PUB_DIR / "final_manuscript.md").read_text(encoding="utf-8")
    sec = text.split("## XI. References", 1)[1].strip()
    refs: list[str] = []
    for line in sec.splitlines():
        s = line.strip()
        if s.startswith("["):
            # Strip backticks around DOIs for clean print typography
            s = s.replace("`", "")
            refs.append(s)
    assert len(refs) == 50, f"Expected 50 verified references, found {len(refs)}"
    return refs


def build_manuscript(embed_figures: bool = False) -> None:
    doc = DocxBuilder()

    # =========================================================================
    # FRONT MATTER (EXACT ELSEVIER TEMPLATE STRUCTURE)
    # =========================================================================
    doc.add_title(
        "A Model-Agnostic Framework for Drift Detection and Selective Adaptation in Lightweight Network Intrusion Detection Systems"
    )
    doc.add_meta_line("[Author 1 Full Name]^1^*, [Author 2 Full Name]^1^, [Author 3 Full Name]^1^", space_after=40)
    doc.add_meta_line("^1^ [Department, Institution, City, Country]", italic=True, space_after=40)
    doc.add_meta_line(
        "*Corresponding author: [email address] | ORCID: [0000-0000-0000-0000, if available]",
        italic=True,
        space_after=160,
    )

    # =========================================================================
    # ABSTRACT & KEYWORDS
    # =========================================================================
    doc.add_h1("Abstract")
    doc.add_para(
        "Lightweight network intrusion detection systems (NIDS) increasingly rely on compact neural models or compressed tree ensembles to meet tight memory and latency budgets. However, static models trained offline degrade sharply when network traffic evolves across capture sessions or emerging attack families, while practical deployments rarely provide immediate ground-truth labels for supervised drift monitoring. This paper presents a model-agnostic, label-free hybrid drift-monitoring and selective-adaptation framework that decouples distribution-shift detection and continual model updating from the underlying classifier backbone. The framework combines stationary-calibrated input-space (Kolmogorov–Smirnov and Population Stability Index), representation-space (unbiased RBF-kernel Maximum Mean Discrepancy, where latent embeddings exist), and output-space (predictive entropy) statistics inside a cooldown-gated trigger that queries a bounded annotation budget (B = 300 flows per alarm) and updates the classifier via class-balanced experience replay. We evaluate the framework across 1,287 prequential runs (10 random seeds × 8 stationary and non-stationary scenarios × 12 models, plus 320 unconfounded ablations, 6 controlled 100-flow explainability audits, and an isolated 9-component latency profile) on UNSW-NB15 and CICIDS2017 under programmatically verified five-way disjoint splits (100/100 zero-overlap certificates). Rather than claiming universal neural superiority, our results establish an explicit size–labels–accuracy Pareto frontier: pairing our framework with an INT8-quantized DNN-BiLSTM backbone (A-DL-IID, 132.7–150.7 KB) yields unanimous 10/10-seed gains over static neural baselines across all seven drift scenarios (+1.50 to +32.42 percentage points), maintains 0.0% stationary false alarms, and leads or ties on unseen-attack regimes (94.81% pure unseen; 93.52% unseen+covariate) using 300 labels. Simultaneously, plugging gradient-boosted trees into the exact same framework (Adaptive XGBoost, 170.8–250.8 KB; Adaptive LightGBM, 379.3–408.4 KB) significantly outperforms A-DL-IID on heterogeneous multi-day and official capture shifts (+7.63 to +8.66 percentage points on CICIDS2017; +2.91 to +2.93 percentage points on UNSW official, global Holm-88 p ≤ 0.00485) at 1.3×–3.0× larger footprint. Unconfounded ablations further show that hybrid monitoring eliminates single-detector blind spots, class-balanced replay drives covariate and recurring stability whereas proximal L2 anchoring (λ = 10^-3^) is negligible (<0.1 percentage points), static genetic-algorithm feature pruning degrades shift robustness across all eight scenarios (-0.16 to -13.74 percentage points), zero-label pseudo-labeling collapses on 5/5 seeds, and LIME versus KernelSHAP exhibit low cross-explainer rank agreement (Spearman ρ = 0.384–0.412) despite strong individual post-adaptation stability (ρ = 0.910–0.963)."
    )

    doc.add_h1("Keywords")
    doc.add_para(
        "Concept drift; Network intrusion detection; Lightweight machine learning; Dynamic quantization; Label-free drift detection; Experience replay; Explainable artificial intelligence",
        jc="left",
    )

    # =========================================================================
    # 1. INTRODUCTION
    # =========================================================================
    doc.add_h1("1. Introduction")
    doc.add_para(
        "Machine learning (ML) and deep learning (DL) have become central to modern network intrusion detection systems (NIDS) tasked with identifying malicious traffic across enterprise, edge, and resource-constrained network environments [1,12,42]. To satisfy strict memory and latency ceilings on network gateways, recent studies have prioritized compact architectures—including quantized hybrid deep neural network–bidirectional long short-term memory (DNN-BiLSTM) classifiers [1–3], lightweight convolutional-recurrent hybrids [4–6], compact gateway neural networks [8], and pruned or distilled detectors [10,11]. Notably, Khan et al. [1] proposed DL-IID, combining genetic-algorithm (GA) wrapper feature selection, a compact DNN-BiLSTM, post-training INT8 dynamic quantization (≈108–151 KB), and LIME explainability."
    )
    doc.add_para(
        "Despite strong accuracy on stationary test splits, offline-trained NIDS exhibit a well-documented operational vulnerability: real network traffic is inherently non-stationary [15,16,30,31]. Application churn, routing updates, day-to-day workload shifts, and emerging attack families continually alter both the input feature distribution P~t~(X) (covariate or virtual drift) and the conditional threat boundary P~t~(Y | X) (real concept drift). When static models are deployed without adaptation, post-drift Macro-F1 degrades sharply—by 4.7 to 32.4 percentage points (pp) on neural models and up to 22.9 pp on static tree ensembles in our multi-day and controlled evaluations."
    )
    doc.add_para(
        "Prior drift-adaptation literature addresses parts of this problem but leaves four critical gaps unresolved. First, classical streaming detectors such as ADWIN [17], DDM, and Hoeffding Adaptive Trees (HAT) [47] assume continuous, immediate ground-truth error feedback [19,20,31], whereas analyst verification in Security Operations Centers (SOCs) is expensive and delayed [30]. Second, unsupervised drift-detector benchmarks [22] demonstrate that individual statistics—such as Kolmogorov–Smirnov (KS) ensembles [27], Equal-Intensity k-Means [21], or Maximum Mean Discrepancy (MMD) [35,46]—each suffer severe blind spots under specific shift modalities, yet NIDS studies rarely evaluate input, representation, and output-confidence signals side-by-side under unified stationary false-alarm calibration. Third, recent adaptive NIDS proposals—including contrastive autoencoders (AOC-IDS [24]), representation alignment (ReCDA [25]), multi-agent online deep learning [26], gated virtual-vs-real filtering (GDD-MKA [33]), LoRA-adapted recurrent autoencoders [34], and continual replay frameworks (DRIFT-CL [32], Guo et al. [28])—tightly couple adaptation to a single neural architecture while omitting fair comparisons against equivalently adapted gradient-boosted decision trees (XGBoost [43], LightGBM [44]) or suffering from evaluation leakage across calibration, replay, and stream splits [30,39]. Fourth, lightweight NIDS evaluations often report single-flow inference latency while overlooking windowed monitoring latency, CPU thread contention, re-quantization swap cost, and whether post-hoc explanations (LIME [36], KernelSHAP [45]) remain faithful or mutually consistent after adaptation [37,38]."
    )
    doc.add_para(
        "The objective of this study is to design, formalize, and rigorously audit a model-agnostic, label-free drift-monitoring and selective-adaptation framework that drives heterogeneous lightweight NIDS backbones (quantized DNN-BiLSTM, XGBoost, and LightGBM) under strict zero-leakage prequential evaluation. We explicitly distinguish our methodological/analytical contributions from our systems/engineering contributions:"
    )
    doc.add_bullet(
        "**Model-agnostic label-free monitoring and selective-adaptation formulation:** We formalize a stationary-calibrated, cooldown-gated hybrid monitor (KS, PSI, unbiased RBF-kernel MMD^2^, and predictive entropy) paired with bounded querying (B = 300) and class-balanced experience replay that interfaces identically with quantized neural and gradient-boosted tree backbones.",
        prefix="1. ",
    )
    doc.add_bullet(
        "**Empirical proof of detector complementarity and the size–labels–accuracy Pareto frontier:** Across 10 random seeds and 8 cleanly separated scenarios (960 comparative runs + 200 detector ablations), we show that hybrid monitoring eliminates single-detector blind spots at 0.0% stationary false-alarm rate (FAR), and that adaptive GBDTs lead on heterogeneous tabular shifts (+2.9 to +8.7 pp) whereas A-DL-IID defines the ultra-compact (132.7–150.7 KB), minimum-UNSW-label (300 labels) Pareto corner.",
        prefix="2. ",
    )
    doc.add_bullet(
        "**Unconfounded negative and mechanistic design findings:** Through isolated ablations (120 component runs + 6 controlled 100-flow XAI audits), we prove that offline GA feature pruning harms shift robustness across all eight scenarios, zero-label pseudo-labeling consistently collapses, proximal L2 regularization (λ = 10^-3^) is redundant once replay is active, and LIME versus KernelSHAP exhibit low cross-explainer rank agreement despite high within-explainer post-adaptation stability.",
        prefix="3. ",
    )
    doc.add_bullet(
        "**Zero-leakage prequential harness and isolated nine-component latency profile (systems contribution):** We engineer a five-way stratified disjoint splitting protocol verified by 100/100 runtime zero-leakage certificates and isolate every inline, monitoring, fine-tuning, and atomic INT8 swap latency component on Apple M1 Pro ARM64 hardware.",
        prefix="4. ",
    )

    # =========================================================================
    # 2. MATERIALS AND METHODS
    # =========================================================================
    doc.add_h1("2. Materials and methods")

    doc.add_h2("2.1. Study design and data sources")
    doc.add_para(
        "This study employs a strictly prequential (test-then-detect-then-adapt) streaming evaluation design [15] across two public enterprise/mixed network-flow benchmarks: UNSW-NB15 [40] and CICIDS2017 [41]. UNSW-NB15 comprises an official training capture (175,341 flows; 68.06% attack across nine attack families) and an official testing capture (82,332 flows; 55.06% attack) collected under distinct session distributions. CICIDS2017 provides multi-day chronological packet-flow captures spanning Tuesday benign/brute-force activity, Wednesday DoS/Heartbleed, Thursday WebAttacks, Friday DDoS, and Friday PortScan. Both datasets are public-use, anonymized benchmark datasets containing no personally identifiable human-subject data. We explicitly bound our claims to enterprise and general tabular network-flow benchmarks; native IoT protocol telemetry (e.g., MQTT, CoAP, Zigbee, or Modbus) is out of scope of the present experimental dataset and designated as required future work."
    )

    doc.add_h2("2.2. Features, target definitions, and drift scenarios")
    doc.add_para(
        "The classification target is binary intrusion detection: y ∈ {0, 1}, where 0 denotes Benign traffic and 1 denotes Attack traffic. After removing identifier, timestamp, and target-leakage columns, UNSW-NB15 retains 42 numeric and categorical-encoded tabular flow features, and CICIDS2017 retains 78 flow-level features. To avoid confounding unseen-attack emergence with session shifts or synthetic feature perturbations, we construct eight cleanly separated evaluation scenarios:"
    )
    doc.add_bullet("**UNSW_stationary:** 18 non-overlapping in-distribution windows (1,500 flows each) drawn from the held-out UNSW stream pool to quantify stationary false-alarm rate.", prefix="1. ")
    doc.add_bullet("**UNSW_natural_official_shift:** Windows w = 0..5 from the UNSW training stream pool followed by w = 6..17 from the official UNSW testing capture (natural inter-capture shift).", prefix="2. ")
    doc.add_bullet("**CICIDS2017_natural_multiday:** Initialized strictly on Tuesday plus the first 70% of Wednesday (76,499 flows), then evaluated chronologically across 15 windows of 2,000 flows: Wednesday final 30% (Wed_InDist, w = 0..2), Thursday WebAttacks (w = 3..6), Friday DDoS (w = 7..10), and Friday PortScan (w = 11..14).", prefix="3. ")
    doc.add_bullet("**UNSW_pure_unseen_attacks:** Trained only on Normal traffic plus five known families (Generic, Exploits, Fuzzers, DoS, Reconnaissance; 147,577 flows); windows w = 6..17 inject four held-out families (Analysis, Backdoor, Shellcode, Worms; 27,764 flows) drawn from the same capture with strictly zero synthetic covariate perturbation (cov = 0.0).", prefix="4. ")
    doc.add_bullet("**UNSW_unseen_plus_covariate:** Same de-confounded unseen-attack partition paired explicitly with a 0.55-intensity covariate shift at w = 6 to isolate compound shift effects.", prefix="5. ")
    doc.add_bullet("**UNSW_pure_sudden_covariate:** Abrupt feature-location and scale shift introduced at w = 6 across non-overlapping stream-pool windows.", prefix="6. ")
    doc.add_bullet("**UNSW_gradual_covariate:** Strictly 0.0 drift intensity for all w < 6, ramping smoothly via a raised-cosine schedule across w = 6..12.", prefix="7. ")
    doc.add_bullet("**UNSW_recurring_regime:** Alternating feature regimes A → B → A → B every four windows to quantify backward catastrophic forgetting.", prefix="8. ")

    doc.add_h2("2.3. Data preprocessing")
    doc.add_para(
        "Every raw record is assigned a globally unique 64-bit sample_id prior to partitioning. Explicit leakage-prevention guards assert that identifier and target columns (id, label, attack_cat, Flow ID, Source/Destination IP, Timestamp) are stripped before preprocessing. Non-finite values (Inf/NaN) in CICIDS2017 flow rates are replaced with finite medians learned strictly on the training split. Categorical UNSW fields (proto, service, state) are ordinal-encoded with explicit unknown-category handling, and continuous features are standardized (zero mean, unit variance) using TabularIDSPreprocessor fitted exclusively on the isolated training partition (train). All downstream splits (val, ref_cal, replay_init, stream_pool, and external captures) are transformed strictly using the frozen training-split statistics, reconciling exact flow totals across partitions as summarized in Table 1."
    )

    doc.add_h2("2.4. Drift detection and selective adaptation framework")
    doc.add_para(
        "Consider a stream of non-overlapping unlabeled flow windows W~w~ = {x~w,i~}~i=1..Nw~. Any classifier backbone exposing three primitives—predict_proba(X), optional extract_embeddings(X), and adapt(X~mix~, y~mix~)—plugs directly into our framework (Figure 1). We instantiate three lightweight backbones: (i) A-DL-IID, preserving the compact DNN-BiLSTM architecture of [1] (FC(d→128) → ReLU → Dropout(0.2) → FC(128→64) → ReLU → BiLSTM(64×2) → FC(128→2), corrected to output raw logits for numerically stable cross-entropy loss) with PyTorch INT8 dynamic quantization on nn.LSTM via qnnpack (132.7–150.7 KB); (ii) Adaptive XGBoost (max_depth = 6, n_estimators = 150, learning_rate = 0.1; 170.8–250.8 KB under drift) [43]; and (iii) Adaptive LightGBM (num_leaves = 31, n_estimators = 150, learning_rate = 0.1; 379.3–408.4 KB under drift) [44]."
    )
    doc.add_para(
        "At each window w, inference executes first on the active model before any drift check or update (strict test-first evaluation). The label-free hybrid monitor computes up to four complementary shift statistics against reference state R~w~: (1) top-k mean two-sample Kolmogorov–Smirnov distance s~KS~(w) across k = min(5, d) most-shifted features; (2) top-k mean Population Stability Index s~PSI~(w) over reference decile bins with Laplace smoothing ε = 10^-6^; (3) unbiased RBF-kernel Maximum Mean Discrepancy s~MMD~(w) [46] over m = 300 subsampled penultimate embeddings Z~w~ (computed for neural backbones and omitted gracefully for tree backbones); and (4) standardized mean predictive entropy excursion s~Ent~(w) = |H̄~w~ − μ~H~| / (σ~H~ + 10^-4^)."
    )
    doc.add_para(
        "To guarantee uniform false-alarm control without manual per-dataset threshold tuning, each active statistic m ∈ A is calibrated prior to deployment over B~cal~ = 20 disjoint stationary sub-windows drawn from ref_cal, establishing conservative upper bounds τ~m~ = μ~m~^cal^ + κ·σ~m~^cal^ with calibrated floors. The hybrid composite drift score is the normalized max-fusion across active statistics:"
    )
    doc.add_equation("S~w~  =  max~m ∈ A~ ( s~m~(w) / τ~m~ )", "1")
    doc.add_para(
        "An adaptation alarm fires if and only if S~w~ > 1.0 and elapsed windows since the previous adaptation satisfy c~w~ ≥ L~cd~ (L~cd~ = 2). Upon alarm, the system requests oracle labels for a bounded budget of B = 300 flows selected via uncertainty-stratified querying (70% highest predictive entropy near the decision boundary, 30% uniform coverage) and inserts them into a fixed-capacity class-balanced reservoir replay buffer M (capacity M = 4,000, balanced equally between Benign and Attack reservoirs). For updating, ⌊r·B⌋ = 450 replay flows (r = 1.5) are combined with the 300 newly queried flows. For A-DL-IID, the FP32 shadow network is fine-tuned for 6 epochs (Adam, η = 5 × 10^-4^, batch size 64) with optional proximal L2 anchoring (λ/2)||θ − θ~prev~||~2~^2^ (λ = 10^-3^), dynamically re-quantized to INT8, and atomically swapped into the inference slot. For Adaptive XGBoost and Adaptive LightGBM, the tree ensemble is refitted over the updated replay buffer with up-weighted newly queried flows under identical trigger timings and budgets. Critically, when refreshing R~w+1~ after adaptation, we enforce reset_cooldown = False and preserve_calibrated_ent_std = True so the calibrated entropy scale σ~H~ does not collapse onto a single post-adaptation window, eliminating consecutive-trigger storms."
    )

    doc.add_h2("2.5. Model training and validation")
    doc.add_para(
        "Training-capture records are partitioned into five strictly disjoint stratified subsets: train (60% UNSW / 70% CICIDS init), val (10% / 14%, early stopping only), ref_cal (5% / 8%, unlabeled drift calibration), replay_init (5% / 8%, initial replay seeding), and stream_pool (20% UNSW; strictly chronological future captures for CICIDS2017). Runtime assertions verify pairwise zero overlap across all five splits and zero duplicate sample_ids across all evaluation windows, writing auditable certificates for every run (100/100 PASS)."
    )
    doc.add_para(
        "We benchmark 12 models across 10 independent random seeds (42, 100, 202, 303, 404, 505, 606, 707, 808, 909; 960 comparative runs): our three framework-integrated models (A-DL-IID, Adaptive XGBoost, Adaptive LightGBM), two neural adaptation baselines (Oracle ADWIN using 100% supervised error feedback; Periodic retraining every K = 4 windows), a fully trained streaming tree baseline (Streaming River HAT [47,48] initialized on 100% of train with 150 online labels/window), and six static baselines (Static DL-IID INT8, Static DL-IID + GA INT8, Static MLP, Static RandomForest, Static XGBoost, Static LightGBM). We additionally execute 320 unconfounded 5-seed ablation runs (200 detector-complementarity runs in Ablation 1; 120 component-isolation runs in Ablation 2 isolating replay, proximal regularization, querying, pseudo-labeling at τ = 0.90, and budgets B ∈ {100, 300, 600}), 6 controlled 100-flow XAI audits across 3 seeds (Ablation 3), and an isolated 9-component latency benchmark, totaling 1,287 verified runs."
    )

    doc.add_h2("2.6. Evaluation metrics and statistical analysis")
    doc.add_para(
        "Because NIDS traffic exhibits severe class imbalance and shifting attack priors, post-drift Macro-F1 is our primary predictive metric, supplemented by Accuracy, False Positive Rate (FPR), False Negative Rate (FNR), total queried labels, stationary false-alarm count, serialized model footprint (KB), and per-component latency (ms). For offline XAI auditing (Ablation 3), Static and Adapted models are evaluated on identical 100-flow balanced unseen post-drift panels (50 Benign, 50 Attack) and identical ref_cal[:1000] backgrounds using Spearman ρ, Kendall τ, mean-centered Pearson r, Top-10 Jaccard overlap, and Top-5 deletion faithfulness (mean predicted-class probability drop upon masking the top-5 attributed features to background means)."
    )
    doc.add_para(
        "Across all 88 paired comparative tests (A-DL-IID vs. 11 baselines × 8 scenarios, n = 10 seeds), we report 95% confidence intervals, paired Student's t-tests (df = 9), exact two-sided Wilcoxon signed-rank tests (minimum exact p = 2/2^10^ = 0.001953), Shapiro–Wilk normality diagnostics, bias-corrected Hedges' g~z~, within-scenario Holm–Bonferroni correction (Holm-11) [49], global Holm–Bonferroni correction across all 88 tests (Holm-88), and global Benjamini–Hochberg false discovery rate (FDR) q-values [50]. Whenever Shapiro–Wilk rejects normality (p < 0.05, observed in 14/88 tests due to static-model collapse tails), exact Wilcoxon serves as the primary valid inference."
    )

    doc.add_h2("2.7. Reproducibility and software")
    doc.add_para(
        "All 1,287 runs and isolated warm-up-stabilized latency profiles (20 warm-up runs; 30–200 timed trials) were executed on an Apple M1 Pro workstation (8-core ARM64 CPU, 16 GB RAM, macOS 15.7.7) using Python 3.11.13, PyTorch 2.5.1 (qnnpack INT8 backend), XGBoost 2.1.4, LightGBM 4.7.0, River 0.22.0, SciPy, scikit-learn, LIME 0.2.0.1, and SHAP 0.47.2. All source code, frozen v2 result tables, statistical tests, publication figure generators, and four interactive Google Colab / VS Code notebooks are publicly archived at https://github.com/aravindjey/A-DL-IID (verified code hash 029fe4e5bad65c99; 11/11 automated unit and leakage tests passing)."
    )

    # =========================================================================
    # 3. RESULTS
    # =========================================================================
    doc.add_h1("3. Results")

    doc.add_h2("3.1. Dataset and stream characteristics")
    doc.add_para(
        "Table 1 summarizes the five-way disjoint partitions and stream compositions across UNSW-NB15 and CICIDS2017. All 100 runtime leakage-audit certificates across all 10 seeds passed with exactly 0 split overlaps and 0 inter-window sample duplicates. In UNSW-NB15, the official capture exhibits a pronounced natural prior and attack-family shift relative to training (attack share drops from 68.06% in the 175,341-flow training capture to 55.06% in the 82,332-flow testing capture). In CICIDS2017, attack proportions fluctuate sharply across chronological days—from 23.09% in the Tuesday + early Wednesday initialization block and 4.28% in Wednesday's tail (Wed_InDist) to rare minority attacks on Thursday WebAttacks, high-volume bursts on Friday DDoS, and short-duration probes on Friday PortScan. Across all 1,287 runs, zero consecutive-adaptation violations occurred."
    )

    doc.add_h2("3.2. Overall comparative model performance")
    doc.add_para(
        "Table 2 and Figure 2 present post-drift Macro-F1 across all 12 models and 8 scenarios (10 seeds), Table 3 and Figure 3 summarize the three-way size–labels–accuracy Pareto trade-offs, and Table 4 reports key paired statistical tests from the full 88-test matrix. Across the 88 comparisons, A-DL-IID achieves 26 statistically significant global Holm-88 wins (43 within-scenario Wilcoxon Holm-11 wins) against static, periodic, and streaming baselines, with 9 global Holm-88 losses occurring exclusively against our larger adaptive GBDT instantiations and static tree ensembles under specific tabular regimes."
    )
    doc.add_para(
        "Within the neural family, A-DL-IID (132.7–150.7 KB) outperforms Static DL-IID (INT8), Static DL-IID + GA, and Static MLP on 10/10 seeds across all seven non-stationary scenarios (+1.50 to +32.42 pp; all significant via exact Wilcoxon Holm-11 p = 0.0215), lifting mean non-stationary Macro-F1 from 76.96% (Static DL-IID) to 85.77% (+8.81 pp) while maintaining 0.0% stationary false alarms (93.71% Macro-F1 on UNSW_stationary; 0.0 adaptations). On UNSW_gradual_covariate (Figure 5b), A-DL-IID records 0.0 pre-drift alarms before w = 6, uses 900 total labels (3.0 triggers), and significantly beats Oracle ADWIN (+1.86 pp, 10/10 wins, global Holm-88 p = 0.00493). On UNSW_pure_unseen_attacks (Figure 5a), A-DL-IID (94.81%) ties Adaptive XGBoost (94.85%, p = 0.760) and significantly beats Oracle ADWIN (93.31%, global Holm-88 p = 0.00059, as ADWIN fails to trigger on 10/10 seeds), reducing post-drift FPR from 10.56% to 5.99% using half the labels of adaptive GBDTs (300 vs. 600–780). On compound UNSW_unseen_plus_covariate, static XGBoost (84.35%) and LightGBM (83.07%) collapse while A-DL-IID (93.52%) matches or leads all 12 models using 300 labels."
    )
    doc.add_para(
        "The Pareto frontier (Table 3, Figure 3) cleanly separates operational regimes: Static MLP (56.5–74.5 KB) defines the zero-label minimum-size boundary (77.87% mean non-stationary F1); A-DL-IID (132.7–150.7 KB, 759 mean drift labels) defines the ultra-compact adaptive knee (85.77% non-stationary F1, 0.0 stationary alarms); Adaptive XGBoost (170.8–250.8 KB, 926 mean labels) advances non-stationary F1 to 88.08% (78.03% mean natural shifts); and Adaptive LightGBM (379.3–408.4 KB, 973 mean labels) reaches 88.23% (78.56% mean natural shifts). Both Streaming River HAT (5.49–9.11 MB, 2,636 mean labels, 79.96% non-stationary F1) and Static RandomForest (2.81–19.22 MB, 84.11%) are strictly Pareto-dominated."
    )

    doc.add_h2("3.3. Backbone-specific and natural-shift performance")
    doc.add_para(
        "Applying our exact label-free Hybrid monitor and class-balanced replay loop to GBDT backbones produces dramatic recovery over their static counterparts: Adaptive XGBoost gains +18.21 pp on CICIDS2017 (45.54% → 63.75%) and +5.33 pp on UNSW Official (86.99% → 92.32%), while Adaptive LightGBM gains +22.92 pp on CICIDS2017 (41.85% → 64.77%) and +5.30 pp on UNSW Official (87.04% → 92.34%). Consequently, both Adaptive XGBoost and Adaptive LightGBM significantly outperform A-DL-IID on CICIDS2017_natural_multiday (63.75% and 64.77% vs. 56.12%, 0/10 wins for A-DL-IID, global Holm-88 p = 0.00485 and 0.00014) and UNSW_natural_official_shift (92.32% and 92.34% vs. 89.41%, global Holm-88 p = 0.00014 and 0.00036). On CICIDS2017, A-DL-IID (56.12%) does not statistically outperform Oracle ADWIN (54.92%, p = 0.145), Periodic K = 4 (55.62%, p = 0.594), or full-train Streaming River HAT (55.81%, p = 0.763), though A-DL-IID significantly beats River HAT across all seven UNSW scenarios (+1.40 to +8.90 pp) at 45×–68× smaller size."
    )
    doc.add_para(
        "Inspecting per-day trajectories on CICIDS2017 (Figure 4b) isolates the exact mechanism behind the GBDT advantage. On Thursday WebAttacks (rare minority attacks where Accuracy exceeds 98.3% yet FNR remains 52.2–55.0%), A-DL-IID (61.33%) slightly edges Adaptive XGBoost (59.93%) and Adaptive LightGBM (60.30%). On Friday DDoS, A-DL-IID (79.44%, FNR 9.6%) nearly matches both adaptive GBDTs (80.39–80.50%). The entire −7.6 to −8.7 pp aggregate deficit occurs on Friday PortScan, where axis-aligned tree splits rapidly isolate ultra-short scan flows from B = 300 queried samples (51.6–51.9% F1, FNR 74.4–75.0%), whereas six epochs of low-learning-rate neural fine-tuning mixed 1.5:1 with historical replay fail to shift the DNN-BiLSTM boundary (27.2% F1, FNR 100%). On UNSW Official (Figure 4a), a single alarm at w = 6 with 300 labels reduces A-DL-IID post-drift FPR by over 10 pp relative to Static DL-IID."
    )

    doc.add_h2("3.4. Operational latency and resource footprint analyses")
    doc.add_para(
        "Table 8 and Figure 9 report isolated warm-up-stabilized latencies across all nine pipeline stages on Apple M1 Pro ARM64. Single-flow INT8 inference requires 0.40 ms (median 0.36 ms, p95 0.57 ms; 2,509 flows/s), and batched INT8 classification over N = 1,500 flows takes only 10.58 ms (0.0071 ms/flow; 141,726 flows/s). FP32 representation extraction takes 8.81 ms, PSI monitoring 15.90 ms, MMD monitoring 12.41 ms, and entropy monitoring 0.04 ms, whereas SciPy's per-feature KS loop requires 74.40 ms across 42 features. Although the sum of isolated stages is 122.14 ms, end-to-end sequential window execution requires 231.71 ms (0.1545 ms/flow; 6,474 flows/s), exposing ≈109.6 ms of OpenMP/GCD CPU thread-pool contention when PyTorch and SciPy alternate inside a single process. When drift is confirmed, shadow FP32 fine-tuning (B = 300, 6 epochs) completes in 281.91 ms and dynamic INT8 re-quantization plus atomic model swap takes just 6.62 ms (288.52 ms total)."
    )

    doc.add_h2("3.5. Sensitivity, ablation, and explainability analyses")
    doc.add_para(
        "**Ablation 1 — Drift detector complementarity (Table 5, Figure 6):** Across 5 seeds and 5 scenarios (200 runs), every individual label-free statistic suffers at least one severe blind spot. KS_Only and PSI_Only completely miss UNSW_natural_official_shift (0.0 triggers, 84.74% vs. 89.55% for Hybrid_LF, −4.82 pp, p = 0.0004), and MMD_Only misses 4/5 UNSW Official seeds (85.68%, −3.87 pp, p = 0.0078). Conversely, Entropy_Only detects UNSW Official (89.60%) but fails on UNSW Sudden Covariate (75.47%, 0.6 triggers), UNSW Pure Unseen (93.88%, p = 0.0183), and CICIDS2017 (51.56%, 0.8 triggers). Supervised Oracle_ADWIN misses UNSW Pure Unseen entirely (0.0 triggers, −1.47 pp, p = 0.0006), while Periodic_K4 wastes 1,200 stationary labels and degrades stationary F1 (−0.52 pp, p = 0.0033). Hybrid_LF is the sole label-free detector covering all five regimes at 0.0% stationary FAR, though MMD_Only edges Hybrid_LF non-significantly on CICIDS2017 (57.61% vs. 56.00%, p = 0.240)."
    )
    doc.add_para(
        "**Ablation 2 — Unconfounded component isolation and negative GA pruning finding (Table 6, Figure 7):** Isolating class-balanced replay (Full vs. No_Replay_KeepProx across 5 seeds) confirms meaningful gains under covariate shift (+1.27 pp, 5/5 wins, p = 0.0258) and recurring drift (+1.65 pp, 5/5 wins, p = 0.0623; reducing recurring forgetting from 0.70% to 0.43%), with no benefit on one-way UNSW Official shift (−0.15 pp, NS). Removing proximal L2 anchoring (KeepReplay_NoProx) alters Macro-F1 by less than 0.1 pp (−0.02 to +0.09 pp, all p ≥ 0.17), demonstrating negligible marginal effect once replay is present. Uncertainty-stratified querying provides at most a small, non-significant edge (0.00 to +0.54 pp, p ≥ 0.055) over uniform random querying at B = 300 while lowering recurring forgetting (0.43% vs. 1.15%). Zero-label high-confidence pseudo-labeling (τ = 0.90) loses on 5/5 seeds across all three ablated scenarios and collapses under covariate shift (69.79 ± 24.36%) due to confirmation bias. Sensitivity across label budgets shows monotonic gains from B = 100 (86.76–88.42%) to B = 300 (88.87–90.06%) and diminishing returns at B = 600 (+0.91 pp on UNSW Official, p = 0.0208; +0.14–0.30 pp NS elsewhere). Finally, across all 8 scenarios and 10 seeds (Figure 7b), static GA wrapper feature pruning (Static DL-IID + GA, retaining 9 features on UNSW Full, 8 on UNSW Known, and 30 on CICIDS2017) underperforms full-feature Static DL-IID everywhere (−0.16 to −13.74 pp), proving that offline pruning strips redundant features needed to buffer covariate shift."
    )
    doc.add_para(
        "**Ablation 3 — Controlled 100-flow XAI audit (Table 7, Figure 8):** Evaluating Static and Adapted INT8 models on identical 100-flow post-drift panels and identical ref_cal[:1000] backgrounds across 3 seeds demonstrates strong within-explainer stability after adaptation for both LIME (Spearman ρ = 0.963 on UNSW Official, 0.953 on UNSW Sudden; centered Pearson r = 0.991–0.992) and KernelSHAP (ρ = 0.936 and 0.910; r = 0.961–0.989), anchored consistently on TTL and state-tracking flow features (dttl, sttl, ct_state_ttl, swin, is_sm_ips_ports). Top-5 deletion faithfulness improves after adaptation for both explainers (LIME: 0.127 → 0.215 on Official, 0.198 → 0.291 on Sudden; KernelSHAP: 0.227 → 0.246 and 0.212 → 0.299). However, cross-explainer rank agreement between LIME and KernelSHAP on the exact same adapted model and flows is weak-to-moderate (Spearman ρ = 0.412 on Official, 0.384 on Sudden; Top-10 Jaccard = 0.470–0.508), and explaining 100 flows requires 6.5–11.6 s (LIME) or 19.1–23.4 s (KernelSHAP)—confirming post-hoc XAI belongs strictly offline."
    )

    # =========================================================================
    # 4. DISCUSSION
    # =========================================================================
    doc.add_h1("4. Discussion")
    doc.add_para(
        "Our multi-seed, zero-leakage empirical audit reframes how drift-resilient lightweight NIDS should be designed and evaluated. Whereas prior lightweight IDS work focused primarily on compressing static neural architectures [1–3,10] or proposing standalone adaptive neural pipelines without adaptive tree baselines [24–26,32–35], our results demonstrate that decoupling label-free drift monitoring and class-balanced replay from the classifier backbone unlocks major gains across both neural and tree families while exposing clear, quantifiable trade-offs."
    )
    doc.add_para(
        "Four actionable deployment guidelines follow directly from our evidence. First, practitioners should select the classifier backbone along the Pareto frontier according to hardware and annotation constraints: when memory is tightly capped below 160 KB or discrete-shift labeling budgets are minimal (300 labels), A-DL-IID (132.7–150.7 KB) provides substantial recovery over static neural baselines, avoids ADWIN's blind spot on pure unseen attacks, and swaps models atomically in 6.62 ms; when 170–410 KB is available and heterogeneous tabular shifts dominate, plugging XGBoost or LightGBM into our exact same framework yields +2.9 to +8.7 pp higher Macro-F1 without requiring neural embedding extraction. Second, static wrapper GA feature pruning should be avoided in non-stationary deployments: saving 16–24 KB cost up to 13.74 pp of Macro-F1 under sudden shift. Third, engineering effort should prioritize class-balanced replay and calibrated hybrid triggers rather than complex parameter regularization (proximal λ = 10^-3^ was statistically negligible) or unsafe zero-label self-training. Fourth, both windowed KS monitoring (74.4 ms plus thread contention) and post-hoc XAI (6.5–23.4 s per 100 flows) must execute asynchronously off the inline packet-forwarding path, and SOC analysts should treat LIME and KernelSHAP rankings as complementary local diagnostics rather than interchangeable ground truth."
    )
    doc.add_para(
        "**Limitations and threats to validity:** Six explicit scope boundaries govern interpretation of these results. (1) *Enterprise vs. native IoT telemetry:* UNSW-NB15 and CICIDS2017 are enterprise/mixed tabular flow benchmarks rather than native IoT protocol captures (e.g., MQTT, CoAP, Modbus in TON_IoT or Edge-IIoTset); validation on native IoT datasets remains future work. (2) *Hardware generalization:* Latency profiles were collected on an Apple M1 Pro ARM64 CPU rather than physical low-power gateways (e.g., Raspberry Pi or Jetson Nano), where absolute millisecond costs will scale higher. (3) *Binary versus multi-class minority tracking:* Our frozen v2 protocol evaluates binary detection, where rare/distinct classes already expose elevated FNR (52.2–55.0% on Thursday WebAttacks; 74.4–100% on Friday PortScan); multi-class 10-family tracking under five-way disjoint splits warrants dedicated study. (4) *Immediate oracle labeling:* Upon alarm, queried B = 300 labels are assumed accurate and available prior to the next window; robustness under delayed or noisy SOC labels requires further evaluation. (5) *Adversarial drift evasion:* Stationary-calibrated thresholds address natural and benign/malicious distribution shifts, not adaptive adversaries intentionally throttling shift velocity below detection bounds. (6) *Dataset artifacts and GA mask reuse:* Although 100/100 runtime certificates guarantee zero record-level split or window duplication, public CSVs retain inherent identical feature rows [39,41], and GA feature masks for the Static DL-IID + GA baseline were selected on seed 42 and reused across seeds 100–909 (which cannot inflate any proposed method because GA pruning consistently underperformed full-feature baselines)."
    )

    # =========================================================================
    # 5. CONCLUSION
    # =========================================================================
    doc.add_h1("5. Conclusion")
    doc.add_para(
        "We presented a model-agnostic, label-free hybrid drift-monitoring and selective-adaptation framework for lightweight network intrusion detection and evaluated it rigorously across 1,287 programmatically verified zero-leakage runs on UNSW-NB15 and CICIDS2017. Rather than claiming universal dominance for a single architecture, our findings establish a transparent size–labels–accuracy Pareto frontier: the stationary-calibrated hybrid monitor and class-balanced replay loop eliminate single-detector blind spots at 0.0% stationary false alarms across both quantized neural (A-DL-IID, 132.7–150.7 KB, 6.62 ms atomic swap) and gradient-boosted tree (Adaptive XGBoost, 170.8–250.8 KB; Adaptive LightGBM, 379.3–408.4 KB) backbones. Unconfounded ablations further contribute clear negative engineering lessons regarding static GA feature pruning, zero-label pseudo-labeling, redundant proximal L2 regularization, CPU thread contention during inline monitoring, and LIME-versus-KernelSHAP rank disagreement. Extending this leakage-free harness to native IoT protocol benchmarks, physical low-power ARM gateway hardware, multi-class minority-attack tracking, and delayed or noisy SOC feedback represents the primary direction for future work."
    )

    # =========================================================================
    # MANDATORY ELSEVIER DECLARATIONS
    # =========================================================================
    doc.add_h1("CRediT authorship contribution statement")
    doc.add_para(
        "**[Author 1 Full Name]:** Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing – original draft, Visualization. **[Author 2 Full Name]:** Supervision, Methodology, Validation, Writing – review & editing. **[Author 3 Full Name]:** Resources, Writing – review & editing. *(Edit to include only contributions actually performed.)*"
    )

    doc.add_h1("Funding")
    doc.add_para(
        "This research received no specific grant from any funding agency in the public, commercial, or not-for-profit sectors. *(Replace with grant source and number if funded.)*"
    )

    doc.add_h1("Declaration of competing interest")
    doc.add_para(
        "The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper."
    )

    doc.add_h1("Data availability")
    doc.add_para(
        "Both benchmark datasets are publicly available: UNSW-NB15 (https://research.unsw.edu.au/projects/unsw-nb15-dataset) and CICIDS2017 (https://www.unb.ca/cic/datasets/ids-2017.html). All source code, five-way zero-leakage split scripts, frozen v2 experiment manifests (1,287 runs), statistical test matrices, publication table/figure generators, and four executable Google Colab / VS Code notebooks are openly available at https://github.com/aravindjey/A-DL-IID."
    )

    doc.add_h1("Ethics statement")
    doc.add_para(
        "This study uses exclusively public, anonymized network-traffic benchmark datasets (UNSW-NB15 and CICIDS2017) containing no human-subject, clinical, or personally identifiable records. Accordingly, institutional review board (IRB) approval and informed consent were not required."
    )

    doc.add_h1("Acknowledgements")
    doc.add_para(
        "[Optional: Acknowledge colleagues, technical staff, or computational resources that supported this work without meeting authorship criteria.]"
    )

    # =========================================================================
    # REFERENCES (ALL 50 VERIFIED)
    # =========================================================================
    doc.add_h1("References", page_break_before=True)
    for ref in _load_references_from_manuscript():
        doc.add_reference(ref)

    # =========================================================================
    # TABLES (ALL 8 EDITABLE TABLES FROM FROZEN v2)
    # =========================================================================
    doc.add_h1("Tables", page_break_before=True)

    h1, r1 = _load_csv("table01_dataset_and_splits.csv")
    doc.add_table(
        "Table 1. Strictly disjoint five-way data partitions and runtime zero-leakage stream verification across 10 seeds (100/100 certificates PASS).",
        h1,
        r1,
        footnote="All preprocessors are fitted strictly on train; global 64-bit sample_ids verify zero cross-split overlap and zero inter-window duplicates.",
        font_half_pt=15,
    )

    h2, r2 = _load_csv("table02_comparative_macro_f1.csv")
    doc.add_table(
        "Table 2. Post-drift Macro-F1 (%) across 12 models and 8 evaluation scenarios (10 random seeds, Mean ± SD).",
        h2,
        r2,
        footnote="Bold interpretation in text: Adaptive LightGBM and Adaptive XGBoost lead on heterogeneous multi-day/official shifts; A-DL-IID leads or ties on unseen-attack regimes at 132.7–150.7 KB.",
        font_half_pt=14,
    )

    h3, r3 = _load_csv("table03_tradeoffs_size_labels_latency.csv")
    doc.add_table(
        "Table 3. Model size, annotation budget, stationary stability, adaptation time, and predictive performance trade-offs (10 seeds).",
        h3,
        r3,
        footnote="Mean Non-Stat F1 averages across the 7 non-stationary scenarios; Mean Natural F1 averages CICIDS2017 Natural and UNSW Official.",
        font_half_pt=15,
    )

    h4, r4 = _load_csv("table04_statistical_tests_summary.csv")
    doc.add_table(
        "Table 4. Selected paired statistical hypothesis tests (A-DL-IID vs. baselines, n = 10 seeds; full 88-test matrix archived in statistical_tests_v2.csv).",
        h4,
        r4,
        footnote="W/T/L = Wins/Ties/Losses across 10 seeds. Exact Wilcoxon is the primary valid test whenever Shapiro–Wilk rejects normality (p < 0.05).",
        font_half_pt=14,
    )

    h5, r5 = _load_csv("table05_ablation1_detectors.csv")
    doc.add_table(
        "Table 5. Ablation 1: Multi-seed drift detector complementarity — post-drift Macro-F1 (%) and mean adaptations in parentheses (5 seeds, 200 runs).",
        h5,
        r5,
        footnote="Every single-statistic label-free detector exhibits at least one critical blind spot, whereas Hybrid_LF covers all five regimes at 0.0% stationary FAR.",
        font_half_pt=15,
    )

    h6, r6 = _load_csv("table06_ablation2_components.csv")
    doc.add_table(
        "Table 6. Ablation 2: Unconfounded component isolation of replay, proximal regularization, query strategy, pseudo-labeling, and annotation budget (5 seeds, 120 runs).",
        h6,
        r6,
        footnote="Pure replay improves covariate (+1.27 pp, p = 0.0258) and recurring (+1.65 pp, 5/5 wins) stability; proximal λ = 10^-3^ changes Macro-F1 by <0.1 pp (all NS); zero-label pseudo-labeling collapses on 5/5 seeds.",
        font_half_pt=14,
    )

    h7, r7 = _load_csv("table07_ablation3_xai.csv")
    doc.add_table(
        "Table 7. Ablation 3: Controlled 100-flow XAI stability, cross-explainer LIME-vs-KernelSHAP agreement, and Top-5 deletion faithfulness (3 seeds, identical post-drift flows and background).",
        h7,
        r7,
        footnote="Within-explainer stability remains high (ρ = 0.910–0.963) and deletion faithfulness strengthens after adaptation, whereas LIME and KernelSHAP show low mutual rank agreement (ρ = 0.384–0.412).",
        font_half_pt=14,
    )

    h8, r8 = _load_csv("table08_latency_breakdown.csv")
    doc.add_table(
        "Table 8. Isolated nine-component latency profile on Apple M1 Pro ARM64 CPU (PyTorch 2.5.1 qnnpack INT8 backend; 20 warm-up runs).",
        h8,
        r8,
        footnote="The gap between the isolated component sum (122.14 ms) and sequential end-to-end window latency (231.71 ms) exposes ≈109.6 ms of PyTorch/SciPy CPU thread-pool contention.",
        font_half_pt=15,
    )

    # =========================================================================
    # FIGURES / FIGURE CAPTIONS (ALL 9 HIGH-DPI FIGURES)
    # =========================================================================
    doc.add_h1("Figures and figure captions" if embed_figures else "Figure captions", page_break_before=True)
    captions = [
        ("fig01_framework_architecture.png", "Figure 1.", "Architecture of the model-agnostic label-free drift-monitoring and selective-adaptation framework (file: final_figures/fig01_framework_architecture.png). The inline path executes test-first inference and stationary-calibrated monitoring with zero labels; the alarm-gated path updates any pluggable lightweight backbone (INT8 DNN-BiLSTM, XGBoost, or LightGBM) via bounded querying (B = 300) and class-balanced experience replay; post-hoc XAI runs strictly offline."),
        ("fig02_comparative_macro_f1_ci.png", "Figure 2.", "Post-drift Macro-F1 (%) with 95% confidence intervals across all 12 models and 8 evaluation scenarios (n = 10 seeds; file: final_figures/fig02_comparative_macro_f1_ci.png). Asterisks denote backbones driven by the proposed label-free hybrid monitoring and selective replay framework."),
        ("fig03_pareto_size_labels_f1.png", "Figure 3.", "Three-way Pareto frontier across all 12 models (file: final_figures/fig03_pareto_size_labels_f1.png): (a) serialized model footprint (KB, log scale) versus mean non-stationary Macro-F1 across 7 drift scenarios; (b) mean annotation budget versus mean Macro-F1 across the two natural shifts (CICIDS2017 Natural and UNSW Official)."),
        ("fig04_stream_trajectories_natural.png", "Figure 4.", "Seed-42 prequential Macro-F1 trajectories on natural capture and temporal shifts (file: final_figures/fig04_stream_trajectories_natural.png): (a) UNSW_natural_official_shift and (b) CICIDS2017_natural_multiday, isolating Thursday WebAttacks minority FNR and Friday PortScan divergence between neural and GBDT backbones."),
        ("fig05_unseen_deconfounded_and_gradual.png", "Figure 5.", "Controlled diagnostic shift regimes (file: final_figures/fig05_unseen_deconfounded_and_gradual.png): (a) de-confounded UNSW_pure_unseen_attacks (cov = 0.0) versus compound UNSW_unseen_plus_covariate (cov = 0.55; 10-seed means with 95% CIs); (b) fixed UNSW_gradual_covariate confirming zero pre-drift triggers before w = 6 and smooth tracking across the raised-cosine ramp."),
        ("fig06_detector_complementarity_heatmap.png", "Figure 6.", "Ablation 1 heatmap (5 seeds; file: final_figures/fig06_detector_complementarity_heatmap.png) illustrating cross-scenario drift-detector complementarity: every single-statistic detector suffers at least one major blind spot, whereas Hybrid_LF covers all five regimes with 0.0% stationary false alarms."),
        ("fig07_ablation_components_and_ga.png", "Figure 7.", "Ablation 2 component isolation and negative feature-selection finding (file: final_figures/fig07_ablation_components_and_ga.png): (a) 5-seed isolation of class-balanced replay, proximal L2 anchoring, querying strategy, and zero-label pseudo-labeling; (b) 10-seed comparison proving static GA wrapper pruning degrades Macro-F1 across all 8 scenarios."),
        ("fig08_xai_stability_and_faithfulness.png", "Figure 8.", "Ablation 3 controlled 100-flow XAI audit across 3 seeds (file: final_figures/fig08_xai_stability_and_faithfulness.png): (a) high within-explainer stability after adaptation contrasted with weak-to-moderate cross-explainer LIME-vs-KernelSHAP rank agreement; (b) Top-5 deletion faithfulness improvements after adaptation for both explainers."),
        ("fig09_latency_breakdown.png", "Figure 9.", "Isolated nine-component latency breakdown on Apple M1 Pro ARM64 (file: final_figures/fig09_latency_breakdown.png): (a) per-window processing (231.71 ms end-to-end, dominated by SciPy KS and thread contention); (b) single-flow INT8 inference (0.40 ms) versus shadow fine-tuning (281.91 ms) and atomic INT8 model swap (6.62 ms)."),
    ]
    for fig_file, fig_lbl, fig_body in captions:
        if embed_figures:
            doc.add_figure_image(FIGS_DIR / fig_file, fig_lbl)
        doc.add_para(f"**{fig_lbl}** {fig_body}", space_after=140 if embed_figures else 100)

    # =========================================================================
    # HIGHLIGHTS (ELSEVIER: 3-5 BULLETS, EACH <= 85 CHARACTERS)
    # =========================================================================
    doc.add_h1("Highlights", page_break_before=True)
    highlights = [
        "Model-agnostic label-free drift monitor and selective replay for lightweight NIDS.",
        "Verified across 1,287 prequential runs with 100/100 zero-leakage certificates.",
        "Maps size–labels–accuracy Pareto frontier across INT8 DNN-BiLSTM, XGB, and LGB.",
        "Hybrid monitoring removes single-detector blind spots at 0.0% stationary FAR.",
        "Exposes GA pruning harm, pseudo-label collapse, and LIME-vs-SHAP disagreement.",
    ]
    for h in highlights:
        assert len(h) <= 85, f"Elsevier highlight exceeds 85 chars ({len(h)}): {h}"
        doc.add_bullet(h, prefix="• ")

    if embed_figures:
        doc.write(DOCX_FIGS_OUT, md_path=None)
        print(f"WROTE {DOCX_FIGS_OUT} ({DOCX_FIGS_OUT.stat().st_size / 1024:.1f} KB, {len(doc.images)} embedded PNGs)")
    else:
        doc.write(DOCX_OUT, md_path=MD_OUT)
        print(f"WROTE {DOCX_OUT} ({DOCX_OUT.stat().st_size / 1024:.1f} KB)")
        print(f"WROTE {MD_OUT} ({MD_OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_manuscript(embed_figures=False)
    build_manuscript(embed_figures=True)
