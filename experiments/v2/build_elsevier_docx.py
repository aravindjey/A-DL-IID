"""Generate publication-grade Microsoft Word (.docx) and Markdown (.md) manuscripts
formatted strictly to the Elsevier journal template, written in natural, human
scholarly prose and populated exclusively from verified experimental outputs.

Includes:
  - Running page header and automatic Word page numbers (suppressed on page 1)
  - Formal Algorithm 1 box (end-to-end prequential workflow)
  - 11 numbered display equations formatted in journal-style right-numbered blocks
  - 13 editable native Word tables (Literature Comparison, Abbreviations & Notation,
    DNN-BiLSTM Architecture, Hyperparameters, Disjoint Splits, 12-Model Macro-F1,
    Multi-Metric Accuracy/Recall/FPR/FNR, Pareto Trade-Offs, Paired Statistics,
    Ablations 1-3, and Isolated 9-Component Latency)
  - All 50 verified references, 9 high-DPI figure captions (and native 300-DPI
    embedded figures in the review edition), and 5 Elsevier-compliant Highlights

Outputs:
  - research/publication/A_DL_IID_Elsevier_Manuscript.docx
  - research/publication/A_DL_IID_Elsevier_Manuscript_WITH_FIGURES.docx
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
SUMMARY_CSV = ROOT / "results/v2_corrected/corrected_results_summary.csv"

DOCX_OUT = PUB_DIR / "A_DL_IID_Elsevier_Manuscript.docx"
DOCX_FIGS_OUT = PUB_DIR / "A_DL_IID_Elsevier_Manuscript_WITH_FIGURES.docx"
MD_OUT = PUB_DIR / "A_DL_IID_Elsevier_Manuscript.md"


# ---------------------------------------------------------------------------
# Standards-compliant OOXML (.docx) components (headers, footers, styles, media)
# ---------------------------------------------------------------------------

CONTENT_TYPES_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
  <Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/>
  <Override PartName="/word/header1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.header+xml"/>
  <Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>
</Types>
"""

RELS_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>
"""

SETTINGS_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:settings xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:defaultTabStop w:val="720"/>
  <w:characterSpacingControl w:val="doNotCompress"/>
</w:settings>
"""

HEADER1_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:p>
    <w:pPr>
      <w:jc w:val="right"/>
      <w:pBdr><w:bottom w:val="single" w:sz="4" w:space="4" w:color="C8D2DC"/></w:pBdr>
      <w:spacing w:after="60"/>
    </w:pPr>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>
        <w:i/>
        <w:sz w:val="18"/>
        <w:szCs w:val="18"/>
        <w:color w:val="5A6673"/>
      </w:rPr>
      <w:t>Model-Agnostic Drift Detection and Selective Adaptation for Lightweight NIDS</w:t>
    </w:r>
  </w:p>
</w:hdr>
"""

FOOTER1_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:p>
    <w:pPr>
      <w:jc w:val="center"/>
      <w:spacing w:before="60" w:after="0"/>
    </w:pPr>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>
        <w:sz w:val="19"/>
        <w:szCs w:val="19"/>
        <w:color w:val="4A5568"/>
      </w:rPr>
      <w:fldChar w:fldCharType="begin"/>
    </w:r>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>
        <w:sz w:val="19"/>
        <w:szCs w:val="19"/>
        <w:color w:val="4A5568"/>
      </w:rPr>
      <w:instrText xml:space="preserve"> PAGE </w:instrText>
    </w:r>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>
        <w:sz w:val="19"/>
        <w:szCs w:val="19"/>
        <w:color w:val="4A5568"/>
      </w:rPr>
      <w:fldChar w:fldCharType="separate"/>
    </w:r>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>
        <w:sz w:val="19"/>
        <w:szCs w:val="19"/>
        <w:color w:val="4A5568"/>
      </w:rPr>
      <w:t>1</w:t>
    </w:r>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>
        <w:sz w:val="19"/>
        <w:szCs w:val="19"/>
        <w:color w:val="4A5568"/>
      </w:rPr>
      <w:fldChar w:fldCharType="end"/>
    </w:r>
  </w:p>
</w:ftr>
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
      <w:jc w:val="center"/>
      <w:spacing w:before="0" w:after="160" w:line="280" w:lineRule="auto"/>
    </w:pPr>
    <w:rPr>
      <w:b/>
      <w:sz w:val="32"/>
      <w:szCs w:val="32"/>
      <w:color w:val="0F243E"/>
    </w:rPr>
  </w:style>

  <w:style w:type="paragraph" w:styleId="Heading1">
    <w:name w:val="heading 1"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr>
      <w:keepNext/>
      <w:jc w:val="left"/>
      <w:spacing w:before="280" w:after="100" w:line="260" w:lineRule="auto"/>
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
      <w:spacing w:before="200" w:after="75" w:line="240" w:lineRule="auto"/>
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
      <w:spacing w:after="75" w:line="248" w:lineRule="auto"/>
    </w:pPr>
    <w:rPr>
      <w:sz w:val="19"/>
      <w:szCs w:val="19"/>
    </w:rPr>
  </w:style>
</w:styles>
"""


def _runs_from_inline(
    text: str,
    base_sz: int | None = None,
    base_bold: bool = False,
    base_italic: bool = False,
    color: str | None = None,
) -> str:
    """Convert lightweight inline markup (**bold**, *italic*, ^sup^, ~sub~) to OOXML runs."""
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
        self.images: list[tuple[str, str, bytes]] = []

    def _to_md(self, text: str) -> str:
        t = re.sub(r"\^([^^]+)\^", r"<sup>\1</sup>", text)
        t = re.sub(r"~([^~]+)~", r"<sub>\1</sub>", t)
        return t

    def add_title(self, text: str) -> None:
        self.blocks.append(
            f'<w:p><w:pPr><w:pStyle w:val="Title"/></w:pPr>'
            f'{_runs_from_inline(text, base_sz=32, base_bold=True, color="0F243E")}</w:p>'
        )
        self.md_lines.append(f"# {self._to_md(text)}\n")

    def add_meta_line(self, text: str, bold: bool = False, italic: bool = False, space_after: int = 55) -> None:
        self.blocks.append(
            f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:after="{space_after}" w:line="250" w:lineRule="auto"/></w:pPr>'
            f'{_runs_from_inline(text, base_sz=21, base_bold=bold, base_italic=italic, color="2D3748")}</w:p>'
        )
        self.md_lines.append(f"{self._to_md(text)}  ")

    def add_rule(self) -> None:
        self.blocks.append(
            '<w:p><w:pPr><w:pBdr><w:bottom w:val="single" w:sz="6" w:space="1" w:color="CBD5E0"/></w:pBdr>'
            '<w:spacing w:before="60" w:after="160"/></w:pPr></w:p>'
        )
        self.md_lines.append("\n---\n")

    def add_h1(self, text: str, page_break_before: bool = False) -> None:
        pb = "<w:pageBreakBefore/>" if page_break_before else ""
        self.blocks.append(
            f'<w:p><w:pPr><w:pStyle w:val="Heading1"/>{pb}</w:pPr>'
            f'{_runs_from_inline(text, base_sz=26, base_bold=True, color="112B4A")}</w:p>'
        )
        self.md_lines.append(f"\n## {self._to_md(text)}\n")

    def add_h2(self, text: str) -> None:
        self.blocks.append(
            f'<w:p><w:pPr><w:pStyle w:val="Heading2"/></w:pPr>'
            f'{_runs_from_inline(text, base_sz=23, base_bold=True, color="1A3C63")}</w:p>'
        )
        self.md_lines.append(f"\n### {self._to_md(text)}\n")

    def add_para(self, text: str, jc: str = "both", space_after: int = 120) -> None:
        self.blocks.append(
            f'<w:p><w:pPr><w:jc w:val="{jc}"/><w:spacing w:after="{space_after}" w:line="276" w:lineRule="auto"/></w:pPr>'
            f'{_runs_from_inline(text)}</w:p>'
        )
        self.md_lines.append(f"{self._to_md(text)}\n")

    def add_bullet(self, text: str, prefix: str = "• ") -> None:
        self.blocks.append(
            '<w:p><w:pPr><w:jc w:val="both"/><w:ind w:left="420" w:hanging="240"/>'
            '<w:spacing w:after="80" w:line="264" w:lineRule="auto"/></w:pPr>'
            f'<w:r><w:rPr><w:b/></w:rPr><w:t xml:space="preserve">{escape(prefix)}</w:t></w:r>'
            f'{_runs_from_inline(text)}</w:p>'
        )
        self.md_lines.append(f"- {self._to_md(text)}")

    def add_equation(self, eq_text: str, eq_num: str) -> None:
        """Journal-style display equation using a borderless 2-cell table (centered formula, right-aligned number)."""
        tbl = (
            "<w:tbl><w:tblPr>"
            '<w:tblW w:w="9360" w:type="dxa"/>'
            "<w:tblBorders>"
            '<w:top w:val="none"/><w:bottom w:val="none"/><w:left w:val="none"/>'
            '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
            "</w:tblBorders>"
            '<w:tblCellMar><w:top w:w="40" w:type="dxa"/><w:bottom w:w="40" w:type="dxa"/>'
            '<w:left w:w="40" w:type="dxa"/><w:right w:w="40" w:type="dxa"/></w:tblCellMar>'
            "</w:tblPr>"
            '<w:tblGrid><w:gridCol w:w="8460"/><w:gridCol w:w="900"/></w:tblGrid>'
            "<w:tr><w:trPr><w:cantSplit/></w:trPr>"
            '<w:tc><w:tcPr><w:tcW w:w="8460" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
            '<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:after="0" w:line="250" w:lineRule="auto"/></w:pPr>'
            f'{_runs_from_inline(eq_text, base_sz=21, color="111111")}</w:p></w:tc>'
            '<w:tc><w:tcPr><w:tcW w:w="900" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
            '<w:p><w:pPr><w:jc w:val="right"/><w:spacing w:after="0" w:line="250" w:lineRule="auto"/></w:pPr>'
            f'<w:r><w:rPr><w:sz w:val="20"/><w:color w:val="333333"/></w:rPr><w:t>({escape(eq_num)})</w:t></w:r>'
            "</w:p></w:tc>"
            "</w:tr></w:tbl>"
            '<w:p><w:pPr><w:spacing w:after="60"/></w:pPr></w:p>'
        )
        self.blocks.append(tbl)
        self.md_lines.append(f"> {self._to_md(eq_text)}   ({eq_num})\n")

    def add_algorithm(self, title: str, io_lines: list[tuple[str, str]], steps: list[tuple[int, str]]) -> None:
        """Journal-style Algorithm box with crisp top/bottom navy rules and numbered pseudocode lines."""
        rows_xml: list[str] = []
        # Header title row
        rows_xml.append(
            "<w:tr><w:trPr><w:cantSplit/></w:trPr><w:tc>"
            '<w:tcPr><w:tcW w:w="9360" w:type="dxa"/>'
            '<w:shd w:val="clear" w:color="auto" w:fill="EAF0F7"/>'
            '<w:tcBorders><w:top w:val="single" w:sz="10" w:space="0" w:color="112B4A"/>'
            '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="112B4A"/></w:tcBorders></w:tcPr>'
            '<w:p><w:pPr><w:jc w:val="left"/><w:spacing w:before="40" w:after="40" w:line="240" w:lineRule="auto"/></w:pPr>'
            f'{_runs_from_inline(title, base_sz=20, base_bold=True, color="112B4A")}</w:p></w:tc></w:tr>'
        )
        # Body row containing inputs/outputs and numbered steps
        body_paras: list[str] = []
        for lbl, desc in io_lines:
            body_paras.append(
                '<w:p><w:pPr><w:jc w:val="left"/><w:spacing w:after="40" w:line="232" w:lineRule="auto"/></w:pPr>'
                f'{_runs_from_inline(f"**{lbl}:** {desc}", base_sz=19)}</w:p>'
            )
        for idx, (indent, step_txt) in enumerate(steps, 1):
            left_twips = 360 + indent * 260
            body_paras.append(
                f'<w:p><w:pPr><w:jc w:val="left"/><w:ind w:left="{left_twips}" w:hanging="300"/>'
                '<w:spacing w:after="36" w:line="230" w:lineRule="auto"/></w:pPr>'
                f'<w:r><w:rPr><w:sz w:val="18"/><w:color w:val="5A6673"/></w:rPr><w:t xml:space="preserve">{idx:2d}:  </w:t></w:r>'
                f'{_runs_from_inline(step_txt, base_sz=19)}</w:p>'
            )
        rows_xml.append(
            "<w:tr><w:tc>"
            '<w:tcPr><w:tcW w:w="9360" w:type="dxa"/>'
            '<w:shd w:val="clear" w:color="auto" w:fill="FAFBFD"/>'
            '<w:tcBorders><w:bottom w:val="single" w:sz="10" w:space="0" w:color="112B4A"/></w:tcBorders></w:tcPr>'
            f"{''.join(body_paras)}</w:tc></w:tr>"
        )

        tbl = (
            "<w:tbl><w:tblPr>"
            '<w:tblW w:w="9360" w:type="dxa"/>'
            "<w:tblBorders>"
            '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/><w:insideH w:val="none"/>'
            "</w:tblBorders>"
            '<w:tblCellMar><w:top w:w="80" w:type="dxa"/><w:bottom w:w="80" w:type="dxa"/>'
            '<w:left w:w="120" w:type="dxa"/><w:right w:w="120" w:type="dxa"/></w:tblCellMar>'
            "</w:tblPr>"
            '<w:tblGrid><w:gridCol w:w="9360"/></w:tblGrid>'
            f"{''.join(rows_xml)}</w:tbl>"
            '<w:p><w:pPr><w:spacing w:after="120"/></w:pPr></w:p>'
        )
        self.blocks.append(tbl)

        self.md_lines.append(f"\n**{self._to_md(title)}**")
        for lbl, desc in io_lines:
            self.md_lines.append(f"- **{lbl}:** {self._to_md(desc)}")
        for idx, (indent, step_txt) in enumerate(steps, 1):
            self.md_lines.append(f"  {idx}. {'  ' * indent}{self._to_md(step_txt)}")
        self.md_lines.append("")

    def add_reference(self, ref_text: str) -> None:
        self.blocks.append(
            f'<w:p><w:pPr><w:pStyle w:val="Reference"/></w:pPr>{_runs_from_inline(ref_text, base_sz=19)}</w:p>'
        )
        self.md_lines.append(f"{self._to_md(ref_text)}\n")

    def add_table(
        self,
        caption: str,
        headers: list[str],
        rows: list[list[str]],
        footnote: str | None = None,
        font_half_pt: int = 16,
        col_fracs: list[float] | None = None,
        left_align_cols: set[int] | None = None,
    ) -> None:
        self.blocks.append(
            f'<w:p><w:pPr><w:pStyle w:val="TableCaption"/></w:pPr>'
            f'{_runs_from_inline(caption, base_sz=20, base_bold=True, color="112B4A")}</w:p>'
        )
        self.md_lines.append(f"\n**{self._to_md(caption)}**\n")
        self.md_lines.append("| " + " | ".join(self._to_md(h) for h in headers) + " |")
        self.md_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for r in rows:
            self.md_lines.append("| " + " | ".join(self._to_md(c) for c in r) + " |")
        if footnote:
            self.md_lines.append(f"\n*{self._to_md(footnote)}*\n")

        ncols = len(headers)
        if col_fracs and len(col_fracs) == ncols:
            col_widths = [int(9360 * f) for f in col_fracs]
            col_widths[-1] += 9360 - sum(col_widths)
        else:
            first_w = int(9360 * (0.24 if ncols >= 7 else 0.28))
            other_w = (9360 - first_w) // max(ncols - 1, 1)
            col_widths = [first_w] + [other_w] * (ncols - 1)
            col_widths[-1] += 9360 - sum(col_widths)

        left_cols = left_align_cols if left_align_cols is not None else {0}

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
            '<w:top w:w="58" w:type="dxa"/><w:bottom w:w="58" w:type="dxa"/>'
            '<w:left w:w="72" w:type="dxa"/><w:right w:w="72" w:type="dxa"/>'
            "</w:tblCellMar>"
            "</w:tblPr>"
        )
        grid = "<w:tblGrid>" + "".join(f'<w:gridCol w:w="{w}"/>' for w in col_widths) + "</w:tblGrid>"

        row_xmls: list[str] = []
        hdr_cells: list[str] = []
        for idx, h in enumerate(headers):
            jc = "left" if idx in left_cols else "center"
            hdr_cells.append(
                "<w:tc>"
                f'<w:tcPr><w:tcW w:w="{col_widths[idx]}" w:type="dxa"/>'
                '<w:shd w:val="clear" w:color="auto" w:fill="EAF0F7"/>'
                '<w:tcBorders><w:bottom w:val="single" w:sz="6" w:space="0" w:color="112B4A"/></w:tcBorders>'
                '<w:vAlign w:val="center"/></w:tcPr>'
                f'<w:p><w:pPr><w:jc w:val="{jc}"/><w:spacing w:after="0" w:line="216" w:lineRule="auto"/></w:pPr>'
                f'{_runs_from_inline(h, base_sz=font_half_pt, base_bold=True, color="112B4A")}</w:p>'
                "</w:tc>"
            )
        row_xmls.append("<w:tr><w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>" + "".join(hdr_cells) + "</w:tr>")

        for r_idx, row in enumerate(rows):
            bg = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
            cells: list[str] = []
            for idx, val in enumerate(row):
                jc = "left" if idx in left_cols else "center"
                cells.append(
                    "<w:tc>"
                    f'<w:tcPr><w:tcW w:w="{col_widths[idx]}" w:type="dxa"/>'
                    f'<w:shd w:val="clear" w:color="auto" w:fill="{bg}"/>'
                    '<w:vAlign w:val="center"/></w:tcPr>'
                    f'<w:p><w:pPr><w:jc w:val="{jc}"/><w:spacing w:after="0" w:line="212" w:lineRule="auto"/></w:pPr>'
                    f'{_runs_from_inline(val, base_sz=font_half_pt)}</w:p>'
                    "</w:tc>"
                )
            row_xmls.append("<w:tr><w:trPr><w:cantSplit/></w:trPr>" + "".join(cells) + "</w:tr>")

        self.blocks.append(f"<w:tbl>{tbl_pr}{grid}{''.join(row_xmls)}</w:tbl>")

        if footnote:
            self.blocks.append(
                '<w:p><w:pPr><w:jc w:val="left"/><w:spacing w:before="40" w:after="150" w:line="228" w:lineRule="auto"/></w:pPr>'
                f'{_runs_from_inline(footnote, base_sz=17, base_italic=True, color="444444")}</w:p>'
            )
        else:
            self.blocks.append('<w:p><w:pPr><w:spacing w:after="110"/></w:pPr></w:p>')

    def add_figure_image(self, img_path: Path, alt_name: str, max_width_in: float = 6.2, max_height_in: float = 7.0) -> None:
        data = img_path.read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG: {img_path}"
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
            '<wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            "<a:graphic>"
            '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            "<pic:pic>"
            f'<pic:nvPicPr><pic:cNvPr id="{idx}" name="{escape(media_name)}"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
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
            '<w:headerReference w:type="default" r:id="rId3"/>'
            '<w:footerReference w:type="default" r:id="rId4"/>'
            "<w:titlePg/>"
            '<w:pgSz w:w="12240" w:h="15840"/>'
            '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="680" w:footer="680" w:gutter="0"/>'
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
            '  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" Target="header1.xml"/>\n'
            '  <Relationship Id="rId4" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>\n'
            f"{img_rels}"
            "</Relationships>\n"
        )
        with zipfile.ZipFile(docx_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", CONTENT_TYPES_XML)
            zf.writestr("_rels/.rels", RELS_XML)
            zf.writestr("word/_rels/document.xml.rels", doc_rels_xml)
            zf.writestr("word/styles.xml", STYLES_XML)
            zf.writestr("word/settings.xml", SETTINGS_XML)
            zf.writestr("word/header1.xml", HEADER1_XML)
            zf.writestr("word/footer1.xml", FOOTER1_XML)
            zf.writestr("word/document.xml", doc_xml)
            for _, media_name, data in self.images:
                zf.writestr(f"word/media/{media_name}", data)

        if md_path is not None:
            md_path.write_text("\n".join(self.md_lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Helpers to load verified tables and references directly from repo artifacts
# ---------------------------------------------------------------------------

def _load_csv(name: str) -> tuple[list[str], list[list[str]]]:
    with open(TABLES_DIR / name, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    clean_hdr = [c.replace("+/-", "±").replace("--", "–").replace("->", "→") for c in rows[0]]
    clean_rows = [
        [c.replace("+/-", "±").replace("--", "–").replace("->", "→").replace("_", " ") for c in r]
        for r in rows[1:]
    ]
    return clean_hdr, clean_rows


def _build_multi_metric_rows() -> list[list[str]]:
    """Build exact 10-seed multi-metric table (Accuracy, Macro-F1, Recall, FPR, FNR) from summary CSV."""
    with open(SUMMARY_CSV, newline="", encoding="utf-8") as f:
        data = {(r["scenario"], r["model"]): r for r in csv.DictReader(f)}

    scen_labels = [
        ("UNSW_natural_official_shift", "UNSW Official"),
        ("CICIDS2017_natural_multiday", "CICIDS2017 Multi-Day"),
        ("UNSW_pure_unseen_attacks", "UNSW Pure Unseen"),
        ("UNSW_stationary", "UNSW Stationary"),
    ]
    model_labels = [
        ("A_DL_IID_Proposed", "A-DL-IID (Ours, INT8)"),
        ("Adaptive_XGBoost", "Adaptive XGBoost (Ours)"),
        ("Adaptive_LightGBM", "Adaptive LightGBM (Ours)"),
        ("Oracle_ADWIN_DL_IID", "Oracle ADWIN (DL-IID)"),
        ("Static_DL_IID_INT8", "Static DL-IID (INT8)"),
        ("Static_XGBoost", "Static XGBoost"),
    ]
    out: list[list[str]] = []
    for sk, sname in scen_labels:
        for mk, mname in model_labels:
            r = data[(sk, mk)]
            acc = float(r["post_acc_mean"]) * 100.0
            f1 = float(r["post_macro_f1_mean"]) * 100.0
            fpr = float(r["post_fpr_mean"]) * 100.0
            fnr = float(r["post_fnr_mean"]) * 100.0
            tpr = 100.0 - fnr
            out.append([sname, mname, f"{acc:.2f}", f"{f1:.2f}", f"{tpr:.2f}", f"{fpr:.2f}", f"{fnr:.2f}"])
    return out


def _load_references() -> list[str]:
    text = (PUB_DIR / "final_manuscript.md").read_text(encoding="utf-8")
    sec = text.split("## XI. References", 1)[1].strip()
    refs: list[str] = []
    for line in sec.splitlines():
        s = line.strip()
        if s.startswith("["):
            refs.append(s.replace("`", ""))
    assert len(refs) == 50, f"Expected 50 verified references, found {len(refs)}"
    return refs


FIGURE_SPECS: dict[int, tuple[str, str, str]] = {
    1: ("fig01_framework_architecture.png", "Figure 1.", "Architecture of the model-agnostic label-free drift-monitoring and selective-adaptation framework. The inline path executes test-first classification and stationary-calibrated monitoring with zero ground-truth labels; the alarm-gated path updates any pluggable lightweight backbone (INT8 DNN-BiLSTM, XGBoost, or LightGBM) via bounded querying (B = 300) and class-balanced experience replay; post-hoc XAI runs strictly offline."),
    2: ("fig02_comparative_macro_f1_ci.png", "Figure 2.", "Post-drift Macro-F1 (%) with 95% confidence intervals across all 12 models and 8 evaluation scenarios (n = 10 random seeds). Asterisks denote backbones driven by the proposed label-free hybrid monitor and selective replay framework."),
    3: ("fig03_pareto_size_labels_f1.png", "Figure 3.", "Three-way size–labels–accuracy Pareto frontier across all 12 models: (a) serialized model footprint (KB, log scale) versus mean non-stationary Macro-F1 across 7 drift scenarios; (b) mean annotation budget versus mean Macro-F1 across the two natural shifts (CICIDS2017 Multi-Day and UNSW Official Shift)."),
    4: ("fig04_stream_trajectories_natural.png", "Figure 4.", "Seed-42 prequential Macro-F1 trajectories on natural capture and temporal shifts: (a) UNSW Official Shift and (b) CICIDS2017 Natural Multi-Day, highlighting Thursday WebAttacks minority FNR and the Friday PortScan divergence between neural and GBDT backbones."),
    5: ("fig05_unseen_deconfounded_and_gradual.png", "Figure 5.", "Controlled diagnostic drift regimes: (a) de-confounded UNSW Pure Unseen Attacks (cov = 0.0) versus compound UNSW Unseen + Covariate (cov = 0.55; 10-seed means with 95% CIs); (b) UNSW Gradual Covariate confirming zero pre-drift alarms prior to w = 6 and smooth tracking across the raised-cosine ramp."),
    6: ("fig06_detector_complementarity_heatmap.png", "Figure 6.", "Ablation 1 heatmap (5 seeds) demonstrating cross-scenario drift-detector complementarity: every single-statistic unsupervised detector suffers at least one major blind spot, whereas Hybrid_LF covers all five regimes with 0.0% stationary false alarms."),
    7: ("fig07_ablation_components_and_ga.png", "Figure 7.", "Ablation 2 unconfounded component isolation and negative feature-selection finding: (a) 5-seed isolation of class-balanced replay, proximal L2 anchoring, query strategy, and zero-label pseudo-labeling; (b) 10-seed comparison proving static GA wrapper pruning degrades Macro-F1 across all 8 scenarios."),
    8: ("fig08_xai_stability_and_faithfulness.png", "Figure 8.", "Ablation 3 controlled 100-flow XAI audit across 3 seeds: (a) high within-explainer post-adaptation rank stability contrasted with weak-to-moderate cross-explainer LIME-versus-KernelSHAP agreement; (b) Top-5 deletion faithfulness gains after adaptation for both explainers."),
    9: ("fig09_latency_breakdown.png", "Figure 9.", "Isolated nine-component latency profile on Apple M1 Pro ARM64 CPU: (a) per-window processing (231.71 ms end-to-end, dominated by SciPy KS and CPU thread contention); (b) single-flow INT8 inference (0.40 ms) versus shadow fine-tuning (281.91 ms) and atomic INT8 model swap (6.62 ms)."),
}


def emit_figure(doc: DocxBuilder, num: int, embed: bool = True, ieee_caps: bool = False, max_width_in: float = 6.2) -> None:
    fig_file, fig_lbl, fig_body = FIGURE_SPECS[num]
    if ieee_caps:
        fig_lbl = fig_lbl.upper()
    if embed:
        doc.add_figure_image(FIGS_DIR / fig_file, fig_lbl, max_width_in=max_width_in)
    doc.add_para(f"**{fig_lbl}** {fig_body}", space_after=140 if embed else 100)


def emit_table(doc: DocxBuilder, num: int, ieee_caps: bool = False) -> None:
    def _cap(s: str) -> str:
        return re.sub(r"^Table (\d+)\.", r"TABLE \1.", s) if ieee_caps else s

    if num == 1:
        doc.add_table(
            _cap("Table 1. Comparative summary of representative lightweight, drift-adaptive, and explainable network intrusion detection studies."),
            ["Year [Ref.]", "Model / Framework", "Drift Detection", "Continual Adaptation", "Lightweight / Size", "XAI Audit", "Benchmarks"],
            [
                ["2018 [18]", "Kitsune (Autoencoders)", "None", "Online incremental", "Compact CPU", "No", "Custom IoT PCAP"],
                ["2022 [8]", "Realguard (DNN)", "None", "Static offline", "Gateway DNN", "No", "CICIDS2017"],
                ["2023 [2]", "Quantized DNN-BiLSTM", "None", "Static offline", "INT8 dynamic", "No", "IoT / Flow IDS"],
                ["2024 [4]", "CNN-BiLSTM", "None", "Static offline", "Lightweight NN", "No", "UNSW-NB15"],
                ["2024 [24]", "AOC-IDS (Contrastive AE)", "Reconstruction error", "Online contrastive", "Heavy neural", "No", "NSL-KDD, UNSW"],
                ["2024 [25]", "ReCDA (Rep. Align.)", "Latent shift", "Rep. alignment", "Neural only", "No", "CICIDS, UNSW"],
                ["2025 [1]", "DL-IID (DNN-BiLSTM+GA)", "None (Static)", "None", "INT8 (108–151 KB)", "Single-flow LIME", "RF, CICIDS, UNSW"],
                ["2025 [10]", "SHAP-Distilled Kronecker", "None", "Static offline", "Distilled NN", "SHAP pruning", "IoT / UNSW"],
                ["2026 [31]", "River Streaming IDS", "Supervised DDM/ADWIN", "Online trees", "MB-scale trees", "No", "CICIDS2017"],
                ["2026 [32]", "DRIFT-CL", "Drift-triggered", "Weighted replay", "Neural only", "No", "Evolving NIDS"],
                ["2026 [35]", "Feature-MMD Coreset", "Feature MMD", "Gradient coreset", "Neural only", "No", "NIDS streams"],
                [
                    "**Proposed**",
                    "**Model-Agnostic (A-DL-IID, Adap. XGB/LGB)**",
                    "**Label-free Hybrid (KS+PSI+MMD²+Ent)**",
                    "**Selective B=300 + Balanced Replay**",
                    "**132.7–408.4 KB Pareto frontier**",
                    "**100-flow LIME & SHAP audit**",
                    "**UNSW-NB15, CICIDS2017 (8 regimes)**",
                ],
            ],
            footnote="Unlike single-backbone or static lightweight systems, the proposed framework decouples label-free monitoring and replay adaptation from the classifier and audits both neural and GBDT backbones under strict zero-leakage splits.",
            font_half_pt=14,
            col_fracs=[0.10, 0.20, 0.15, 0.15, 0.14, 0.12, 0.14],
            left_align_cols={0, 1, 2, 3, 4, 5, 6},
        )
    elif num == 2:
        doc.add_table(
            _cap("Table 2. List of abbreviations and key mathematical notations used throughout this study."),
            ["Symbol / Acronym", "Definition", "Symbol / Acronym", "Definition"],
            [
                ["A-DL-IID", "Adaptive Lightweight DNN-BiLSTM (INT8)", "B", "Oracle label budget per drift alarm (300 flows)"],
                ["ADWIN", "Adaptive Windowing (supervised drift detector)", "D~KS~^(j)^", "Two-sample Kolmogorov–Smirnov distance on feature j"],
                ["BiLSTM", "Bidirectional Long Short-Term Memory", "g~z~", "Bias-corrected Hedges' paired effect size"],
                ["DL-IID", "Static Quantized DNN-BiLSTM baseline [1]", "H̄~w~", "Mean Shannon predictive entropy on window w"],
                ["FAR / FPR", "False Alarm Rate / False Positive Rate", "L~cd~", "Cooldown spacing parameter (L~cd~ = 1 window)"],
                ["FNR / TPR", "False Negative Rate / True Positive Rate (Recall)", "M", "Class-balanced experience replay reservoir (4,000)"],
                ["GA", "Genetic Algorithm (wrapper feature selection)", "MMD^2^~u~", "Unbiased RBF-kernel Maximum Mean Discrepancy"],
                ["GBDT", "Gradient-Boosted Decision Trees (XGB, LGB)", "P~w~", "Predicted class probabilities on window W~w~"],
                ["HAT", "Hoeffding Adaptive Tree (River streaming)", "r", "Replay-to-query batch mixing ratio (r = 1.5)"],
                ["INT8 / FP32", "8-bit Integer / 32-bit Floating-Point precision", "R~w~", "Reference calibration state at window w"],
                ["KS / PSI", "Kolmogorov–Smirnov / Population Stability Index", "S~w~", "Normalized max-fusion hybrid drift score"],
                ["LIME / SHAP", "Local Interpretable / Shapley Additive Explanations", "τ~m~", "Stationary-calibrated threshold for signal m"],
                ["NIDS / SOC", "Network Intrusion Detection / Security Ops Center", "λ", "Proximal L2 weight-anchoring coefficient (10^-3^)"],
                ["XAI", "Explainable Artificial Intelligence", "Δp~del,5~", "Top-5 feature deletion faithfulness drop"],
            ],
            font_half_pt=15,
            col_fracs=[0.16, 0.34, 0.16, 0.34],
            left_align_cols={0, 1, 2, 3},
        )
    elif num == 3:
        doc.add_table(
            _cap("Table 3. Layer-by-layer architecture of the compact DNN-BiLSTM backbone used in A-DL-IID (d = 42 for UNSW-NB15; d = 78 for CICIDS2017)."),
            ["Layer No.", "Layer Type", "Input Shape", "Output Shape", "Activation / Quantization"],
            [
                ["1", "Fully Connected (fc1)", "(batch, d)", "(batch, 128)", "ReLU (FP32)"],
                ["2", "Fully Connected (fc2)", "(batch, 128)", "(batch, 64)", "ReLU (FP32)"],
                ["3", "Sequence Reshape (Unsqueeze)", "(batch, 64)", "(batch, 1, 64)", "—"],
                ["4", "Bidirectional LSTM (lstm)", "(batch, 1, 64)", "(batch, 1, 128)", "tanh / sigmoid (INT8 qnnpack)"],
                ["5", "Final Timestep Slice [:, -1, :]", "(batch, 1, 128)", "(batch, 128)", "Penultimate embedding Z~w~"],
                ["6", "Fully Connected Classifier (fc3)", "(batch, 128)", "(batch, 2)", "Raw logits (Softmax at inference)"],
            ],
            footnote="Total trainable parameters: 80,578 on UNSW-NB15 (FP32: 319.0 KB → INT8: 132.7 KB, 2.40× compression) and 85,186 on CICIDS2017 (INT8: 150.7 KB).",
            font_half_pt=15,
            col_fracs=[0.10, 0.27, 0.18, 0.18, 0.27],
            left_align_cols={1, 4},
        )
    elif num == 4:
        doc.add_table(
            _cap("Table 4. Training, drift-monitoring, selective-adaptation, and baseline model hyperparameters used across all experiments."),
            ["Subsystem", "Parameter", "Value", "Subsystem", "Parameter", "Value"],
            [
                ["Initial Neural", "Optimizer / LR", "Adam / 1 × 10^-3^", "Adaptation", "Label budget B", "300 flows / alarm"],
                ["Initial Neural", "Epochs / Patience", "15 / 4 (val loss)", "Adaptation", "Query mix", "70% top-ent + 30% rnd"],
                ["Initial Neural", "Batch size", "256", "Adaptation", "Replay capacity M", "4,000 (class-balanced)"],
                ["Initial Neural", "Loss function", "Cross-Entropy (logits)", "Adaptation", "Replay ratio r", "1.5 (450 replay flows)"],
                ["Drift Monitor", "Top-k features", "5", "Adaptation", "Fine-tune epochs / LR", "6 / 5 × 10^-4^ (bs=64)"],
                ["Drift Monitor", "Bootstrap sub-wins", "B~cal~ = 20 (ref_cal)", "Adaptation", "Proximal L2 λ", "1 × 10^-3^"],
                ["Drift Monitor", "Floor thresholds", "KS 0.14, PSI 0.25", "XGBoost", "Trees / Depth / LR", "150 / 6 / 0.1"],
                ["Drift Monitor", "Floor thresholds", "MMD 0.035, Ent z 2.5", "LightGBM", "Trees / Depth / LR", "150 / 8 / 0.1"],
                ["Drift Monitor", "Cooldown L~cd~", "1 (≥2-win spacing)", "RandomForest", "Trees / Max depth", "100 / 16"],
                ["Streaming HAT", "Online budget", "150 labels / window", "Random Seeds", "10 fixed seeds", "42, 100, 202..909"],
            ],
            font_half_pt=14,
            col_fracs=[0.16, 0.17, 0.17, 0.16, 0.17, 0.17],
            left_align_cols={0, 1, 2, 3, 4, 5},
        )
    elif num == 5:
        h, r = _load_csv("table01_dataset_and_splits.csv")
        doc.add_table(
            _cap("Table 5. Strictly disjoint five-way data partitions and automated runtime zero-leakage verification across 10 seeds (100/100 certificates PASS)."),
            h, r,
            footnote="Preprocessors are fitted exclusively on train. Global 64-bit sample_ids assert zero cross-split overlap and zero inter-window sample duplication.",
            font_half_pt=14,
        )
    elif num == 6:
        h, r = _load_csv("table02_comparative_macro_f1.csv")
        doc.add_table(
            _cap("Table 6. Post-drift Macro-F1 (%) across 12 models and 8 evaluation scenarios (10 random seeds, Mean ± SD)."),
            h, r,
            footnote="Adaptive LightGBM and Adaptive XGBoost lead on heterogeneous multi-day and official capture shifts; A-DL-IID leads or ties on unseen-attack streams at 132.7–150.7 KB.",
            font_half_pt=14,
        )
    elif num == 7:
        doc.add_table(
            _cap("Table 7. Multi-metric post-drift detection performance (10-seed means, %) comparing Accuracy, Macro-F1, Attack Recall (TPR), FPR, and FNR on primary natural, unseen-attack, and stationary regimes."),
            ["Scenario", "Model", "Accuracy (%)", "Macro-F1 (%)", "Attack Recall (%)", "FPR (%)", "FNR (%)"],
            _build_multi_metric_rows(),
            footnote="Attack Recall (TPR) = 100% − FNR. On imbalanced CICIDS2017 traffic, static models retain 76.4% raw Accuracy while missing 67.5% of attacks; adaptive backbones simultaneously improve Accuracy, Macro-F1, and Recall.",
            font_half_pt=14,
            col_fracs=[0.20, 0.24, 0.11, 0.11, 0.12, 0.11, 0.11],
            left_align_cols={0, 1},
        )
    elif num == 8:
        h, r = _load_csv("table03_tradeoffs_size_labels_latency.csv")
        doc.add_table(
            _cap("Table 8. Serialized model footprint, annotation budget, stationary stability, adaptation time, and predictive performance trade-offs (10 seeds)."),
            h, r,
            footnote="Mean Non-Stat F1 averages across the seven non-stationary scenarios; Mean Natural F1 averages CICIDS2017 Natural Multi-Day and UNSW Official Shift.",
            font_half_pt=14,
        )
    elif num == 9:
        h, r = _load_csv("table04_statistical_tests_summary.csv")
        doc.add_table(
            _cap("Table 9. Selected paired statistical hypothesis tests (A-DL-IID vs. baselines, n = 10 seeds; complete 88-test matrix archived in the companion repository)."),
            h, r,
            footnote="W/T/L denotes Wins/Ties/Losses across 10 paired seeds. Exact Wilcoxon serves as the primary valid test whenever Shapiro–Wilk rejects normality (p < 0.05).",
            font_half_pt=14,
        )
    elif num == 10:
        h, r = _load_csv("table05_ablation1_detectors.csv")
        doc.add_table(
            _cap("Table 10. Ablation 1: Multi-seed drift detector complementarity — post-drift Macro-F1 (%) and mean adaptations in parentheses (5 seeds, 200 runs)."),
            h, r,
            footnote="Every individual unsupervised detector exhibits at least one severe blind spot, whereas Hybrid_LF achieves full cross-scenario coverage with 0.0% stationary FAR.",
            font_half_pt=14,
        )
    elif num == 11:
        h, r = _load_csv("table06_ablation2_components.csv")
        doc.add_table(
            _cap("Table 11. Ablation 2: Unconfounded component isolation of replay, proximal L2 regularization, query selection, zero-label pseudo-labeling, and annotation budget (5 seeds, 120 runs)."),
            h, r,
            footnote="Class-balanced replay drives covariate (+1.27 pp, p = 0.0258) and recurring (+1.65 pp, 5/5 wins) stability; proximal λ = 10^-3^ changes Macro-F1 by <0.1 pp (all NS); zero-label pseudo-labeling collapses on 5/5 seeds.",
            font_half_pt=14,
        )
    elif num == 12:
        h, r = _load_csv("table07_ablation3_xai.csv")
        doc.add_table(
            _cap("Table 12. Ablation 3: Controlled 100-flow explainability audit measuring within-explainer post-adaptation stability, cross-explainer LIME-vs-KernelSHAP rank agreement, and Top-5 deletion faithfulness (3 seeds)."),
            h, r,
            footnote="Static and Adapted models are audited on identical 100-flow balanced post-drift panels and identical ref_cal[:1000] backgrounds.",
            font_half_pt=14,
        )
    elif num == 13:
        h, r = _load_csv("table08_latency_breakdown.csv")
        doc.add_table(
            _cap("Table 13. Isolated nine-component latency profile measured on Apple M1 Pro ARM64 CPU (PyTorch 2.5.1 qnnpack INT8 backend; 20 warm-up iterations)."),
            h, r,
            footnote="The difference between the sum of isolated stages (122.14 ms) and sequential end-to-end window execution (231.71 ms) exposes ≈109.6 ms of PyTorch/SciPy CPU thread-pool contention.",
            font_half_pt=14,
        )


# ---------------------------------------------------------------------------
# Manuscript assembly — human scholarly prose + exact Elsevier template layout
# ---------------------------------------------------------------------------

def build_manuscript(embed_figures: bool = False) -> None:
    doc = DocxBuilder()
    inline = embed_figures  # Review edition embeds all 13 tables & 9 figures inline!

    # =========================================================================
    # TITLE BLOCK
    # =========================================================================
    doc.add_title(
        "A Model-Agnostic Framework for Drift Detection and Selective Adaptation in Lightweight Network Intrusion Detection Systems"
    )
    doc.add_meta_line("[Author 1 Full Name]^1^*, [Author 2 Full Name]^1^, [Author 3 Full Name]^1^", bold=True, space_after=45)
    doc.add_meta_line("^1^ [Department, Institution, City, Country]", italic=True, space_after=40)
    doc.add_meta_line(
        "*Corresponding author: [email address]  |  ORCID: [0000-0000-0000-0000, if available]",
        italic=True,
        space_after=80,
    )
    doc.add_rule()

    # =========================================================================
    # ABSTRACT & KEYWORDS
    # =========================================================================
    doc.add_h1("Abstract")
    doc.add_para(
        "Lightweight network intrusion detection systems (NIDS) increasingly rely on quantized neural architectures or compact tree ensembles to operate within tight gateway memory and latency budgets. Once trained offline and frozen, however, these models deteriorate rapidly when operational network traffic evolves across capture sessions, day-to-day workloads, or previously unseen attack families. Practical security operations centers (SOCs) also rarely possess immediate ground-truth labels on live streams, making classical error-driven drift detectors difficult to sustain. In this work, we formulate and empirically evaluate a model-agnostic, label-free drift-monitoring and selective-adaptation framework that decouples shift detection and continual updating from the underlying classifier. The monitor combines stationary-calibrated input-space statistics (top-k Kolmogorov–Smirnov distance and Population Stability Index), representation-space unbiased RBF-kernel Maximum Mean Discrepancy when latent embeddings are available, and output-space predictive entropy inside a cooldown-gated trigger. Only upon confirmed drift does the system request a bounded annotation budget (B = 300 flows per alarm) and update the active backbone using a class-balanced reservoir replay buffer. We evaluate the framework across 1,287 prequential runs—spanning 10 random seeds, 8 stationary and non-stationary regimes, 12 models, 320 unconfounded ablations, 6 controlled 100-flow explainability audits, and an isolated 9-component latency profile—on UNSW-NB15 and CICIDS2017 under programmatically verified five-way disjoint splits (100/100 zero-overlap certificates). Rather than claiming universal dominance for a single classifier, our results define an explicit size–labels–accuracy Pareto frontier. Coupling the framework to an INT8-quantized DNN-BiLSTM backbone (A-DL-IID, 132.7–150.7 KB) yields unanimous 10/10-seed improvements over static neural baselines across all seven drift regimes (+1.50 to +32.42 percentage points), maintains 0.0% stationary false alarms, and matches or leads all competitors on unseen-attack streams (94.81% pure unseen; 93.52% unseen with covariate shift) using 300 labels. Applying the exact same framework to gradient-boosted trees (Adaptive XGBoost, 170.8–250.8 KB; Adaptive LightGBM, 379.3–408.4 KB) significantly outperforms A-DL-IID on heterogeneous multi-day and official capture shifts (+7.63 to +8.66 percentage points on CICIDS2017; +2.91 to +2.93 percentage points on UNSW official, global Holm-88 p ≤ 0.00485) at 1.3×–3.0× larger footprint. Unconfounded ablations further show that hybrid monitoring eliminates single-detector blind spots, class-balanced replay drives stability whereas proximal L2 regularization (λ = 10^-3^) contributes less than 0.1 percentage points, static genetic-algorithm feature pruning degrades shift robustness across all eight regimes (-0.16 to -13.74 percentage points), zero-label pseudo-labeling collapses on 5/5 seeds, and LIME versus KernelSHAP exhibit low cross-explainer rank agreement (Spearman ρ = 0.384–0.412) despite high individual post-adaptation stability (ρ = 0.910–0.963)."
    )

    doc.add_h1("Keywords")
    doc.add_para(
        "Concept drift; Network intrusion detection; Lightweight deep learning; Dynamic quantization; Label-free drift detection; Experience replay; Explainable artificial intelligence",
        jc="left",
    )

    # =========================================================================
    # 1. INTRODUCTION (WITH INTEGRATED SCHOLARLY LITERATURE SYNTHESIS)
    # =========================================================================
    doc.add_h1("1. Introduction")
    doc.add_para(
        "Modern enterprise, campus, and edge networks carry an expanding volume of heterogeneous traffic generated by workstations, cloud microservices, and resource-constrained connected devices [1,12,42]. Signature-based intrusion detection remains effective against known exploits, yet it cannot generalize reliably to novel attack variants, obfuscated payloads, or rapidly changing network topologies. Machine learning (ML) and deep learning (DL) intrusion detection systems (NIDS) have therefore become a core line of defense for identifying malicious flows automatically from packet- and flow-level telemetry. Because edge routers and gateway appliances operate under strict memory and latency ceilings, recent research has focused heavily on compact neural architectures—including quantized deep neural network–bidirectional long short-term memory (DNN-BiLSTM) hybrids [1–3], lightweight convolutional-recurrent networks [4–6], compact gateway neural models [8], and pruned or knowledge-distilled detectors [10,11]."
    )
    doc.add_para(
        "A representative milestone in this line of work is DL-IID, introduced by Khan et al. [1], which pairs a wrapper genetic algorithm (GA) for feature selection with a compact DNN-BiLSTM classifier, post-training INT8 dynamic quantization (shrinking serialized weights to roughly 108–151 KB), and Local Interpretable Model-Agnostic Explanations (LIME) [36] for analyst interpretability. Similar lightweight designs—such as Kitsune's online autoencoder ensemble [18], Realguard's gateway neural detector [8], Wang et al.'s quantized DNN-BiLSTM [2], Misrak and Melaku's quantized IoT detector [3], and SHAP-guided distilled networks [10,11]—demonstrate impressive accuracy on static train-test partitions. Yet nearly all lightweight NIDS share a critical operational blind spot: they assume that the joint distribution of network traffic remains stationary after offline training."
    )
    doc.add_para(
        "In production networks, stationarity rarely holds for more than a few days [15,16,30,31]. Firmware upgrades, service migrations, diurnal user patterns, routing changes, and newly emerging attack tooling continually perturb both the input feature distribution P~t~(X) (virtual or covariate drift) and the conditional decision boundary P~t~(Y | X) (real concept drift). As our multi-day and controlled streaming experiments confirm, deploying a frozen lightweight classifier under realistic capture shifts causes severe degradation: static INT8 DNN-BiLSTM Macro-F1 drops by 4.7 to 18.7 percentage points (pp) on UNSW-NB15 and falls to 48.46% on chronological multi-day CICIDS2017 traffic, while static gradient-boosted decision trees (GBDTs) drop by up to 22.9 pp."
    )
    doc.add_para(
        "Prior research on concept drift in data streams and NIDS has explored several directions, summarized comparatively in Table 1. Classical streaming monitors such as Adaptive Windowing (ADWIN) [17] and Hoeffding Adaptive Trees (HAT) [47] offer formal false-alarm guarantees and have recently been benchmarked in leak-free streaming NIDS pipelines using River [31,48]. However, error-driven detectors require continuous, immediate ground-truth labels on every flow—an assumption that breaks down in practical SOCs where expert triage is slow and costly [19,20,30]. To lower annotation overhead, unsupervised statistical tests have been explored, including Equal-Intensity k-Means space partitioning [21], Kolmogorov–Smirnov (KS) ensembles [27], and Gaussian-kernel Maximum Mean Discrepancy (MMD) [35,46]. Comprehensive unsupervised drift benchmarks nevertheless caution that no single label-free statistic detects every shift modality reliably [22]: feature-marginal tests can miss subtle joint or capture-level changes, whereas output-entropy detectors fail when a miscalibrated classifier stays overconfident on shifted inputs."
    )
    doc.add_para(
        "Recent continual-learning NIDS architectures—including contrastive autoencoders (AOC-IDS [24]), representation alignment (ReCDA [25]), multi-agent online deep learning [26], gated virtual-versus-real drift filtering (GDD-MKA [33]), LoRA-adapted recurrent autoencoders [34], and replay-based continual frameworks (DRIFT-CL [32], Guo et al. [28])—demonstrate that continual adaptation improves post-drift detection, echoing broader continual-learning surveys showing that experience replay outperforms pure parameter regularization [23]. Even so, four coupled methodological and engineering gaps persist across the literature. First, existing adaptive NIDS tightly bind drift adaptation to a single neural backbone while omitting fair comparisons against equivalently adapted lightweight tabular baselines such as XGBoost [43] and LightGBM [44]. Second, individual label-free drift statistics are rarely audited side-by-side under unified stationary false-alarm calibration across both natural session shifts and de-confounded unseen-attack regimes. Third, synthetic stream evaluations frequently introduce subtle evaluation leakage—reusing held-out test records to calibrate drift monitors or seed replay buffers, duplicating samples across windows, or confounding unseen-attack emergence with synthetic feature noise [30,39]. Fourth, lightweight IDS papers rarely isolate end-to-end window-monitoring latency, CPU thread-pool contention, and re-quantization swap cost, nor do they quantitatively test whether LIME [36] and KernelSHAP [45] explanations remain faithful or mutually consistent after model updates [29,37,38]."
    )
    doc.add_para(
        "This study addresses these four gaps by re-evaluating and extending the lightweight DL-IID lineage into a model-agnostic, label-free drift-monitoring and selective-adaptation framework capable of driving both quantized neural networks (A-DL-IID) and lightweight gradient-boosted trees (Adaptive XGBoost and Adaptive LightGBM) under identical prequential label budgets. Rather than advocating a single architecture as universally superior, we conduct a strictly zero-leakage, 10-seed empirical investigation totaling 1,287 verified runs to map the exact engineering trade-offs among predictive accuracy, model footprint, annotation budget, stationary false-alarm stability, explanation faithfulness, and per-component latency. We distinguish our methodological/analytical contributions from our systems/engineering contributions explicitly as follows:"
    )
    doc.add_bullet(
        "**Model-agnostic label-free drift monitoring and selective adaptation (methodological):** We formalize a stationary-calibrated, cooldown-gated hybrid monitor combining input-space (KS, PSI), representation-space (unbiased RBF-kernel MMD^2^), and output-space (predictive entropy) signals with bounded uncertainty-stratified querying (B = 300) and class-balanced experience replay, interfacing identically with quantized neural and GBDT backbones.",
        prefix="1. ",
    )
    doc.add_bullet(
        "**Empirical characterization of detector complementarity and the size–labels–accuracy Pareto frontier (analytical):** Across 10 random seeds and 8 cleanly separated scenarios (960 comparative runs plus 200 detector ablations), we prove that every single unsupervised detector exhibits critical blind spots on realistic shifts whereas hybrid fusion eliminates blind spots at 0.0% stationary false-alarm rate (FAR). We further show that adaptive GBDTs outperform quantized neural backbones on heterogeneous tabular shifts (+2.9 to +8.7 pp), while A-DL-IID defines the ultra-compact (132.7–150.7 KB), minimum-UNSW-label (300 labels) corner of the Pareto frontier.",
        prefix="2. ",
    )
    doc.add_bullet(
        "**Unconfounded negative and mechanistic design lessons (analytical):** Through strictly isolated ablations (120 component-isolation runs and 6 controlled 100-flow explainability audits), we establish that static GA wrapper pruning degrades shift robustness across all eight regimes, zero-label pseudo-labeling consistently collapses, proximal L2 regularization (λ = 10^-3^) adds negligible value once replay is active, and LIME versus KernelSHAP exhibit weak cross-explainer rank agreement despite high within-explainer stability.",
        prefix="3. ",
    )
    doc.add_bullet(
        "**Zero-leakage prequential harness and isolated nine-component latency profile (systems):** We engineer a five-way stratified disjoint splitting harness verified by 100/100 automated runtime overlap certificates and instrument every inline, monitoring, fine-tuning, and atomic INT8 swap stage separately on Apple M1 Pro ARM64 hardware, exposing SciPy KS and CPU thread contention as the true windowed-monitoring bottlenecks.",
        prefix="4. ",
    )
    doc.add_para(
        "The remainder of this paper is organized as follows. Section 2 details the datasets, cleanly separated drift scenarios, leakage-free preprocessing, mathematical formulation of the adaptive framework, experimental protocol, and statistical methodology, with all abbreviations and notations consolidated in Table 2. Section 3 presents the comparative benchmark, Pareto analysis, mechanistic CICIDS2017 error diagnosis, isolated latency breakdown, and unconfounded ablation and explainability audits. Section 4 translates these empirical results into practical deployment guidance and explicitly bounds validity limitations, and Section 5 concludes the paper."
    )
    if inline:
        emit_table(doc, 1)
        emit_table(doc, 2)

    # =========================================================================
    # 2. MATERIALS AND METHODS
    # =========================================================================
    doc.add_h1("2. Materials and methods")

    doc.add_h2("2.1. Study design and data sources")
    doc.add_para(
        "We adopt a strict prequential (test-then-detect-then-adapt) streaming protocol [15] in which every incoming traffic window is scored completely by the active deployed classifier before any drift statistic or parameter update is computed. All experiments are performed on two widely cited public network-flow benchmarks: UNSW-NB15 [40] and CICIDS2017 [41]. UNSW-NB15 was generated at the Cyber Range Lab of the Australian Centre for Cyber Security using the IXIA PerfectStorm platform and Argus/Bro-IDS flow extractors; its official partitioning comprises a 175,341-flow training capture (68.06% attack across nine attack families: Generic, Exploits, Fuzzers, DoS, Reconnaissance, Analysis, Backdoor, Shellcode, and Worms) and an 82,332-flow official testing capture (55.06% attack) exhibiting a natural inter-capture shift. CICIDS2017 was collected at the Canadian Institute for Cybersecurity over five consecutive working days using CICFlowMeter; we preserve strict chronological ordering across Tuesday (benign and FTP/SSH brute-force traffic), Wednesday (DoS and Heartbleed), Thursday morning (WebAttacks), Friday afternoon DDoS, and Friday afternoon PortScan."
    )
    doc.add_para(
        "Both datasets are public, anonymized benchmark repositories containing no human-subject or personally identifiable clinical information, so institutional review board approval was not required. We also state an explicit scope boundary upfront: although lightweight IDS research is strongly motivated by edge and IoT security [1–3], UNSW-NB15 and CICIDS2017 are enterprise and general-purpose TCP/UDP network-flow benchmarks rather than native IoT protocol captures (such as MQTT, CoAP, Zigbee, or Modbus). Extending this exact leakage-free protocol to native IoT telemetry is explicitly noted as required future work in Section 4."
    )

    doc.add_h2("2.2. Features, target definitions, and drift scenarios")
    doc.add_para(
        "Each network flow record x~w,i~ ∈ R^d^ is paired with a binary intrusion target y~w,i~ ∈ {0, 1}, where 0 denotes Benign traffic and 1 denotes Attack traffic. Stripping identifier and target-leakage attributes yields d = 42 standardized tabular features for UNSW-NB15 (three categorical protocol/service/state attributes plus 39 flow-volume, TTL, TCP handshake, jitter, HTTP/FTP, and connection-history features) and d = 78 numeric flow features for CICIDS2017 (port, duration, forward/backward packet counts and lengths, inter-arrival times, TCP flags, subflow/bulk rates, initial windows, and active/idle timings). Keeping the full standardized feature vectors rather than applying offline GA feature pruning is justified empirically in Section 3.5."
    )
    doc.add_para(
        "A common flaw in streaming IDS evaluations is conflating multiple shift sources within a single synthetic stream (for example, injecting unseen attack families simultaneously with artificial Gaussian feature corruption). To isolate each failure mechanism cleanly, we construct eight distinct evaluation scenarios:"
    )
    doc.add_bullet("**UNSW Stationary:** Eighteen non-overlapping in-distribution windows (1,500 flows each) sampled without replacement from the isolated UNSW stream pool to quantify baseline stationary accuracy and false-alarm rate.", prefix="1. ")
    doc.add_bullet("**UNSW Official Shift:** Windows w = 0..5 drawn from the UNSW training stream pool followed by w = 6..17 drawn without replacement from the official UNSW testing capture, evaluating adaptation under genuine inter-capture prior and feature shift.", prefix="2. ")
    doc.add_bullet("**CICIDS2017 Natural Multi-Day:** Initialized strictly on Tuesday plus the first 70% of Wednesday (76,499 flows), then evaluated chronologically across 15 non-overlapping windows of 2,000 flows: late Wednesday (Wed In-Dist, w = 0..2), Thursday WebAttacks (w = 3..6), Friday DDoS (w = 7..10), and Friday PortScan (w = 11..14).", prefix="3. ")
    doc.add_bullet("**UNSW Pure Unseen Attacks:** Trained strictly on Normal traffic plus three known attack families (Generic, Exploits, and Fuzzers; 147,577 flows). Starting at w = 6, six held-out unseen families (DoS, Reconnaissance, Analysis, Backdoor, Shellcode, and Worms; 27,764 flows) drawn from the same training capture are introduced with strictly zero synthetic covariate shift (cov = 0.0).", prefix="4. ")
    doc.add_bullet("**UNSW Unseen + Covariate:** Identical held-out unseen-attack partition paired explicitly with a 0.55-intensity covariate shift at w = 6 to isolate compound distribution shift.", prefix="5. ")
    doc.add_bullet("**UNSW Sudden Covariate:** Abrupt location and scale perturbation applied to standardized features beginning at w = 6 across non-overlapping stream-pool windows.", prefix="6. ")
    doc.add_bullet("**UNSW Gradual Covariate:** Perturbation intensity held strictly at 0.0 for all pre-drift windows (w < 6), transitioning smoothly along a raised-cosine ramp across w = 6..12 to reach full shift intensity.", prefix="7. ")
    doc.add_bullet("**UNSW Recurring Regime:** Alternating feature regimes A → B → A → B every four windows to measure backward catastrophic forgetting when earlier traffic patterns return.", prefix="8. ")

    doc.add_h2("2.3. Data preprocessing")
    doc.add_para(
        "Prior to any partitioning, every raw flow record receives a globally unique 64-bit sample_id. Automated schema guards assert that leaky metadata and target fields (id, label, attack_cat, Flow ID, source/destination IP addresses, and timestamps) are removed prior to feature transformation. In CICIDS2017, non-finite flow-rate values (Inf and NaN) are replaced with finite per-feature medians estimated strictly on the training split. In UNSW-NB15, categorical fields (proto, service, and state) are ordinal-encoded with explicit fallback mapping for unseen categories. All continuous features are standardized to zero mean and unit variance using TabularIDSPreprocessor fitted exclusively on the training partition (train). Validation, reference-calibration, replay-initialization, stream-pool, and future-capture subsets are transformed strictly with those frozen training parameters. Exact flow counts across all five partitions are reconciled in Table 5."
    )

    doc.add_h2("2.4. Drift detection and selective adaptation framework")
    doc.add_para(
        "Let {W~w~}~w=0..W-1~ denote a sequence of non-overlapping unlabeled flow windows, where W~w~ = {x~w,i~}~i=1..Nw~ and ground-truth labels y~w,i~ are unobserved during inference and drift monitoring. Figure 1 illustrates the end-to-end architecture, and Algorithm 1 formalizes the prequential execution loop. The framework treats the classifier f~θw~: R^d^ → Δ^1^ as a pluggable module exposing three standard primitives: predict_proba(X) returning class probabilities P~w~ ∈ [0, 1]^Nw×2^, an optional extract_embeddings(X) returning penultimate representations Z~w~ ∈ R^Nw×h^ for neural backbones (omitted gracefully for tree backbones), and adapt(X~mix~, y~mix~) updating parameters from a combined batch of newly queried and replayed flows."
    )
    if inline:
        emit_figure(doc, 1, embed=True)
        emit_table(doc, 3)
    doc.add_para(
        "We instantiate three lightweight backbones under this unified interface. First, A-DL-IID preserves the compact DNN-BiLSTM structure of Khan et al. [1]—detailed layer-by-layer in Table 3 (80,578 parameters on UNSW-NB15; 85,186 parameters on CICIDS2017)—corrected to emit raw logits rather than double-softmax probabilities during cross-entropy training, and compressed via PyTorch post-training dynamic INT8 quantization on nn.LSTM (qnnpack backend, 132.7–150.7 KB serialized). Second, Adaptive XGBoost [43] (150 trees, max_depth = 6, learning_rate = 0.1; 170.8–250.8 KB under drift) and, third, Adaptive LightGBM [44] (150 trees, max_depth = 8, learning_rate = 0.1; 379.3–408.4 KB under drift) are driven by the exact same label-free monitor, cooldown gate, and class-balanced replay reservoir."
    )
    doc.add_para(
        "At window w, the active model first produces unbiased predictions and probabilities on all N~w~ flows. The label-free hybrid drift monitor then compares the unlabeled window against reference state R~w~ using up to four complementary shift statistics. First, for each input feature j ∈ {1, ..., d}, the two-sample Kolmogorov–Smirnov distance D~KS~^(j)^ = sup~x~ |F~ref,j~(x) − F~w,j~(x)| is computed and aggregated across the top k = min(5, d) most-shifted features:"
    )
    doc.add_equation("s~KS~(w)  =  (1 / k) · Σ~r=1..k~  D~KS~^((r))^", "1")
    doc.add_para(
        "Second, using decile bin edges fitted on the reference buffer with Laplace smoothing ε = 10^-6^, we compute the Population Stability Index per feature and summarize shift magnitude via the top-k mean:"
    )
    doc.add_equation(
        "PSI~j~  =  Σ~b=1..10~ (q~w,j,b~ − p~ref,j,b~) · ln((q~w,j,b~ + ε) / (p~ref,j,b~ + ε)),     s~PSI~(w)  =  (1 / k) · Σ~r=1..k~ PSI~((r))~",
        "2",
    )
    doc.add_para(
        "Third, for neural backbones exposing penultimate 128-dimensional BiLSTM embeddings, we subsample m = 300 reference embeddings Z~ref~ and incoming embeddings Z~w~ and compute the unbiased Gaussian-kernel Maximum Mean Discrepancy [46] with median-heuristic bandwidth σ:"
    )
    doc.add_equation(
        "s~MMD~(w)  =  MMD^2^~u~(Z~ref~, Z~w~)  =  [1 / (m(m−1))] Σ~i≠j~ k~σ~(z~i~, z~j~)  +  [1 / (m(m−1))] Σ~i≠j~ k~σ~(z'~i~, z'~j~)  −  (2 / m^2^) Σ~i,j~ k~σ~(z~i~, z'~j~)",
        "3",
    )
    doc.add_para(
        "Fourth, to capture decision-boundary uncertainty shifts that may occur even when individual feature marginals appear stable, we compute the mean Shannon predictive entropy H̄~w~ = −(1/N~w~) Σ~i~ Σ~c~ p~w,i,c~ ln(p~w,i,c~ + ε) and measure its standardized excursion from the reference entropy distribution (μ~H~, σ~H~):"
    )
    doc.add_equation("s~Ent~(w)  =  | H̄~w~ − μ~H~ |  /  (σ~H~ + 10^-4^)", "4")
    doc.add_para(
        "Hand-tuning separate alarm thresholds for each dataset and backbone invites overfitting and inconsistent false-alarm rates. Instead, prior to deployment we draw B~cal~ = 20 disjoint stationary calibration sub-windows from ref_cal, estimate the stationary mean μ~m~^cal^ and standard deviation σ~m~^cal^ of every active signal m ∈ A, and set each threshold τ~m~ at a conservative stationary upper bound floored by a safety minimum τ~m~^min^ (Table 4). The normalized hybrid composite drift score is the max-fusion across active statistics:"
    )
    doc.add_equation(
        "τ~m~  =  max( τ~m~^min^,  μ~m~^cal^ + κ · σ~m~^cal^ ),        S~w~  =  max~m ∈ A~ ( s~m~(w) / τ~m~ )",
        "5",
    )
    doc.add_para(
        "where A = {KS, PSI, MMD, Ent} for neural backbones and A = {KS, PSI, Ent} for GBDT backbones. An adaptation alarm triggers if and only if S~w~ > 1.0 and the elapsed window count since the previous adaptation satisfies c~w~ > L~cd~ (with L~cd~ = 1, enforcing at least one non-adapting cooldown window between consecutive updates)."
    )
    doc.add_para(
        "When an alarm fires, the system queries oracle labels for a bounded budget of B = 300 flows selected via uncertainty-stratified sampling (70% highest predictive entropy near the decision boundary for maximal information gain, plus 30% uniform random sampling to preserve coverage across confident regions). Newly labeled pairs Q~w~ are inserted into a fixed-capacity class-balanced reservoir replay buffer M (capacity M = 4,000, split equally between Benign and Attack reservoirs). During adaptation, ⌊r·B⌋ = 450 replay samples (r = 1.5) are drawn from M and combined with Q~w~ into U~w~ = Q~w~ ∪ M~batch~. For A-DL-IID, the compact FP32 shadow network is fine-tuned for 6 epochs (Adam, η = 5 × 10^-4^, batch size 64) minimizing cross-entropy plus optional proximal L2 anchoring toward the pre-update weights θ~prev~:"
    )
    doc.add_equation(
        "L~adapt~(θ; U~w~)  =  (1 / |U~w~|) Σ~(x,y) ∈ U_w~ CE(f~θ~(x), y)  +  (λ / 2) · ||θ − θ~prev~||~2~^2^",
        "6",
    )
    doc.add_para(
        "Following fine-tuning, the updated FP32 shadow model is dynamically re-quantized to INT8 and atomically swapped into the live inference slot. For Adaptive XGBoost and Adaptive LightGBM, the tree ensemble is refitted over the updated class-balanced replay reservoir with up-weighted newly queried samples Q~w~ under identical trigger timings and budgets. Crucially, when refreshing R~w+1~ onto the newly adapted window, we preserve the cooldown counter (reset_cooldown = False) and retain the stationary-calibrated entropy dispersion σ~H~ (preserve_calibrated_ent_std = True). Without these two invariants, refreshing σ~H~ onto a single homogeneous post-adaptation window causes denominator collapse in Eq. (4) and triggers spurious adaptation cascades; enforcing both invariants yields exactly zero consecutive-adaptation violations across all 1,287 runs."
    )

    # Formal Algorithm 1 box
    doc.add_algorithm(
        "Algorithm 1. End-to-End Prequential Workflow of the Model-Agnostic Adaptive NIDS Framework",
        [
            ("Input", "Initial backbone f~θ0~, disjoint calibration set D~ref~, replay seed (X~rep~, y~rep~), stream {W~w~}~w=0..W-1~, label budget B = 300, replay capacity M = 4,000, cooldown L~cd~ = 1"),
            ("Output", "Per-window prequential predictions {ŷ~w~}, drift logs, and adapted deployment models {f~θw~}"),
        ],
        [
            (0, "**Initialize:** Fit preprocessor strictly on D~train~; quantize neural backbone to INT8 (or load GBDT)."),
            (0, "Seed class-balanced reservoir M ← (X~rep~, y~rep~) with balanced Benign/Attack capacity M/2 each."),
            (0, "Extract reference probabilities P~ref~ (and embeddings Z~ref~ if neural) on D~ref~."),
            (0, "Bootstrap B~cal~ = 20 stationary sub-windows from D~ref~ to calibrate thresholds {τ~m~} via Eq. (5)."),
            (0, "Set cooldown counter c ← L~cd~ + 1."),
            (0, "**for** each incoming unlabeled window W~w~ = {x~w,i~}~i=1..Nw~ **do**"),
            (1, "**Step 1 (Test-First Inference):** Compute P~w~ ← predict_proba(W~w~) and hard labels ŷ~w~ (zero leakage)."),
            (1, "Extract penultimate embeddings Z~w~ if backbone is neural."),
            (1, "**Step 2 (Label-Free Drift Monitoring):** Compute s~KS~(w), s~PSI~(w), s~MMD~(w) [if neural], s~Ent~(w) via Eqs. (1)–(4)."),
            (1, "Compute normalized composite drift score S~w~ ← max~m ∈ A~(s~m~(w) / τ~m~) via Eq. (5)."),
            (1, "**if** S~w~ > 1.0 **and** c > L~cd~ **then**"),
            (2, "**Step 3 (Budgeted Selective Querying):** Select Q~w~ ⊂ W~w~ (|Q~w~| = B; 70% top-entropy, 30% uniform random)."),
            (2, "Obtain oracle labels y~Q~ for Q~w~ and insert (Q~w~, y~Q~) into class-balanced reservoir M."),
            (2, "**Step 4 (Backbone Update & Atomic Swap):** Draw ⌊r·B⌋ replay flows M~batch~ from M; form U~w~ = Q~w~ ∪ M~batch~."),
            (2, "**if** neural backbone **then** fine-tune FP32 shadow model via Eq. (6), re-quantize to INT8, and atomically swap."),
            (2, "**else** refit GBDT ensemble (XGBoost / LightGBM) on M with up-weighted newly queried batch Q~w~."),
            (2, "**Step 5 (Safe Reference Refresh):** Refresh R~w+1~ on W~w~ with reset_cooldown = False and preserved σ~H~."),
            (2, "Set c ← 0."),
            (1, "**else**"),
            (2, "Increment cooldown counter c ← c + 1."),
            (1, "**end if**"),
            (0, "**end for**"),
            (0, "**Offline Audit (Asynchronous):** Run controlled LIME and KernelSHAP audits on balanced post-drift panels."),
        ],
    )

    doc.add_h2("2.5. Model training and validation")
    doc.add_para(
        "To eliminate calibration, replay, and stream leakage completely, training-capture records are divided into five strictly disjoint stratified subsets: train (60% UNSW / 70% CICIDS initialization), val (10% / 14%, used solely for early stopping with patience 4), ref_cal (5% / 8%, unlabeled drift calibration), replay_init (5% / 8%, initial replay seeding), and stream_pool (20% UNSW; strictly chronological future captures for CICIDS2017). Runtime verification asserts empty pairwise intersections across all five index sets and zero duplicate sample_ids across all evaluation windows, writing a verifiable audit certificate for every seed and partition (100/100 certificates passed with 0 overlaps and 0 duplicates)."
    )
    doc.add_para(
        "We compare 12 models across 10 independent random seeds (42, 100, 202, 303, 404, 505, 606, 707, 808, and 909; 960 comparative runs total), with complete architectural and training hyperparameters listed in Tables 3 and 4. Our three framework-driven adaptive models (A-DL-IID, Adaptive XGBoost, and Adaptive LightGBM) are benchmarked against two neural adaptation baselines—Oracle ADWIN (which receives 100% supervised error feedback after every window) and Periodic K = 4 retraining—a fully trained online streaming tree baseline (Streaming River HAT [47,48], initialized on 100% of train and updated online with 150 labeled flows per window), and six static classifiers: Static DL-IID (INT8), Static DL-IID + GA (INT8, reproducing the wrapper GA feature pruning of [1]), Static MLP (matching DNN-BiLSTM width without the BiLSTM layer), Static RandomForest, Static XGBoost, and Static LightGBM."
    )
    doc.add_para(
        "To isolate individual design choices without confounding variables, we conduct three dedicated ablation suites. Ablation 1 (200 runs: 8 detector modes × 5 scenarios × 5 seeds) tests Hybrid_LF against KS_Only, PSI_Only, MMD_Only, Entropy_Only, Oracle_ADWIN, Periodic_K4, and Static_None. Ablation 2 (120 runs: 8 variants × 3 scenarios × 5 seeds) independently toggles class-balanced replay, proximal L2 anchoring (λ = 10^-3^ vs. λ = 0), uncertainty versus uniform random querying, zero-label high-confidence pseudo-labeling (confidence threshold τ~pseudo~ = 0.90), and annotation budgets B ∈ {100, 300, 600}. Ablation 3 (6 audits: 2 shift scenarios × 3 seeds) compares Static and Adapted INT8 models on the exact same 100 class-balanced unseen post-drift flows (window w = 8; 50 Benign, 50 Attack) and the exact same ref_cal[:1000] background using LIME [36] and KernelSHAP [45]. Together with an isolated nine-component latency profile, the full experimental campaign totals 1,287 verified runs."
    )
    if inline:
        emit_table(doc, 4)

    doc.add_h2("2.6. Evaluation metrics and statistical analysis")
    doc.add_para(
        "Because intrusion traffic frequently exhibits severe class imbalance and shifting attack priors, raw classification accuracy alone can mask dangerous attack misses. We therefore designate post-drift Macro-F1 as our primary predictive metric, reported alongside Accuracy, Attack Recall (True Positive Rate, TPR), False Positive Rate (FPR), and False Negative Rate (FNR). Letting TP, TN, FP, and FN denote true positives, true negatives, false positives, and false negatives, these metrics are defined as:"
    )
    doc.add_equation("Accuracy  =  (TP + TN) / (TP + TN + FP + FN)", "7")
    doc.add_equation("FPR  =  FP / (FP + TN),        FNR  =  FN / (FN + TP),        Recall (TPR)  =  1 − FNR", "8")
    doc.add_equation("F1~c~  =  (2 · Precision~c~ · Recall~c~) / (Precision~c~ + Recall~c~),        Macro-F1  =  (1 / 2) · (F1~0~ + F1~1~)", "9")
    doc.add_para(
        "Operational efficiency is evaluated via total queried labels, stationary false-alarm count, serialized model size (KB), and isolated per-component wall-clock latency (ms). For offline explainability audits, attribution stability between Static and Adapted models (and cross-explainer agreement between LIME and KernelSHAP) is measured using Spearman rank correlation ρ, Kendall τ, mean-centered Pearson r (avoiding positive-orthant cosine inflation), and Top-10 Jaccard overlap. Attribution faithfulness is quantified via Top-5 deletion drop:"
    )
    doc.add_equation(
        "Δp~del,5~  =  (1 / |X~audit~|) Σ~x ∈ X_audit~  [ p~ŷ~(x) − p~ŷ~(x~∖Top5~) ]",
        "10",
    )
    doc.add_para(
        "where x~∖Top5~ masks a flow's five highest-attributed features to their reference-background means; larger drops indicate that the attributed features genuinely govern the classifier's prediction."
    )
    doc.add_para(
        "Across all 88 paired comparative evaluations (A-DL-IID against all 11 baselines across 8 scenarios, n = 10 paired seeds), we compute 95% confidence intervals, paired Student's t-tests (df = 9), exact two-sided Wilcoxon signed-rank tests (minimum achievable exact p = 2/2^10^ = 0.001953), Shapiro–Wilk normality diagnostics on paired differences, and bias-corrected Hedges' g~z~ effect sizes:"
    )
    doc.add_equation(
        "g~z~  =  [ 1 − 3 / (4n − 5) ] · (d̄ / s~d~)",
        "11",
    )
    doc.add_para(
        "To control family-wise error across multiple comparisons, we apply Holm–Bonferroni correction [49] both within each scenario (Holm-11) and globally across all 88 comparisons (Holm-88), alongside global Benjamini–Hochberg false discovery rate (FDR) q-values [50]. Whenever Shapiro–Wilk rejects normality of paired differences (p < 0.05, occurring in 14 of 88 tests due to static-model collapse tails), the exact Wilcoxon signed-rank test serves as the primary valid inference."
    )

    doc.add_h2("2.7. Reproducibility and software")
    doc.add_para(
        "All 1,287 experimental runs and warm-up-stabilized latency profiles (20 warm-up iterations followed by 30–200 timed trials) were executed on an Apple M1 Pro workstation (8-core ARM64 CPU, 16 GB RAM, macOS 15.7.7) running Python 3.11.13, PyTorch 2.5.1 (qnnpack INT8 backend), XGBoost 2.1.4, LightGBM 4.7.0, River 0.22.0, scikit-learn, SciPy, LIME 0.2.0.1, and SHAP 0.47.2. All source code, configuration files, automated unit and leakage tests (11/11 passing), verified result tables, statistical matrices, figure generators, and four self-contained executable Jupyter / Google Colab notebooks are openly archived at https://github.com/aravindjey/A-DL-IID."
    )

    # =========================================================================
    # 3. RESULTS
    # =========================================================================
    doc.add_h1("3. Results")

    doc.add_h2("3.1. Dataset and stream characteristics")
    doc.add_para(
        "Table 5 summarizes the exact five-way disjoint partitions and prequential stream layouts across UNSW-NB15 and CICIDS2017. All 100 automated leakage-audit certificates across every seed and scenario passed with exactly zero cross-split overlaps and zero inter-window sample duplicates. Across the entire 1,287-run campaign, zero consecutive-adaptation violations occurred."
    )
    doc.add_para(
        "Exploratory analysis confirms that both benchmarks exhibit substantial natural non-stationarity even prior to any controlled perturbations. In UNSW-NB15, the overall attack prevalence declines sharply from 68.06% across the 175,341-flow training capture to 55.06% across the 82,332-flow official testing capture, accompanied by pronounced shifts in Generic, Exploits, and Normal proportions. In CICIDS2017, attack rates vary dramatically across chronological days—falling from 23.09% in the Tuesday and early Wednesday initialization segment to 4.28% in Wednesday's tail (Wed In-Dist), followed by sparse minority attacks on Thursday WebAttacks, volumetric bursts on Friday DDoS, and high-frequency short-duration probes on Friday PortScan."
    )
    if inline:
        emit_table(doc, 5)

    doc.add_h2("3.2. Overall comparative model performance")
    doc.add_para(
        "Table 6 and Figure 2 report post-drift Macro-F1 across all 12 models and 8 evaluation scenarios (10 seeds), while Table 7 provides multi-metric Accuracy, Macro-F1, Attack Recall (TPR), FPR, and FNR across the primary natural, unseen-attack, and stationary regimes. Table 8 and Figure 3 synthesize the three-way Pareto frontier spanning serialized footprint, annotation budget, and predictive performance, and Table 9 summarizes key paired statistical tests from the complete 88-test matrix."
    )
    doc.add_para(
        "Within the neural model family, A-DL-IID (132.7–150.7 KB) outperforms Static DL-IID (INT8), Static DL-IID + GA, and Static MLP on 10/10 random seeds across all seven non-stationary scenarios (+1.50 to +32.42 pp; all statistically significant via exact Wilcoxon Holm-11, p = 0.0215). Averaged over all seven drift scenarios, A-DL-IID elevates mean non-stationary Macro-F1 from 76.96% (Static DL-IID) to 85.77% (+8.81 pp) while maintaining 0.0% false alarms on UNSW Stationary (93.71% Macro-F1, 94.61% Accuracy, 97.40% Attack Recall, and 0.0 adaptations). Across the 88 paired hypothesis tests, A-DL-IID records 26 statistically significant global Holm-88 wins (43 within-scenario Wilcoxon Holm-11 wins) against static, periodic, and streaming baselines; all 9 global Holm-88 losses occur exclusively against our larger adaptive GBDT instantiations and static tree ensembles under specific tabular regimes."
    )
    if inline:
        emit_table(doc, 6)
        emit_figure(doc, 2, embed=True)
        emit_table(doc, 7)
        emit_table(doc, 9)
    doc.add_para(
        "Controlled diagnostic streams further clarify where label-free adaptation shines. On de-confounded UNSW Pure Unseen Attacks (Figure 5a, cov = 0.0), A-DL-IID reaches 94.81% Macro-F1 (94.81% Accuracy, 95.62% Recall), tying Adaptive XGBoost (94.85%, p = 0.760) and significantly outperforming supervised Oracle ADWIN (93.31%, global Holm-88 p = 0.00059) because ADWIN fails to trigger on 10/10 seeds. A single label-free trigger (300 labels, half the 600–780 labels used by adaptive GBDTs) cuts post-drift FPR from 10.56% down to 5.99%. On compound UNSW Unseen + Covariate, static XGBoost (84.35%) and static LightGBM (83.07%) suffer severe variance and degradation, whereas A-DL-IID (93.52%) leads or matches all 12 models using 300 labels. On UNSW Gradual Covariate (Figure 5b), A-DL-IID records strictly 0.0 pre-drift alarms prior to w = 6, adapts 3.0 times (900 labels) along the raised-cosine ramp, achieves 89.29% Macro-F1 (+16.09 pp over Static DL-IID), and significantly beats Oracle ADWIN (+1.86 pp, 10/10 wins, global Holm-88 p = 0.00493)."
    )
    if inline:
        emit_figure(doc, 5, embed=True)
    doc.add_para(
        "Inspecting the Pareto frontier (Table 8 and Figure 3) reveals four clean operating points. Static MLP (56.5–74.5 KB) defines the zero-label minimum-memory corner (77.87% mean non-stationary F1). A-DL-IID (132.7–150.7 KB, 759 mean drift labels across all seven drift streams) anchors the ultra-compact adaptive knee (85.77% non-stationary F1, 0.0 stationary false alarms). Adaptive XGBoost (170.8–250.8 KB, 926 mean labels) advances mean non-stationary F1 to 88.08% (78.03% across the two natural shifts) at roughly 1.7× the neural footprint, and Adaptive LightGBM (379.3–408.4 KB, 973 mean labels) reaches 88.23% (78.56% across natural shifts). In contrast, both Streaming River HAT (5.49–9.11 MB, 2,636 mean labels, 79.96% non-stationary F1) and Static RandomForest (2.81–19.22 MB, 84.11%) are strictly Pareto-dominated in both memory footprint and predictive accuracy."
    )
    if inline:
        emit_table(doc, 8)
        emit_figure(doc, 3, embed=True)

    doc.add_h2("3.3. Backbone-specific and natural-shift performance")
    doc.add_para(
        "A central finding of this study is that our label-free hybrid monitor and class-balanced replay mechanism transfers directly to gradient-boosted trees and produces even larger absolute gains on heterogeneous tabular shifts. Equipping XGBoost with our framework boosts Macro-F1 by +18.21 pp on CICIDS2017 (45.54% → 63.75%; Accuracy 88.77%) and +5.33 pp on UNSW Official (86.99% → 92.32%; Accuracy 92.45%). Equipping LightGBM produces an even steeper +22.92 pp jump on CICIDS2017 (41.85% → 64.77%; Accuracy 89.12%) and +5.30 pp on UNSW Official (87.04% → 92.34%; Accuracy 92.47%). Consequently, both Adaptive XGBoost and Adaptive LightGBM significantly outperform A-DL-IID on CICIDS2017 Natural Multi-Day (63.75% and 64.77% vs. 56.12%, 0/10 wins for A-DL-IID, global Holm-88 p = 0.00485 and 0.00014) and UNSW Official Shift (92.32% and 92.34% vs. 89.41%, global Holm-88 p = 0.00014 and 0.00036). On CICIDS2017, A-DL-IID (56.12%) does not statistically outperform Oracle ADWIN (54.92%, p = 0.145), Periodic K = 4 (55.62%, p = 0.594), or fully trained Streaming River HAT (55.81%, p = 0.763), though A-DL-IID beats River HAT significantly on every UNSW scenario (+1.40 to +8.90 pp) while occupying 45×–68× less memory."
    )
    doc.add_para(
        "Disaggregating the chronological CICIDS2017 trajectory by attack day (Figure 4b) explains exactly why adaptive trees pull ahead of the compact neural backbone. On Thursday WebAttacks—a rare minority-attack regime where raw Accuracy exceeds 98.3% yet FNR remains 52.2–55.0%—A-DL-IID (61.33% Macro-F1) slightly edges Adaptive XGBoost (59.93%) and Adaptive LightGBM (60.30%). On Friday DDoS, A-DL-IID (79.44%, FNR 9.6%) nearly matches both adaptive GBDTs (80.39–80.50%). The entire −7.6 to −8.7 pp aggregate gap originates on Friday PortScan: axis-aligned decision-tree splits isolate ultra-short single-packet scan probes rapidly from B = 300 queried flows (51.6–51.9% Macro-F1, FNR 74.4–75.0%), whereas six epochs of low-learning-rate neural fine-tuning blended 1.5:1 with historical replay fail to shift the compact DNN-BiLSTM boundary quickly enough (27.2% Macro-F1, FNR 100%). On UNSW Official Shift (Figure 4a), by contrast, a single label-free alarm at window w = 6 (300 labels) reduces A-DL-IID post-drift FPR sharply from 29.88% (Static DL-IID) to 16.04% (−13.84 pp across 10 seeds) while lifting Accuracy from 85.50% to 89.66%."
    )
    if inline:
        emit_figure(doc, 4, embed=True)

    doc.add_h2("3.4. Operational latency and resource footprint analyses")
    doc.add_para(
        "Table 13 and Figure 9 present isolated warm-up-stabilized latency measurements across all nine pipeline components on Apple M1 Pro ARM64 hardware. Pure single-flow INT8 inference requires 0.40 ms (median 0.36 ms, p95 0.57 ms; 2,509 flows/s), and batched INT8 inference across an entire N = 1,500 window completes in just 10.58 ms (0.0071 ms/flow; 141,726 flows/s). Extracting 128-dimensional FP32 embeddings requires 8.81 ms, PSI computation 15.90 ms, unbiased RBF-kernel MMD 12.41 ms, and predictive entropy just 0.04 ms. By comparison, SciPy's per-feature two-sample KS loop across 42 features consumes 74.40 ms."
    )
    doc.add_para(
        "Crucially, while the arithmetic sum of the six isolated inline and monitoring stages is 122.14 ms, sequential end-to-end window execution measures 231.71 ms (0.1545 ms/flow; 6,474 flows/s). This ≈109.6 ms overhead exposes CPU thread-pool contention (OpenMP/GCD synchronization) when PyTorch tensor kernels and SciPy statistical routines alternate within a single process. Offloading drift monitoring to an asynchronous telemetry thread—or substituting KS with PSI and entropy in latency-critical GBDT deployments—immediately insulates the 0.40 ms single-flow classification path. When adaptation triggers, shadow FP32 fine-tuning (B = 300, 6 epochs) completes in 281.91 ms, and dynamic INT8 re-quantization plus atomic swap into the active inference slot requires only 6.62 ms (288.52 ms total background adaptation)."
    )
    if inline:
        emit_table(doc, 13)
        emit_figure(doc, 9, embed=True)

    doc.add_h2("3.5. Sensitivity, ablation, and explainability analyses")
    doc.add_para(
        "**Ablation 1 — Drift detector complementarity (Table 10, Figure 6):** Across 200 runs (5 seeds × 5 scenarios), every standalone unsupervised statistic exhibits a decisive failure mode on at least one realistic regime. Both KS_Only and PSI_Only completely miss UNSW Official Shift (0.0 triggers across all 5 seeds; 84.74% vs. 89.55% for Hybrid_LF, −4.82 pp, p = 0.0004), and MMD_Only misses 4 of 5 UNSW Official seeds (85.68%, −3.87 pp, p = 0.0078). Conversely, Entropy_Only detects UNSW Official Shift cleanly (89.60%) yet misses shifts on UNSW Sudden Covariate (75.47%, 0.6 triggers), UNSW Pure Unseen (93.88%, p = 0.0183), and CICIDS2017 (51.56%, 0.8 triggers). Supervised Oracle_ADWIN misses UNSW Pure Unseen entirely (0.0 triggers, −1.47 pp, p = 0.0006), whereas Periodic_K4 wastes 1,200 labels on stationary traffic and degrades stationary Macro-F1 (−0.52 pp, p = 0.0033). Hybrid_LF is the sole label-free configuration achieving consistent coverage across all five regimes with 0.0% stationary FAR, though MMD_Only edges Hybrid_LF non-significantly on CICIDS2017 (57.61% vs. 56.00%, p = 0.240)."
    )
    if inline:
        emit_table(doc, 10)
        emit_figure(doc, 6, embed=True)
    doc.add_para(
        "**Ablation 2 — Unconfounded component isolation and negative GA pruning finding (Table 11, Figure 7):** Isolating experience replay (Full vs. No_Replay_KeepProx across 5 seeds) confirms real gains under covariate shift (+1.27 pp, 5/5 wins, p = 0.0258) and recurring regimes (+1.65 pp, 5/5 wins, p = 0.0623, cutting recurring forgetting from 0.70% to 0.43%), while offering no advantage on permanent one-way UNSW Official shift (−0.15 pp, NS). Removing proximal L2 regularization (KeepReplay_NoProx, λ = 0) alters Macro-F1 by less than 0.1 pp across all three regimes (−0.02 to +0.09 pp, all p ≥ 0.17), demonstrating that proximal anchoring at λ = 10^-3^ is statistically redundant once class-balanced replay is active. Uncertainty-stratified querying provides at most a small, non-significant edge over uniform random querying at B = 300 (0.00 to +0.54 pp, all p ≥ 0.055), though it lowers recurring forgetting (0.43% vs. 1.15%). Zero-label high-confidence pseudo-labeling (τ~pseudo~ = 0.90) loses on 5/5 seeds in all three scenarios and collapses severely under covariate shift (69.79 ± 24.36%) due to confirmation bias on miscalibrated logits. Budget sensitivity confirms monotonic improvement from B = 100 (86.76–88.42%) to B = 300 (88.87–90.06%), with diminishing returns at B = 600 (+0.91 pp on UNSW Official, p = 0.0208; +0.14–0.30 pp NS elsewhere). Finally, across all 8 scenarios and 10 seeds (Figure 7b), static GA wrapper feature pruning (Static DL-IID + GA, retaining 9 features on UNSW Full, 8 on UNSW Known, and 30 on CICIDS2017) underperforms full-feature Static DL-IID in every single regime (−0.16 to −13.74 pp, including −6.45 pp on CICIDS2017 and −13.74 pp on sudden covariate shift)."
    )
    if inline:
        emit_table(doc, 11)
        emit_figure(doc, 7, embed=True)
    doc.add_para(
        "**Ablation 3 — Controlled 100-flow explainability audit (Table 12, Figure 8):** Auditing Static and Adapted INT8 models on identical 100-flow post-drift panels and identical ref_cal[:1000] backgrounds across 3 seeds reveals two complementary insights. First, selective adaptation preserves each explainer's internal feature-importance hierarchy with high rank stability for both LIME (Spearman ρ = 0.963 on UNSW Official, 0.953 on UNSW Sudden; centered Pearson r = 0.991–0.992) and KernelSHAP (ρ = 0.936 and 0.910; r = 0.961–0.989), anchored consistently on meaningful network-header and state-tracking features (dttl, sttl, ct_state_ttl, swin, and is_sm_ips_ports). Moreover, Top-5 deletion faithfulness strengthens after adaptation for both explainers (LIME: 0.127 → 0.215 on Official, 0.198 → 0.291 on Sudden; KernelSHAP: 0.227 → 0.246 and 0.212 → 0.299), confirming that updates refine genuine security features rather than spurious correlations. Second, however, LIME and KernelSHAP exhibit weak-to-moderate agreement with each other on the exact same adapted model and flows (Spearman ρ = 0.412 on Official, 0.384 on Sudden; Top-10 Jaccard = 0.470–0.508), reflecting structural differences between discretized local linear perturbations and Shapley coalition averages. Because explaining 100 flows takes 6.5–11.6 s (LIME) or 19.1–23.4 s (KernelSHAP), post-hoc XAI belongs strictly in asynchronous SOC triage rather than inline packet forwarding."
    )
    if inline:
        emit_table(doc, 12)
        emit_figure(doc, 8, embed=True)

    # =========================================================================
    # 4. DISCUSSION
    # =========================================================================
    doc.add_h1("4. Discussion")
    doc.add_para(
        "The empirical evidence presented in Section 3 reshapes practical design guidance for drift-resilient lightweight NIDS in four concrete ways. First, decoupling drift monitoring and replay adaptation from the underlying classifier allows security engineers to select the model backbone explicitly along the size–labels–accuracy Pareto frontier. Where gateway memory is strictly constrained below 160 KB or discrete-shift annotation budgets must be minimized (300 labels), A-DL-IID (132.7–150.7 KB) provides reliable recovery over static neural baselines, closes ADWIN's blind spot on pure unseen attacks, and executes atomic model swaps in 6.62 ms. Where 170–410 KB is available and heterogeneous tabular shifts dominate, plugging XGBoost or LightGBM into our exact same label-free monitor and replay buffer yields +2.9 to +8.7 pp higher Macro-F1 while eliminating neural embedding extraction overhead."
    )
    doc.add_para(
        "Second, our controlled negative finding on static GA feature pruning challenges a common assumption in lightweight IDS design [1,5,9]. Under stationary splits, pruning from 42 to 9 features saved 16–24 KB with minimal accuracy loss; under non-stationary traffic, however, removing correlated features stripped away the redundancy needed to absorb feature-specific covariate shift, costing up to 13.74 pp of Macro-F1. Retaining full standardized flow features is overwhelmingly preferable whenever traffic distributions evolve. Third, our unconfounded component ablations indicate that engineering complexity should be concentrated on stationary-calibrated hybrid triggering and class-balanced experience replay rather than proximal weight-anchoring penalties (λ = 10^-3^ had <0.1 pp impact) or unsafe zero-label pseudo-labeling. Fourth, our isolated latency breakdown and controlled XAI audit highlight two architectural imperatives: windowed statistical drift checks (particularly KS loops prone to CPU thread contention) and post-hoc explanation generation must execute on asynchronous monitoring/SOC threads decoupled from inline packet classification, and SOC analysts should treat LIME and KernelSHAP feature rankings as complementary local diagnostics rather than interchangeable ground truth."
    )
    doc.add_para(
        "**Limitations and threats to validity:** Six clear scope boundaries govern how these findings should be interpreted and extended. (1) *Enterprise versus native IoT telemetry:* UNSW-NB15 and CICIDS2017 are enterprise and general network-flow benchmarks; native IoT protocol telemetry (e.g., MQTT, CoAP, Zigbee, or Modbus in TON_IoT or Edge-IIoTset) was not evaluated in this study and remains an essential external-validity extension. (2) *Workstation versus low-power edge hardware:* All latency measurements were gathered on an Apple M1 Pro ARM64 CPU rather than physical low-power gateways (such as Raspberry Pi or Jetson Nano nodes), where absolute millisecond budgets will scale higher and require direct hardware-in-the-loop profiling. (3) *Binary versus multi-class minority tracking:* Our benchmark evaluates binary intrusion classification, where sparse attack families already exhibit elevated FNR (52.2–55.0% on Thursday WebAttacks; 74.4–100% on Friday PortScan); multi-class 10-family tracking under five-way disjoint splits warrants dedicated investigation. (4) *Immediate oracle labeling assumption:* Queried labels (B = 300) are assumed to arrive accurately before the subsequent window begins; real SOC operations involve analyst latency and label noise that should be modeled explicitly in future work. (5) *Adversarial drift evasion:* Stationary-calibrated monitors defend against natural and operational shifts rather than adaptive adversaries intentionally throttling drift velocity below alarm bounds. (6) *Benchmark artifacts and GA mask reuse:* Although 100/100 runtime certificates guarantee zero record-level overlap across all splits and stream windows, raw public CSVs contain known flow-extraction quirks and identical feature tuples [39,41]. Additionally, GA feature masks for the Static DL-IID + GA baseline were selected on seed 42's isolated train/val split and reused across seeds 100–909; because GA pruning consistently underperformed full-feature baselines, this choice cannot inflate any proposed-method metric."
    )

    # =========================================================================
    # 5. CONCLUSION
    # =========================================================================
    doc.add_h1("5. Conclusion")
    doc.add_para(
        "This paper presented a model-agnostic, label-free hybrid drift-monitoring and selective-adaptation framework for lightweight network intrusion detection and evaluated it across 1,287 zero-leakage prequential runs on UNSW-NB15 and CICIDS2017. Rather than advancing a single classifier as universally optimal, our multi-seed evidence establishes a transparent size–labels–accuracy Pareto frontier: pairing stationary-calibrated hybrid monitoring (KS, PSI, MMD^2^, and predictive entropy) with bounded uncertainty-stratified querying (B = 300) and class-balanced experience replay eliminates single-detector blind spots at 0.0% stationary false alarms across both quantized neural (A-DL-IID, 132.7–150.7 KB, 6.62 ms atomic swap) and gradient-boosted tree (Adaptive XGBoost, 170.8–250.8 KB; Adaptive LightGBM, 379.3–408.4 KB) backbones. Equally valuable, our unconfounded ablations contribute concrete negative design lessons regarding static GA feature pruning, zero-label pseudo-labeling collapse, redundant proximal L2 regularization, inline CPU thread contention, and LIME-versus-KernelSHAP rank disagreement. Future work will extend this leakage-free harness to native IoT protocol benchmarks, physical low-power ARM edge gateways, multi-class minority-attack tracking, and delayed or noisy SOC labeling workflows."
    )

    # =========================================================================
    # MANDATORY ELSEVIER BACK-MATTER DECLARATIONS
    # =========================================================================
    doc.add_h1("CRediT authorship contribution statement")
    doc.add_para(
        "**[Author 1 Full Name]:** Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing – original draft, Visualization. **[Author 2 Full Name]:** Supervision, Methodology, Validation, Writing – review & editing. **[Author 3 Full Name]:** Resources, Writing – review & editing. *(Edit to retain only contributions actually performed.)*"
    )

    doc.add_h1("Funding")
    doc.add_para(
        "This research received no specific grant from any funding agency in the public, commercial, or not-for-profit sectors. *(Replace with sponsor name and grant number if applicable.)*"
    )

    doc.add_h1("Declaration of competing interest")
    doc.add_para(
        "The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper."
    )

    doc.add_h1("Data availability")
    doc.add_para(
        "Both network-traffic benchmarks are publicly available from their original institutional repositories: UNSW-NB15 (Australian Centre for Cyber Security, UNSW Canberra: https://research.unsw.edu.au/projects/unsw-nb15-dataset) and CICIDS2017 (Canadian Institute for Cybersecurity, University of New Brunswick: https://www.unb.ca/cic/datasets/ids-2017.html). All source code, five-way zero-leakage split scripts, experiment manifests, statistical test matrices, publication table and figure generators, and four executable Jupyter / Google Colab notebooks are openly available at https://github.com/aravindjey/A-DL-IID."
    )

    doc.add_h1("Ethics statement")
    doc.add_para(
        "This study analyzes exclusively public, anonymized network-traffic benchmark datasets (UNSW-NB15 and CICIDS2017) containing no human-subject, clinical, or personally identifiable information. Institutional review board approval and informed consent were therefore not required."
    )

    doc.add_h1("Acknowledgements")
    doc.add_para(
        "[Optional: Acknowledge colleagues, faculty mentors, or institutional computing resources that supported this research without meeting authorship criteria.]"
    )

    # =========================================================================
    # REFERENCES (ALL 50 VERIFIED)
    # =========================================================================
    doc.add_h1("References", page_break_before=True)
    for ref in _load_references():
        doc.add_reference(ref)

    # =========================================================================
    # TABLES & FIGURE CAPTIONS (BACK OF PAPER ONLY FOR SEPARATE-FIGURE PORTAL EDITION)
    # =========================================================================
    if not inline:
        doc.add_h1("Tables", page_break_before=True)
        for tnum in range(1, 14):
            emit_table(doc, tnum)

        doc.add_h1("Figure captions", page_break_before=True)
        for fnum in range(1, 10):
            emit_figure(doc, fnum, embed=False)

    # =========================================================================
    # HIGHLIGHTS (ELSEVIER REQUIREMENT: 3-5 BULLETS, EACH <= 85 CHARACTERS)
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
