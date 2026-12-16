"""Generate authentic, publication-grade Elsevier manuscripts (.docx and .md)
modelled directly after published ScienceDirect articles (e.g., Elsevier
*Internet of Things* / *Computers and Electrical Engineering*):

  - Authentic Page 1 layout: 'Research article' label, clean serif Title,
    authors with lowercase italic affiliation letters, and iconic two-column
    ARTICLE INFO (stacked Keywords) | ABSTRACT block framed by crisp black rules
  - First-line-indented justified serif body prose (10pt Times New Roman, 1.15x)
    with zero bullet-list dumps, explicit Research Questions (RQ1-RQ3), and
    measured, deeply humanised scholarly narrative
  - Bold black Level-1 headings ('1. Introduction') and bold-italic Level-2
    headings ('2.1. ...'), matching published Elsevier typography
  - Pure black-and-white booktabs tables ('Table X' bold on line 1, caption on
    line 2, crisp horizontal rules, zero heavy color fills, italic 'Note:' below)
  - Running split header ('[Author 1] et al.' left | journal line right) and
    centered page numbers (suppressed on Page 1 via <w:titlePg/>)
  - Formal Algorithm 1 box, 11 right-numbered equations, 13 editable tables,
    9 high-DPI 300-DPI figures, all 50 verified references, CRediT, Competing
    Interest, Data Availability, Funding, Acknowledgements, and Highlights

Outputs:
  - research/publication/A_DL_IID_Elsevier_Manuscript_WITH_FIGURES.docx  (inline figures & tables)
  - research/publication/A_DL_IID_Elsevier_Manuscript.docx               (separate-figure portal copy)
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
# Authentic Elsevier ScienceDirect OOXML parts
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

# Classic Elsevier running header: left author short name, right journal/article title
HEADER1_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:tbl>
    <w:tblPr>
      <w:tblW w:w="9360" w:type="dxa"/>
      <w:tblBorders>
        <w:top w:val="none"/><w:bottom w:val="none"/><w:left w:val="none"/>
        <w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>
      </w:tblBorders>
    </w:tblPr>
    <w:tblGrid><w:gridCol w:w="3200"/><w:gridCol w:w="6160"/></w:tblGrid>
    <w:tr>
      <w:tc>
        <w:tcPr><w:tcW w:w="3200" w:type="dxa"/></w:tcPr>
        <w:p><w:pPr><w:jc w:val="left"/><w:spacing w:after="0"/></w:pPr>
          <w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/><w:i/><w:sz w:val="17"/><w:szCs w:val="17"/><w:color w:val="333333"/></w:rPr><w:t>[Author 1] et al.</w:t></w:r>
        </w:p>
      </w:tc>
      <w:tc>
        <w:tcPr><w:tcW w:w="6160" w:type="dxa"/></w:tcPr>
        <w:p><w:pPr><w:jc w:val="right"/><w:spacing w:after="0"/></w:pPr>
          <w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/><w:i/><w:sz w:val="17"/><w:szCs w:val="17"/><w:color w:val="333333"/></w:rPr><w:t>Computers and Electrical Engineering (Manuscript Draft)</w:t></w:r>
        </w:p>
      </w:tc>
    </w:tr>
  </w:tbl>
</w:hdr>
"""

FOOTER1_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:p>
    <w:pPr><w:jc w:val="center"/><w:spacing w:before="40" w:after="0"/></w:pPr>
    <w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/><w:sz w:val="18"/><w:szCs w:val="18"/><w:color w:val="222222"/></w:rPr><w:fldChar w:fldCharType="begin"/></w:r>
    <w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/><w:sz w:val="18"/><w:szCs w:val="18"/><w:color w:val="222222"/></w:rPr><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>
    <w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/><w:sz w:val="18"/><w:szCs w:val="18"/><w:color w:val="222222"/></w:rPr><w:fldChar w:fldCharType="separate"/></w:r>
    <w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/><w:sz w:val="18"/><w:szCs w:val="18"/><w:color w:val="222222"/></w:rPr><w:t>1</w:t></w:r>
    <w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/><w:sz w:val="18"/><w:szCs w:val="18"/><w:color w:val="222222"/></w:rPr><w:fldChar w:fldCharType="end"/></w:r>
  </w:p>
</w:ftr>
"""

STYLES_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:docDefaults>
    <w:rPrDefault>
      <w:rPr>
        <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>
        <w:sz w:val="20"/>
        <w:szCs w:val="20"/>
        <w:color w:val="111111"/>
      </w:rPr>
    </w:rPrDefault>
    <w:pPrDefault>
      <w:pPr>
        <w:spacing w:after="60" w:line="268" w:lineRule="auto"/>
      </w:pPr>
    </w:pPrDefault>
  </w:docDefaults>

  <w:style w:type="paragraph" w:default="1" w:styleId="Normal">
    <w:name w:val="Normal"/>
    <w:pPr>
      <w:jc w:val="both"/>
      <w:spacing w:after="60" w:line="268" w:lineRule="auto"/>
    </w:pPr>
  </w:style>

  <w:style w:type="paragraph" w:styleId="Heading1">
    <w:name w:val="heading 1"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr>
      <w:keepNext/>
      <w:jc w:val="left"/>
      <w:spacing w:before="240" w:after="90" w:line="250" w:lineRule="auto"/>
      <w:outlineLvl w:val="0"/>
    </w:pPr>
    <w:rPr>
      <w:b/>
      <w:sz w:val="22"/>
      <w:szCs w:val="22"/>
      <w:color w:val="000000"/>
    </w:rPr>
  </w:style>

  <w:style w:type="paragraph" w:styleId="Heading2">
    <w:name w:val="heading 2"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr>
      <w:keepNext/>
      <w:jc w:val="left"/>
      <w:spacing w:before="180" w:after="70" w:line="250" w:lineRule="auto"/>
      <w:outlineLvl w:val="1"/>
    </w:pPr>
    <w:rPr>
      <w:i/>
      <w:b/>
      <w:sz w:val="20"/>
      <w:szCs w:val="20"/>
      <w:color w:val="000000"/>
    </w:rPr>
  </w:style>

  <w:style w:type="paragraph" w:styleId="Reference">
    <w:name w:val="Reference"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr>
      <w:jc w:val="both"/>
      <w:ind w:left="360" w:hanging="360"/>
      <w:spacing w:after="45" w:line="228" w:lineRule="auto"/>
    </w:pPr>
    <w:rPr>
      <w:sz w:val="17"/>
      <w:szCs w:val="17"/>
      <w:color w:val="111111"/>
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
    """Builds authentic Elsevier ScienceDirect-styled Word (.docx) + matching Markdown (.md)."""

    def __init__(self) -> None:
        self.blocks: list[str] = []
        self.md_lines: list[str] = []
        self.images: list[tuple[str, str, bytes]] = []
        self._first_para_after_heading = True

    def _to_md(self, text: str) -> str:
        t = re.sub(r"\^([^^]+)\^", r"<sup>\1</sup>", text)
        t = re.sub(r"~([^~]+)~", r"<sub>\1</sub>", t)
        return t

    def add_elsevier_masthead(
        self,
        title: str,
        authors_markup: str,
        affil_markup: str,
        corresp_markup: str,
        keywords: list[str],
        abstract_text: str,
    ) -> None:
        """Iconic Page-1 Elsevier layout: Research article label, serif Title, Authors,
        and 2-column ARTICLE INFO (stacked Keywords) | ABSTRACT block framed by crisp black rules."""
        # Top subtle journal / article-type bar
        self.blocks.append(
            '<w:p><w:pPr><w:jc w:val="left"/><w:pBdr><w:bottom w:val="single" w:sz="4" w:space="6" w:color="444444"/></w:pBdr>'
            '<w:spacing w:before="0" w:after="160"/></w:pPr>'
            '<w:r><w:rPr><w:sz w:val="18"/><w:color w:val="444444"/></w:rPr><w:t>Research article</w:t></w:r></w:p>'
        )
        # Clean classic serif black title (left-aligned, matching published Elsevier PDF)
        self.blocks.append(
            '<w:p><w:pPr><w:jc w:val="left"/><w:spacing w:before="0" w:after="140" w:line="290" w:lineRule="auto"/></w:pPr>'
            f'{_runs_from_inline(title, base_sz=32, base_bold=False, color="000000")}</w:p>'
        )
        # Authors line
        self.blocks.append(
            '<w:p><w:pPr><w:jc w:val="left"/><w:spacing w:after="60"/></w:pPr>'
            f'{_runs_from_inline(authors_markup, base_sz=22, color="000000")}</w:p>'
        )
        # Affiliation line
        self.blocks.append(
            '<w:p><w:pPr><w:jc w:val="left"/><w:spacing w:after="45"/></w:pPr>'
            f'{_runs_from_inline(affil_markup, base_sz=17, base_italic=True, color="222222")}</w:p>'
        )
        # Corresponding author line
        self.blocks.append(
            '<w:p><w:pPr><w:jc w:val="left"/><w:spacing w:after="180"/></w:pPr>'
            f'{_runs_from_inline(corresp_markup, base_sz=17, color="333333")}</w:p>'
        )

        # Iconic 2-column ARTICLE INFO | ABSTRACT table with top/bottom crisp black rules
        kw_paras = (
            '<w:p><w:pPr><w:jc w:val="left"/><w:spacing w:before="40" w:after="40"/></w:pPr>'
            '<w:r><w:rPr><w:i/><w:sz w:val="17"/><w:color w:val="000000"/></w:rPr><w:t>Keywords:</w:t></w:r></w:p>'
            + "".join(
                '<w:p><w:pPr><w:jc w:val="left"/><w:spacing w:after="20" w:line="216" w:lineRule="auto"/></w:pPr>'
                f'<w:r><w:rPr><w:sz w:val="17"/><w:color w:val="111111"/></w:rPr><w:t>{escape(k)}</w:t></w:r></w:p>'
                for k in keywords
            )
        )
        info_tbl = (
            "<w:tbl><w:tblPr>"
            '<w:tblW w:w="9360" w:type="dxa"/>'
            "<w:tblBorders>"
            '<w:top w:val="none"/><w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
            '<w:left w:val="none"/><w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
            "</w:tblBorders>"
            '<w:tblCellMar><w:top w:w="60" w:type="dxa"/><w:bottom w:w="100" w:type="dxa"/>'
            '<w:left w:w="0" w:type="dxa"/><w:right w:w="160" w:type="dxa"/></w:tblCellMar>'
            "</w:tblPr>"
            '<w:tblGrid><w:gridCol w:w="2500"/><w:gridCol w:w="6860"/></w:tblGrid>'
            # Sub-header row with spaced small-caps labels and top/bottom hairline rules
            "<w:tr><w:trPr><w:cantSplit/></w:trPr>"
            '<w:tc><w:tcPr><w:tcW w:w="2500" w:type="dxa"/>'
            '<w:tcBorders><w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/></w:tcBorders></w:tcPr>'
            '<w:p><w:pPr><w:jc w:val="left"/><w:spacing w:after="30"/></w:pPr>'
            '<w:r><w:rPr><w:sz w:val="16"/><w:color w:val="111111"/></w:rPr><w:t>A R T I C L E   I N F O</w:t></w:r></w:p></w:tc>'
            '<w:tc><w:tcPr><w:tcW w:w="6860" w:type="dxa"/>'
            '<w:tcBorders><w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/></w:tcBorders></w:tcPr>'
            '<w:p><w:pPr><w:jc w:val="left"/><w:spacing w:after="30"/></w:pPr>'
            '<w:r><w:rPr><w:sz w:val="16"/><w:color w:val="111111"/></w:rPr><w:t>A B S T R A C T</w:t></w:r></w:p></w:tc>'
            "</w:tr>"
            # Content row
            "<w:tr>"
            f'<w:tc><w:tcPr><w:tcW w:w="2500" w:type="dxa"/><w:vAlign w:val="top"/></w:tcPr>{kw_paras}</w:tc>'
            '<w:tc><w:tcPr><w:tcW w:w="6860" w:type="dxa"/><w:vAlign w:val="top"/></w:tcPr>'
            '<w:p><w:pPr><w:jc w:val="both"/><w:spacing w:before="40" w:after="40" w:line="240" w:lineRule="auto"/></w:pPr>'
            f'{_runs_from_inline(abstract_text, base_sz=18, color="111111")}</w:p></w:tc>'
            "</w:tr></w:tbl>"
            '<w:p><w:pPr><w:spacing w:after="140"/></w:pPr></w:p>'
        )
        self.blocks.append(info_tbl)
        self._first_para_after_heading = True

        self.md_lines.append(f"# {self._to_md(title)}\n")
        self.md_lines.append(f"{self._to_md(authors_markup)}  ")
        self.md_lines.append(f"*{self._to_md(affil_markup)}*  ")
        self.md_lines.append(f"{self._to_md(corresp_markup)}\n")
        self.md_lines.append("## Abstract\n")
        self.md_lines.append(f"{self._to_md(abstract_text)}\n")
        self.md_lines.append(f"**Keywords:** {'; '.join(keywords)}\n")

    def add_h1(self, text: str, page_break_before: bool = False) -> None:
        pb = "<w:pageBreakBefore/>" if page_break_before else ""
        self.blocks.append(
            f'<w:p><w:pPr><w:pStyle w:val="Heading1"/>{pb}</w:pPr>'
            f'{_runs_from_inline(text, base_sz=22, base_bold=True, color="000000")}</w:p>'
        )
        self._first_para_after_heading = True
        self.md_lines.append(f"\n## {self._to_md(text)}\n")

    def add_h2(self, text: str) -> None:
        self.blocks.append(
            '<w:p><w:pPr><w:pStyle w:val="Heading2"/></w:pPr>'
            f'{_runs_from_inline(text, base_sz=20, base_bold=True, base_italic=True, color="000000")}</w:p>'
        )
        self._first_para_after_heading = True
        self.md_lines.append(f"\n### {self._to_md(text)}\n")

    def add_para(self, text: str, jc: str = "both", space_after: int = 60, no_indent: bool = False) -> None:
        """Classic Elsevier body paragraph: flush-left first paragraph after heading, 0.22-in first-line indent on subsequent paragraphs."""
        use_indent = (not self._first_para_after_heading) and (not no_indent) and (jc == "both")
        ind = '<w:ind w:firstLine="320"/>' if use_indent else ""
        self.blocks.append(
            f'<w:p><w:pPr><w:jc w:val="{jc}"/>{ind}<w:spacing w:after="{space_after}" w:line="268" w:lineRule="auto"/></w:pPr>'
            f'{_runs_from_inline(text, base_sz=20)}</w:p>'
        )
        self._first_para_after_heading = False
        self.md_lines.append(f"{self._to_md(text)}\n")

    def add_rq_line(self, label: str, text: str) -> None:
        """Clean italicized Research Question callout matching published Elsevier papers (e.g., Page 2 of Li et al., 2026)."""
        self.blocks.append(
            '<w:p><w:pPr><w:jc w:val="both"/><w:ind w:left="320" w:right="200"/>'
            '<w:spacing w:before="50" w:after="55" w:line="256" w:lineRule="auto"/></w:pPr>'
            f'{_runs_from_inline(f"**{label}:** *{text}*", base_sz=19, color="111111")}</w:p>'
        )
        self._first_para_after_heading = True
        self.md_lines.append(f"> **{label}:** *{self._to_md(text)}*\n")

    def add_bullet(self, text: str, prefix: str = "• ") -> None:
        self.blocks.append(
            '<w:p><w:pPr><w:jc w:val="both"/><w:ind w:left="380" w:hanging="220"/>'
            '<w:spacing w:after="65" w:line="258" w:lineRule="auto"/></w:pPr>'
            f'<w:r><w:rPr><w:sz w:val="20"/></w:rPr><w:t xml:space="preserve">{escape(prefix)}</w:t></w:r>'
            f'{_runs_from_inline(text, base_sz=20)}</w:p>'
        )
        self._first_para_after_heading = True
        self.md_lines.append(f"- {self._to_md(text)}")

    def add_equation(self, eq_text: str, eq_num: str) -> None:
        """Right-numbered display equation matching Elsevier journal typesetting."""
        tbl = (
            "<w:tbl><w:tblPr>"
            '<w:tblW w:w="9360" w:type="dxa"/>'
            "<w:tblBorders>"
            '<w:top w:val="none"/><w:bottom w:val="none"/><w:left w:val="none"/>'
            '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
            "</w:tblBorders>"
            '<w:tblCellMar><w:top w:w="36" w:type="dxa"/><w:bottom w:w="36" w:type="dxa"/>'
            '<w:left w:w="40" w:type="dxa"/><w:right w:w="40" w:type="dxa"/></w:tblCellMar>'
            "</w:tblPr>"
            '<w:tblGrid><w:gridCol w:w="8460"/><w:gridCol w:w="900"/></w:tblGrid>'
            "<w:tr><w:trPr><w:cantSplit/></w:trPr>"
            '<w:tc><w:tcPr><w:tcW w:w="8460" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
            '<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:after="0" w:line="240" w:lineRule="auto"/></w:pPr>'
            f'{_runs_from_inline(eq_text, base_sz=19, color="000000")}</w:p></w:tc>'
            '<w:tc><w:tcPr><w:tcW w:w="900" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
            '<w:p><w:pPr><w:jc w:val="right"/><w:spacing w:after="0" w:line="240" w:lineRule="auto"/></w:pPr>'
            f'<w:r><w:rPr><w:sz w:val="19"/><w:color w:val="000000"/></w:rPr><w:t>({escape(eq_num)})</w:t></w:r>'
            "</w:p></w:tc>"
            "</w:tr></w:tbl>"
            '<w:p><w:pPr><w:spacing w:after="40"/></w:pPr></w:p>'
        )
        self.blocks.append(tbl)
        self._first_para_after_heading = True
        self.md_lines.append(f"> {self._to_md(eq_text)}   ({eq_num})\n")

    def add_algorithm(self, title: str, io_lines: list[tuple[str, str]], steps: list[tuple[int, str]]) -> None:
        """Pure black-and-white booktabs Algorithm box matching Elsevier typesetting."""
        rows_xml: list[str] = []
        rows_xml.append(
            "<w:tr><w:trPr><w:cantSplit/></w:trPr><w:tc>"
            '<w:tcPr><w:tcW w:w="9360" w:type="dxa"/>'
            '<w:tcBorders><w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
            '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/></w:tcBorders></w:tcPr>'
            '<w:p><w:pPr><w:jc w:val="left"/><w:spacing w:before="30" w:after="30" w:line="230" w:lineRule="auto"/></w:pPr>'
            f'{_runs_from_inline(title, base_sz=19, base_bold=True, color="000000")}</w:p></w:tc></w:tr>'
        )
        body_paras: list[str] = []
        for lbl, desc in io_lines:
            body_paras.append(
                '<w:p><w:pPr><w:jc w:val="left"/><w:spacing w:after="35" w:line="224" w:lineRule="auto"/></w:pPr>'
                f'{_runs_from_inline(f"**{lbl}:** {desc}", base_sz=18)}</w:p>'
            )
        for idx, (indent, step_txt) in enumerate(steps, 1):
            left_twips = 340 + indent * 240
            body_paras.append(
                f'<w:p><w:pPr><w:jc w:val="left"/><w:ind w:left="{left_twips}" w:hanging="280"/>'
                '<w:spacing w:after="30" w:line="222" w:lineRule="auto"/></w:pPr>'
                f'<w:r><w:rPr><w:sz w:val="17"/><w:color w:val="444444"/></w:rPr><w:t xml:space="preserve">{idx:2d}:  </w:t></w:r>'
                f'{_runs_from_inline(step_txt, base_sz=18)}</w:p>'
            )
        rows_xml.append(
            "<w:tr><w:tc>"
            '<w:tcPr><w:tcW w:w="9360" w:type="dxa"/>'
            '<w:tcBorders><w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/></w:tcBorders></w:tcPr>'
            f"{''.join(body_paras)}</w:tc></w:tr>"
        )
        tbl = (
            "<w:tbl><w:tblPr>"
            '<w:tblW w:w="9360" w:type="dxa"/>'
            "<w:tblBorders>"
            '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/><w:insideH w:val="none"/>'
            "</w:tblBorders>"
            '<w:tblCellMar><w:top w:w="60" w:type="dxa"/><w:bottom w:w="60" w:type="dxa"/>'
            '<w:left w:w="80" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tblCellMar>'
            "</w:tblPr>"
            '<w:tblGrid><w:gridCol w:w="9360"/></w:tblGrid>'
            f"{''.join(rows_xml)}</w:tbl>"
            '<w:p><w:pPr><w:spacing w:after="100"/></w:pPr></w:p>'
        )
        self.blocks.append(tbl)
        self._first_para_after_heading = True

        self.md_lines.append(f"\n**{self._to_md(title)}**")
        for lbl, desc in io_lines:
            self.md_lines.append(f"- **{lbl}:** {self._to_md(desc)}")
        for idx, (indent, step_txt) in enumerate(steps, 1):
            self.md_lines.append(f"  {idx}. {'  ' * indent}{self._to_md(step_txt)}")
        self.md_lines.append("")

    def add_reference(self, ref_text: str) -> None:
        self.blocks.append(
            f'<w:p><w:pPr><w:pStyle w:val="Reference"/></w:pPr>{_runs_from_inline(ref_text, base_sz=17)}</w:p>'
        )
        self.md_lines.append(f"{self._to_md(ref_text)}\n")

    def add_table(
        self,
        caption: str,
        headers: list[str],
        rows: list[list[str]],
        footnote: str | None = None,
        font_half_pt: int = 15,
        col_fracs: list[float] | None = None,
        left_align_cols: set[int] | None = None,
    ) -> None:
        """Pure Elsevier ScienceDirect booktabs table:
        Line 1: bold 'Table X'
        Line 2: regular caption text
        Crisp black top/header/bottom rules, NO shaded cells, NO vertical lines, italic 'Note:' below.
        """
        m = re.match(r"^(Table\s+\d+|TABLE\s+\d+)\.?\s*(.*)$", caption)
        if m:
            lbl, desc = m.group(1), m.group(2)
            self.blocks.append(
                '<w:p><w:pPr><w:keepNext/><w:jc w:val="left"/><w:spacing w:before="180" w:after="10" w:line="220" w:lineRule="auto"/></w:pPr>'
                f'{_runs_from_inline(lbl, base_sz=18, base_bold=True, color="000000")}</w:p>'
            )
            self.blocks.append(
                '<w:p><w:pPr><w:keepNext/><w:jc w:val="left"/><w:spacing w:before="0" w:after="55" w:line="220" w:lineRule="auto"/></w:pPr>'
                f'{_runs_from_inline(desc, base_sz=18, color="111111")}</w:p>'
            )
        else:
            self.blocks.append(
                '<w:p><w:pPr><w:keepNext/><w:jc w:val="left"/><w:spacing w:before="180" w:after="55"/></w:pPr>'
                f'{_runs_from_inline(caption, base_sz=18, base_bold=True, color="000000")}</w:p>'
            )

        self.md_lines.append(f"\n**{self._to_md(caption)}**\n")
        self.md_lines.append("| " + " | ".join(self._to_md(h) for h in headers) + " |")
        self.md_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for r in rows:
            self.md_lines.append("| " + " | ".join(self._to_md(c) for c in r) + " |")
        if footnote:
            self.md_lines.append(f"\n*Note: {self._to_md(footnote)}*\n")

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

        # Pure classic Elsevier black booktabs borders (zero fill, zero vertical gridlines)
        tbl_pr = (
            "<w:tblPr>"
            '<w:tblW w:w="9360" w:type="dxa"/>'
            '<w:tblLayout w:type="autofit"/>'
            "<w:tblBorders>"
            '<w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
            '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
            '<w:insideH w:val="single" w:sz="2" w:space="0" w:color="D8D8D8"/>'
            '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
            "</w:tblBorders>"
            "<w:tblCellMar>"
            '<w:top w:w="48" w:type="dxa"/><w:bottom w:w="48" w:type="dxa"/>'
            '<w:left w:w="65" w:type="dxa"/><w:right w:w="65" w:type="dxa"/>'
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
                '<w:tcBorders><w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/></w:tcBorders>'
                '<w:vAlign w:val="center"/></w:tcPr>'
                f'<w:p><w:pPr><w:jc w:val="{jc}"/><w:spacing w:after="0" w:line="210" w:lineRule="auto"/></w:pPr>'
                f'{_runs_from_inline(h, base_sz=font_half_pt, base_bold=True, color="000000")}</w:p>'
                "</w:tc>"
            )
        row_xmls.append("<w:tr><w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>" + "".join(hdr_cells) + "</w:tr>")

        for row in rows:
            cells: list[str] = []
            for idx, val in enumerate(row):
                jc = "left" if idx in left_cols else "center"
                cells.append(
                    "<w:tc>"
                    f'<w:tcPr><w:tcW w:w="{col_widths[idx]}" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
                    f'<w:p><w:pPr><w:jc w:val="{jc}"/><w:spacing w:after="0" w:line="208" w:lineRule="auto"/></w:pPr>'
                    f'{_runs_from_inline(val, base_sz=font_half_pt, color="111111")}</w:p>'
                    "</w:tc>"
                )
            row_xmls.append("<w:tr><w:trPr><w:cantSplit/></w:trPr>" + "".join(cells) + "</w:tr>")

        self.blocks.append(f"<w:tbl>{tbl_pr}{grid}{''.join(row_xmls)}</w:tbl>")

        if footnote:
            self.blocks.append(
                '<w:p><w:pPr><w:jc w:val="both"/><w:spacing w:before="35" w:after="140" w:line="220" w:lineRule="auto"/></w:pPr>'
                f'{_runs_from_inline(f"*Note:* {footnote}", base_sz=16, color="222222")}</w:p>'
            )
        else:
            self.blocks.append('<w:p><w:pPr><w:spacing w:after="110"/></w:pPr></w:p>')
        self._first_para_after_heading = True

    def add_figure_image(self, img_path: Path, alt_name: str, max_width_in: float = 6.2, max_height_in: float = 6.8) -> None:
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
            '<w:p><w:pPr><w:keepNext/><w:jc w:val="center"/><w:spacing w:before="140" w:after="55"/></w:pPr>'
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
            '<w:pgMar w:top="1320" w:right="1440" w:bottom="1320" w:left="1440" w:header="600" w:footer="600" w:gutter="0"/>'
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
# Verified data loaders & reusable table/figure emitters (shared with IEEE)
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
    1: ("fig01_framework_architecture.png", "Fig. 1.", "Architecture of the model-agnostic, label-free drift-monitoring and selective-adaptation framework. The inline path runs test-first inference and stationary-calibrated monitoring without ground-truth labels. When drift is confirmed, the alarm-gated path updates any pluggable lightweight classifier (INT8 DNN-BiLSTM, XGBoost, or LightGBM) using bounded querying (B = 300) and class-balanced replay, while post-hoc explainability audits run strictly offline."),
    2: ("fig02_comparative_macro_f1_ci.png", "Fig. 2.", "Post-drift Macro-F1 (%) with 95% confidence intervals across all 12 models and 8 evaluation scenarios (n = 10 random seeds). Asterisks mark backbones paired with the proposed label-free hybrid monitor and selective replay loop."),
    3: ("fig03_pareto_size_labels_f1.png", "Fig. 3.", "Three-way size, label-budget, and accuracy Pareto frontier across all 12 models: (a) serialized model footprint (KB, log scale) versus mean non-stationary Macro-F1 across the seven drift regimes; (b) mean annotation budget versus mean Macro-F1 across the two natural shifts (CICIDS2017 Multi-Day and UNSW Official Shift)."),
    4: ("fig04_stream_trajectories_natural.png", "Fig. 4.", "Seed-42 prequential Macro-F1 trajectories under natural capture and temporal shifts: (a) UNSW Official Shift and (b) CICIDS2017 Natural Multi-Day, highlighting Thursday WebAttacks minority FNR and the Friday PortScan divergence between neural and tree backbones."),
    5: ("fig05_unseen_deconfounded_and_gradual.png", "Fig. 5.", "Controlled diagnostic drift regimes: (a) de-confounded UNSW Pure Unseen Attacks (zero covariate shift) versus compound UNSW Unseen + Covariate (intensity 0.55; 10-seed means with 95% CIs); (b) UNSW Gradual Covariate confirming zero pre-drift alarms prior to window w = 6 and smooth adaptation across the raised-cosine ramp."),
    6: ("fig06_detector_complementarity_heatmap.png", "Fig. 6.", "Ablation 1 heatmap (5 seeds) showing cross-scenario drift-detector complementarity. Every single-statistic unsupervised monitor suffers at least one clear blind spot, whereas the hybrid label-free monitor covers all five regimes at 0.0% stationary false alarms."),
    7: ("fig07_ablation_components_and_ga.png", "Fig. 7.", "Ablation 2 component isolation and negative feature-selection finding: (a) 5-seed isolation of class-balanced replay, proximal L2 anchoring, query selection, and zero-label pseudo-labeling; (b) 10-seed comparison showing that static GA wrapper pruning lowers Macro-F1 across all 8 scenarios."),
    8: ("fig08_xai_stability_and_faithfulness.png", "Fig. 8.", "Ablation 3 controlled 100-flow explainability audit across 3 seeds: (a) strong within-explainer post-adaptation stability contrasted with low-to-moderate cross-explainer LIME-versus-KernelSHAP rank agreement; (b) Top-5 deletion faithfulness gains after adaptation for both explainers."),
    9: ("fig09_latency_breakdown.png", "Fig. 9.", "Isolated nine-component latency profile on Apple M1 Pro ARM64 CPU: (a) per-window execution (231.71 ms end-to-end, dominated by SciPy KS loops and CPU thread contention); (b) single-flow INT8 inference (0.40 ms) compared with shadow fine-tuning (281.91 ms) and atomic INT8 model swap (6.62 ms)."),
}


def emit_figure(doc: DocxBuilder, num: int, embed: bool = True, ieee_caps: bool = False, max_width_in: float = 6.2) -> None:
    fig_file, fig_lbl, fig_body = FIGURE_SPECS[num]
    if ieee_caps:
        fig_lbl = fig_lbl.replace("Fig.", "FIGURE")
    if embed:
        doc.add_figure_image(FIGS_DIR / fig_file, fig_lbl, max_width_in=max_width_in)
    # Elsevier figure caption: crisp centered/justified 9pt caption with bold 'Fig. X.'
    doc.blocks.append(
        '<w:p><w:pPr><w:jc w:val="both"/><w:spacing w:before="20" w:after="130" w:line="230" w:lineRule="auto"/></w:pPr>'
        f'{_runs_from_inline(f"**{fig_lbl}** {fig_body}", base_sz=18, color="111111")}</w:p>'
    )
    doc._first_para_after_heading = True
    doc.md_lines.append(f"**{fig_lbl}** {doc._to_md(fig_body)}\n")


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
            footnote="Unlike static lightweight detectors or single-backbone continual NIDS, the proposed framework decouples label-free monitoring and replay adaptation from the classifier and audits both neural and tree backbones under strictly disjoint splits.",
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
            footnote="Preprocessors are fitted exclusively on the training split. Unique 64-bit flow identifiers verify zero cross-split overlap and zero inter-window duplication.",
            font_half_pt=14,
        )
    elif num == 6:
        h, r = _load_csv("table02_comparative_macro_f1.csv")
        doc.add_table(
            _cap("Table 6. Post-drift Macro-F1 (%) across 12 models and 8 evaluation scenarios (10 random seeds, Mean ± SD)."),
            h, r,
            footnote="Adaptive LightGBM and Adaptive XGBoost achieve the highest Macro-F1 on heterogeneous multi-day and official capture shifts, while A-DL-IID leads or ties on unseen-attack streams at 132.7–150.7 KB.",
            font_half_pt=14,
        )
    elif num == 7:
        doc.add_table(
            _cap("Table 7. Multi-metric post-drift detection performance (10-seed means, %) comparing Accuracy, Macro-F1, Attack Recall (TPR), FPR, and FNR on primary natural, unseen-attack, and stationary regimes."),
            ["Scenario", "Model", "Accuracy (%)", "Macro-F1 (%)", "Attack Recall (%)", "FPR (%)", "FNR (%)"],
            _build_multi_metric_rows(),
            footnote="Attack Recall (TPR) = 100% − FNR. On imbalanced CICIDS2017 traffic, static neural models retain 76.4% raw Accuracy while missing 67.5% of attacks; adaptive backbones improve Accuracy, Macro-F1, and Recall simultaneously.",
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
            _cap("Table 9. Selected paired statistical hypothesis tests (A-DL-IID vs. baselines, n = 10 seeds; full 88-test matrix archived in the companion repository)."),
            h, r,
            footnote="W/T/L denotes Wins/Ties/Losses across 10 paired seeds. Exact Wilcoxon serves as the primary valid inference whenever Shapiro–Wilk rejects normality (p < 0.05).",
            font_half_pt=14,
        )
    elif num == 10:
        h, r = _load_csv("table05_ablation1_detectors.csv")
        doc.add_table(
            _cap("Table 10. Ablation 1: Multi-seed drift detector complementarity reporting post-drift Macro-F1 (%) and mean adaptations in parentheses (5 seeds, 200 runs)."),
            h, r,
            footnote="Every single-statistic unsupervised detector exhibits at least one blind spot, whereas the hybrid label-free monitor achieves full cross-scenario coverage at 0.0% stationary FAR.",
            font_half_pt=14,
        )
    elif num == 11:
        h, r = _load_csv("table06_ablation2_components.csv")
        doc.add_table(
            _cap("Table 11. Ablation 2: Unconfounded component isolation of replay, proximal L2 regularization, query selection, zero-label pseudo-labeling, and annotation budget (5 seeds, 120 runs)."),
            h, r,
            footnote="Class-balanced replay drives covariate (+1.27 pp, p = 0.0258) and recurring (+1.65 pp, 5/5 wins) stability; proximal λ = 10^-3^ alters Macro-F1 by <0.1 pp (all NS); zero-label pseudo-labeling collapses on 5/5 seeds.",
            font_half_pt=14,
        )
    elif num == 12:
        h, r = _load_csv("table07_ablation3_xai.csv")
        doc.add_table(
            _cap("Table 12. Ablation 3: Controlled 100-flow explainability audit measuring within-explainer post-adaptation stability, cross-explainer LIME-versus-KernelSHAP rank agreement, and Top-5 deletion faithfulness (3 seeds)."),
            h, r,
            footnote="Static and Adapted models are audited on identical 100-flow balanced post-drift panels using the same 1,000-flow calibration background subset.",
            font_half_pt=14,
        )
    elif num == 13:
        h, r = _load_csv("table08_latency_breakdown.csv")
        doc.add_table(
            _cap("Table 13. Isolated nine-component latency profile measured on Apple M1 Pro ARM64 CPU (PyTorch 2.5.1 qnnpack INT8 backend; 20 warm-up iterations)."),
            h, r,
            footnote="The gap between the sum of isolated stages (122.14 ms) and sequential end-to-end window execution (231.71 ms) exposes ≈109.6 ms of PyTorch/SciPy CPU thread-pool contention.",
            font_half_pt=14,
        )


# ---------------------------------------------------------------------------
# Deeply Humanised Elsevier Manuscript Assembly (matching Li et al., 2026 style)
# ---------------------------------------------------------------------------

def build_manuscript(embed_figures: bool = False) -> None:
    doc = DocxBuilder()
    inline = embed_figures

    # =========================================================================
    # PAGE 1: AUTHENTIC ELSEVIER MASTHEAD + ARTICLE INFO | ABSTRACT
    # =========================================================================
    doc.add_elsevier_masthead(
        title="A model-agnostic framework for drift detection and selective adaptation in lightweight network intrusion detection systems",
        authors_markup="[Author 1 Full Name]^a,*^, [Author 2 Full Name]^a^, [Author 3 Full Name]^a^",
        affil_markup="^a^ [Department, Institution, City, Postal Code, Country]",
        corresp_markup="* Corresponding author. E-mail addresses: [author1@institution.edu] ([Author 1]), [author2@institution.edu] ([Author 2]). ORCID: [0000-0000-0000-0000].",
        keywords=[
            "Concept drift",
            "Network intrusion detection",
            "Lightweight machine learning",
            "Dynamic quantization",
            "Label-free drift detection",
            "Experience replay",
            "Explainable artificial intelligence",
        ],
        abstract_text=(
            "Lightweight network intrusion detection systems (NIDS) increasingly rely on quantized neural models or compact tree ensembles to fit within tight gateway memory and latency budgets. When deployed as static models, however, these detectors lose accuracy as network traffic shifts across capture sessions, daily workloads, and newly emerging attack families. Security operations centers also rarely receive immediate ground-truth labels on live streams, limiting classical error-driven drift detectors. This study presents a model-agnostic, label-free drift-monitoring and selective-adaptation framework that separates shift detection and continual updating from the underlying classifier. The monitor combines stationary-calibrated input statistics (top-k Kolmogorov–Smirnov distance and Population Stability Index), unbiased RBF-kernel Maximum Mean Discrepancy on neural embeddings where available, and output predictive entropy inside a cooldown-gated trigger. Once drift is confirmed, the system requests a bounded label budget (B = 300 flows per alarm) and updates the classifier using a class-balanced experience-replay buffer. Across 1,287 prequential runs on UNSW-NB15 and CICIDS2017 under verified five-way disjoint splits (100/100 zero-overlap certificates), our results define an explicit size, label-budget, and accuracy Pareto frontier. An INT8 DNN-BiLSTM backbone (A-DL-IID, 132.7–150.7 KB) beats static neural baselines on all 10 seeds across seven drift regimes (+1.50 to +32.42 percentage points), maintains 0.0% stationary false alarms, and matches or leads all competitors on unseen attacks (94.81%). Under the same monitor and replay loop, Adaptive XGBoost (170.8–250.8 KB) and Adaptive LightGBM (379.3–408.4 KB) outperform A-DL-IID on heterogeneous multi-day and official capture shifts (+7.63 to +8.66 points on CICIDS2017; +2.91 to +2.93 on UNSW official). Unconfounded ablations verify detector complementarity and expose negative effects from offline genetic-algorithm pruning, zero-label pseudo-labeling, redundant L2 anchoring, and LIME-versus-KernelSHAP disagreement."
        ),
    )

    # =========================================================================
    # 1. INTRODUCTION
    # =========================================================================
    doc.add_h1("1. Introduction")
    doc.add_para(
        "Enterprise, campus, and edge networks carry an expanding mix of traffic from workstations, cloud microservices, and resource-constrained connected devices [1,12,42]. Signature-based intrusion detection remains dependable against known exploits, yet it struggles to keep up with polymorphic malware, novel reconnaissance scans, and changing service topologies. Machine learning (ML) and deep learning (DL) network intrusion detection systems (NIDS) have therefore become a common layer of defence for flagging malicious traffic from packet- and flow-level telemetry."
    )
    doc.add_para(
        "Because edge routers and gateway appliances operate under strict memory and latency ceilings, recent work has focused heavily on compact classifiers. Representative designs include quantized hybrid deep neural network and bidirectional long short-term memory (DNN-BiLSTM) models [1–3], lightweight convolutional-recurrent networks [4–6], compact gateway neural detectors [8], and pruned or distilled architectures [10,11]. One widely cited example is DL-IID by Khan et al. [1], which pairs wrapper genetic-algorithm (GA) feature selection with a compact DNN-BiLSTM, post-training INT8 dynamic quantization (roughly 108–151 KB), and Local Interpretable Model-Agnostic Explanations (LIME) [36]. Together with systems such as Kitsune [18] and Realguard [8], these models reach high accuracy on static offline splits. Yet almost all of them rely on a fragile operational assumption: that network traffic remains statistically stationary after training."
    )
    doc.add_para(
        "In production networks, traffic stationarity rarely holds for more than a few days [15,16,30,31]. Software patches, shifting workloads, routing changes, and newly released attack tools continually alter both the input feature distribution P~t~(X) (virtual or covariate drift) and the conditional threat boundary P~t~(Y | X) (real concept drift). When a compact model trained offline stays frozen under such changes, detection quality degrades quietly. In our streaming benchmarks, a static INT8 DNN-BiLSTM loses between 4.7 and 18.7 percentage points (pp) of Macro-F1 across UNSW-NB15 drift regimes and falls to 48.46% on chronological CICIDS2017 traffic. Static gradient-boosted decision trees (GBDTs) lose up to 22.9 pp under the same conditions."
    )
    doc.add_para(
        "Closing this gap requires resolving several coupled deployment constraints that prior work often treats in isolation. Classical streaming monitors such as Adaptive Windowing (ADWIN) [17] and Hoeffding Adaptive Trees (HAT) [47] expect immediate, continuous ground-truth error feedback [19,20,31]. In real SOC operations, analyst labelling is costly and delayed [30]. Meanwhile, empirical surveys of unsupervised drift detectors show that no single label-free statistic catches every kind of shift [22]. Marginal tests such as Kolmogorov–Smirnov (KS) [27] or Population Stability Index (PSI) can miss subtle joint capture shifts, whereas output-confidence signals fail when a miscalibrated model remains overconfident on unfamiliar flows."
    )
    doc.add_para(
        "Recent continual-learning NIDS have made progress through contrastive autoencoders (AOC-IDS [24]), representation alignment (ReCDA [25]), multi-agent online deep learning [26], gated virtual-versus-real filtering (GDD-MKA [33]), LoRA-adapted recurrent autoencoders [34], and replay-based neural frameworks (DRIFT-CL [32], Guo et al. [28]). However, these studies tie adaptation tightly to one neural architecture and seldom test equivalently adapted tabular tree ensembles [43,44] under the same budgets. Evaluation leakage across calibration buffers, replay pools, and test streams also remains a documented concern [30,39]. In addition, lightweight IDS papers rarely isolate end-to-end window-monitoring latency, CPU thread contention, and re-quantization swap time, or check quantitatively whether post-hoc LIME [36] and KernelSHAP [45] explanations stay faithful and mutually consistent after updates [29,37,38]."
    )
    doc.add_para(
        "To address these open gaps, this study investigates three interrelated research questions:"
    )
    doc.add_rq_line(
        "RQ1",
        "Can a stationary-calibrated, label-free hybrid drift monitor paired with bounded experience-replay adaptation generalize across heterogeneous lightweight NIDS backbones (quantized DNN-BiLSTM, XGBoost, and LightGBM) without causing stationary false alarms?",
    )
    doc.add_rq_line(
        "RQ2",
        "How do quantized neural networks and equivalently adapted gradient-boosted trees compare along the three-way Pareto frontier of serialized model footprint, annotation budget, and post-drift Macro-F1 across natural, unseen-attack, and covariate shift regimes?",
    )
    doc.add_rq_line(
        "RQ3",
        "Which individual design choices (detector statistics, experience replay, proximal regularization, wrapper GA pruning, zero-label self-training, and offline XAI explainers) actually drive robustness and faithfulness, and where do systems bottlenecks arise?",
    )
    doc.add_para(
        "We answer these questions through a model-agnostic drift-monitoring and selective-adaptation framework audited across 1,287 zero-leakage prequential runs on UNSW-NB15 and CICIDS2017. Rather than claiming a single universal winner, the study contributes on three fronts. Methodologically, we formalize a stationary-calibrated, cooldown-gated hybrid monitor combining input-space (KS, PSI), representation-space (unbiased RBF-kernel MMD^2^), and output-space (predictive entropy) signals with bounded uncertainty-stratified querying (B = 300) and class-balanced replay behind a uniform classifier interface."
    )
    doc.add_para(
        "Analytically, 960 comparative runs and 320 unconfounded ablations establish that hybrid monitoring removes single-detector blind spots at 0.0% stationary false alarms. They also map a clear size, label-budget, and accuracy Pareto frontier separating A-DL-IID (132.7–150.7 KB) from Adaptive XGBoost (170.8–250.8 KB) and Adaptive LightGBM (379.3–408.4 KB), while exposing negative lessons around offline GA pruning, zero-label pseudo-labeling, redundant proximal L2 anchoring, and LIME-versus-KernelSHAP rank disagreement. From a systems perspective, we provide a programmatically verified five-way disjoint splitting harness (100/100 zero-overlap certificates) and an isolated nine-component ARM64 latency profile pinpointing SciPy KS loops and CPU thread contention as the main window-level costs."
    )
    doc.add_para(
        "The remainder of this paper is organized as follows. Section 2 reviews the related literature and details the datasets, drift regimes, five-way zero-leakage partitioning, mathematical formulation, and statistical protocol. Section 3 presents the comparative performance, Pareto frontier, natural-shift and diagnostic analyses, unconfounded ablations, explainability audits, and latency profile. Section 4 interprets these results, outlines practical deployment trade-offs, and bounds study limitations. Section 5 concludes the paper."
    )

    # =========================================================================
    # 2. MATERIALS AND METHODS
    # =========================================================================
    doc.add_h1("2. Materials and methods")

    doc.add_h2("2.1. Related literature, study design, and data sources")
    doc.add_para(
        "Prior work relevant to this study falls into three lines of research, summarized in Table 1 alongside our proposed framework. In lightweight NIDS, early systems such as Kitsune [18] and Realguard [8] showed that compact autoencoders and feedforward networks can inspect traffic at millisecond speeds. Later studies combined convolutional and recurrent layers (CNN-BiLSTM, DNN-BiLSTM, GRU) with post-training INT8 quantization or distillation [1–7,10–14]. Even so, these compact detectors assume stationary traffic after deployment and seldom test whether offline wrapper feature selection survives distribution shift [5,9]."
    )
    doc.add_para(
        "In streaming drift adaptation, foundational surveys by Gama et al. [15] and Lu et al. [16] defined virtual versus real drift and strict prequential testing. Supervised monitors such as ADWIN [17] and HAT [47] have recently been evaluated inside leak-free River streaming benchmarks [31,48]. To lower label costs, unsupervised monitors using Equal-Intensity k-Means [21], KS ensembles [27], and Gaussian-kernel MMD [35,46] have emerged alongside continual neural NIDS including AOC-IDS [24], ReCDA [25], GDD-MKA [33], LoRA-GRU [34], DRIFT-CL [32], and Guo et al. [28], reinforcing the practical value of experience replay [23]. In explainable NIDS, LIME [36] and SHAP [45] are widely recommended for SOC alert triage [29,37,38], yet controlled audits of post-adaptation faithfulness and cross-explainer consistency on identical drifted flows remain uncommon."
    )
    if inline:
        emit_table(doc, 1)
        emit_table(doc, 2)
    doc.add_para(
        "We adopt a strictly prequential (test-then-detect-then-adapt) streaming evaluation protocol [15] on two widely used public benchmarks: UNSW-NB15 [40] and CICIDS2017 [41]. UNSW-NB15 was captured at the Cyber Range Lab of the Australian Centre for Cyber Security using IXIA PerfectStorm and Argus/Bro-IDS extractors. Its official split provides a 175,341-flow training capture (68.06% attack across nine families: Generic, Exploits, Fuzzers, DoS, Reconnaissance, Analysis, Backdoor, Shellcode, and Worms) and an 82,332-flow official testing capture (55.06% attack) with genuine inter-capture shift."
    )
    doc.add_para(
        "CICIDS2017 was collected at the Canadian Institute for Cybersecurity over five consecutive working days using CICFlowMeter. We preserve strict chronological order across Tuesday (benign traffic plus FTP and SSH brute-force), Wednesday (DoS and Heartbleed), Thursday morning (WebAttacks), Friday afternoon DDoS, and Friday afternoon PortScan. Both benchmarks are public, anonymized network-flow datasets with no human-subject records, so institutional review board approval was not needed. We also bound our external claims explicitly to enterprise and general TCP/UDP tabular benchmarks rather than native IoT protocols such as MQTT, CoAP, Zigbee, or Modbus."
    )

    doc.add_h2("2.2. Features, target definitions, and cleanly separated drift scenarios")
    doc.add_para(
        "Each flow record x~w,i~ ∈ R^d^ carries a binary intrusion label y~w,i~ ∈ {0, 1}, where 0 marks Benign traffic and 1 marks Attack traffic. After removing identifier and target-leakage columns, UNSW-NB15 retains d = 42 standardized flow attributes: three categorical protocol, service, and state fields plus 39 numeric duration, volume, TTL, TCP handshake, jitter, HTTP/FTP, and connection-history features. CICIDS2017 retains d = 78 numeric flow features covering destination port, duration, bidirectional packet counts and length statistics, inter-arrival times, TCP flags, subflow and bulk transfers, initial window sizes, and active/idle timings. Table 2 consolidates all abbreviations and mathematical symbols used in this study."
    )
    doc.add_para(
        "To avoid mixing unseen-attack emergence with capture shifts or synthetic feature noise, we evaluate eight separate streaming scenarios. Three regimes test baseline stability and natural shifts. UNSW Stationary draws 18 non-overlapping in-distribution windows (1,500 flows each) from the isolated stream pool to check baseline accuracy and stationary false alarms. UNSW Official Shift streams six in-distribution windows (w = 0..5) from the training capture followed by 12 windows (w = 6..17) sampled without replacement from the official testing capture. CICIDS2017 Natural Multi-Day initializes strictly on Tuesday plus the first 70% of Wednesday (76,499 flows) and then streams 15 chronological windows of 2,000 flows across late Wednesday (w = 0..2), Thursday WebAttacks (w = 3..6), Friday DDoS (w = 7..10), and Friday PortScan (w = 11..14)."
    )
    doc.add_para(
        "Five additional UNSW-NB15 scenarios isolate specific drift mechanisms. UNSW Pure Unseen Attacks trains strictly on Normal traffic plus three known attack families (Generic, Exploits, and Fuzzers; 147,577 flows) and introduces six held-out unseen families (DoS, Reconnaissance, Analysis, Backdoor, Shellcode, and Worms; 27,764 flows) from the same capture at w = 6 with zero covariate shift. UNSW Unseen + Covariate combines that exact unseen-attack split with a 0.55-intensity covariate perturbation at w = 6. UNSW Sudden Covariate injects an abrupt feature location and scale shift at w = 6. UNSW Gradual Covariate keeps perturbation strictly at zero for pre-drift windows (w < 6) before ramping smoothly along a raised-cosine schedule across w = 6..12. Finally, UNSW Recurring Regime alternates feature regimes A → B → A → B every four windows to measure backward forgetting."
    )

    doc.add_h2("2.3. Data preprocessing and five-way disjoint partitioning")
    doc.add_para(
        "Every raw flow record receives a globally unique 64-bit identifier before any split occurs. Automated schema checks confirm that leaky metadata and target fields (row IDs, binary labels, attack family names, Flow IDs, IP addresses, and timestamps) are stripped prior to preprocessing. In CICIDS2017, infinite and missing flow-rate entries are imputed using finite medians computed strictly on the training partition. In UNSW-NB15, categorical protocol, service, and state columns are ordinal-encoded with explicit fallback handling for unseen tokens. All numeric features are standardized to zero mean and unit variance using a preprocessor fitted strictly on the training split, and every downstream split reuses those frozen parameters."
    )
    doc.add_para(
        "A common pitfall in streaming IDS studies is unintended overlap among calibration sets, replay buffers, and evaluation streams [30,39]. We prevent this programmatically by dividing each training capture into five strictly disjoint stratified partitions: training (60% UNSW / 70% CICIDS initialization), validation for early stopping only (10% / 14%), unlabeled drift calibration (5% / 8%), initial replay seeding (5% / 8%), and the evaluation stream pool (20% UNSW; strictly future chronological days for CICIDS2017). Runtime assertions check for empty pairwise intersections across all five partitions and zero duplicate flow identifiers across stream windows, writing auditable certificates for all 100 partition-stream combinations (Table 5)."
    )

    doc.add_h2("2.4. Drift detection and selective adaptation framework")
    doc.add_para(
        "Let {W~w~}~w=0..W-1~ denote a stream of non-overlapping unlabeled flow windows W~w~ = {x~w,i~}~i=1..Nw~ whose true labels y~w,i~ remain hidden during inference and drift monitoring. Fig. 1 outlines the system workflow, and Algorithm 1 formalizes the full prequential loop. The framework separates drift monitoring and replay adaptation from the classifier f~θw~: R^d^ → Δ^1^ through three compact interface calls. Probability prediction returns class scores P~w~ ∈ [0, 1]^Nw×2^. Optional embedding extraction returns penultimate neural features Z~w~ ∈ R^Nw×h^ and is skipped for trees. Finally, an update call refreshes the classifier from a mixed batch of queried and replayed flows."
    )
    if inline:
        emit_figure(doc, 1, embed=True)
        emit_table(doc, 3)
    doc.add_para(
        "We instantiate three lightweight NIDS backbones behind this shared interface. A-DL-IID retains the compact DNN-BiLSTM layout of Khan et al. [1], detailed layer by layer in Table 3 (80,578 parameters on UNSW-NB15; 85,186 on CICIDS2017). We correct its output layer to emit raw logits during cross-entropy training rather than applying a second softmax, and compress its bidirectional LSTM layer via PyTorch post-training dynamic INT8 quantization (132.7–150.7 KB serialized). Adaptive XGBoost [43] (150 trees, maximum depth 6, learning rate 0.1; 170.8–250.8 KB) and Adaptive LightGBM [44] (150 trees, maximum depth 8, learning rate 0.1; 379.3–408.4 KB) run under the exact same label-free monitor, cooldown gate, and class-balanced replay reservoir."
    )
    doc.add_para(
        "On each incoming window w, the active deployed model scores all flows first before any drift check runs. The monitor then computes up to four complementary label-free shift statistics against the reference state R~w~. In input space, Eq. (1) averages the two-sample Kolmogorov–Smirnov distance D~KS~^(j)^ = sup~x~ |F~ref,j~(x) − F~w,j~(x)| over the top k = min(5, d) most-shifted features:"
    )
    doc.add_equation("s~KS~(w)  =  (1 / k) · Σ~r=1..k~  D~KS~^((r))^", "1")
    doc.add_para(
        "To capture distributional mass shifts across bins, Eq. (2) computes per-feature Population Stability Index over reference decile edges with Laplace smoothing ε = 10^-6^ and averages the top k values:"
    )
    doc.add_equation(
        "PSI~j~  =  Σ~b=1..10~ (q~w,j,b~ − p~ref,j,b~) · ln((q~w,j,b~ + ε) / (p~ref,j,b~ + ε)),     s~PSI~(w)  =  (1 / k) · Σ~r=1..k~ PSI~((r))~",
        "2",
    )
    doc.add_para(
        "Whenever the backbone exposes latent embeddings, Eq. (3) subsamples m = 300 reference vectors Z~ref~ and incoming vectors Z~w~ to compute the unbiased Gaussian-kernel Maximum Mean Discrepancy [46] with median-heuristic bandwidth σ:"
    )
    doc.add_equation(
        "s~MMD~(w)  =  MMD^2^~u~(Z~ref~, Z~w~)  =  [1 / (m(m−1))] Σ~i≠j~ k~σ~(z~i~, z~j~)  +  [1 / (m(m−1))] Σ~i≠j~ k~σ~(z'~i~, z'~j~)  −  (2 / m^2^) Σ~i,j~ k~σ~(z~i~, z'~j~)",
        "3",
    )
    doc.add_para(
        "In output space, Eq. (4) tracks decision-boundary ambiguity using mean Shannon predictive entropy H̄~w~ = −(1/N~w~) Σ~i~ Σ~c~ p~w,i,c~ ln(p~w,i,c~ + ε) standardized against the reference entropy mean μ~H~ and spread σ~H~:"
    )
    doc.add_equation("s~Ent~(w)  =  | H̄~w~ − μ~H~ |  /  (σ~H~ + 10^-4^)", "4")
    doc.add_para(
        "To keep false alarms low across datasets without manual retuning, we bootstrap B~cal~ = 20 disjoint stationary sub-windows from the unlabeled calibration split before deployment. From these sub-windows, we estimate the stationary mean μ~m~^cal^ and standard deviation σ~m~^cal^ for each active signal m ∈ A, apply conservative safety floors τ~m~^min^ (Table 4), and fuse the normalized excursions via maximum pooling in Eq. (5):"
    )
    doc.add_equation(
        "τ~m~  =  max( τ~m~^min^,  μ~m~^cal^ + κ · σ~m~^cal^ ),        S~w~  =  max~m ∈ A~ ( s~m~(w) / τ~m~ )",
        "5",
    )
    doc.add_para(
        "Here A = {KS, PSI, MMD, Ent} for neural backbones and A = {KS, PSI, Ent} for tree backbones. An adaptation alarm fires only when S~w~ > 1.0 and the elapsed window count since the prior update satisfies c~w~ > L~cd~ (with L~cd~ = 1 guaranteeing at least one non-adapting cooldown window between updates)."
    )
    doc.add_para(
        "When an alarm triggers, the system queries oracle labels for a bounded budget of B = 300 flows. Selection follows an uncertainty-stratified rule: 70% of queries pick the highest predictive-entropy flows near the decision boundary, while 30% sample uniformly across the window for broad coverage. Newly labelled flows enter a fixed-capacity class-balanced reservoir M (M = 4,000, split equally between Benign and Attack classes). For each update, ⌊r·B⌋ = 450 replay flows (r = 1.5) are combined with the queried batch Q~w~ to form U~w~ = Q~w~ ∪ M~batch~. For A-DL-IID, an FP32 shadow copy is fine-tuned for 6 epochs (Adam, η = 5 × 10^-4^, batch size 64) using the cross-entropy and optional proximal L2 objective in Eq. (6):"
    )
    doc.add_equation(
        "L~adapt~(θ; U~w~)  =  (1 / |U~w~|) Σ~(x,y) ∈ U_w~ CE(f~θ~(x), y)  +  (λ / 2) · ||θ − θ~prev~||~2~^2^",
        "6",
    )
    doc.add_para(
        "After fine-tuning, the FP32 shadow weights are dynamically re-quantized to INT8 and swapped atomically into the live inference slot. For Adaptive XGBoost and Adaptive LightGBM, the tree ensemble is refitted over the updated class-balanced reservoir with higher weight placed on newly queried flows under the exact same alarm timing and budget. Refreshing the reference state R~w+1~ onto the adapted window enforces two stability rules: the cooldown counter is never reset during a reference refresh, and the stationary-calibrated entropy dispersion σ~H~ is preserved. Keeping σ~H~ anchored prevents denominator collapse in Eq. (4) on homogeneous post-adaptation windows, avoiding consecutive-adaptation storms across all 1,287 runs."
    )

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
            (2, "**Step 5 (Safe Reference Refresh):** Refresh R~w+1~ on W~w~ without resetting cooldown and preserving σ~H~."),
            (2, "Set c ← 0."),
            (1, "**else**"),
            (2, "Increment cooldown counter c ← c + 1."),
            (1, "**end if**"),
            (0, "**end for**"),
            (0, "**Offline Audit (Asynchronous):** Run controlled LIME and KernelSHAP audits on balanced post-drift panels."),
        ],
    )

    doc.add_h2("2.5. Model training, baselines, and ablation design")
    doc.add_para(
        "We compare 12 models across 10 independent random seeds (42, 100, 202, 303, 404, 505, 606, 707, 808, and 909), yielding 960 comparative runs. Complete architectural and training settings appear in Table 4. Alongside our three adaptive backbones (A-DL-IID, Adaptive XGBoost, and Adaptive LightGBM), we test two neural adaptation baselines: Oracle ADWIN, which receives 100% supervised error feedback after every window, and Periodic K = 4 retraining."
    )
    doc.add_para(
        "We also benchmark an online streaming tree (Streaming River HAT [47,48]), trained on all training flows plus 150 online labels per window. Six static baselines complete the comparison: Static DL-IID (INT8), Static DL-IID + GA (INT8, reproducing the wrapper GA feature pruning of [1]), Static MLP (matching DNN-BiLSTM width without the recurrent layer), Static RandomForest, Static XGBoost, and Static LightGBM."
    )
    doc.add_para(
        "Three targeted ablation suites isolate each design decision without confounding factors. Ablation 1 (200 runs: 8 detector modes × 5 scenarios × 5 seeds) compares the hybrid label-free monitor against single-signal KS, PSI, MMD, and entropy monitors, as well as supervised Oracle ADWIN, Periodic K = 4, and static no-adaptation baselines. Ablation 2 (120 runs: 8 variants × 3 scenarios × 5 seeds) independently toggles class-balanced replay, proximal L2 anchoring (λ = 10^-3^ vs. λ = 0), uncertainty versus random querying, zero-label high-confidence pseudo-labeling (confidence threshold 0.90), and label budgets B ∈ {100, 300, 600}. Ablation 3 (6 audits: 2 shift regimes × 3 seeds) compares Static and Adapted INT8 models on the exact same 100 class-balanced unseen post-drift flows (window w = 8; 50 Benign, 50 Attack) using identical 1,000-flow calibration backgrounds for LIME [36] and KernelSHAP [45]. Together with an isolated nine-component latency profile, the experimental campaign totals 1,287 verified runs."
    )
    if inline:
        emit_table(doc, 4)

    doc.add_h2("2.6. Evaluation metrics and statistical analysis")
    doc.add_para(
        "Intrusion traffic is frequently imbalanced, and attack prevalence shifts across capture sessions. Raw accuracy alone can hide high false-negative rates under sparse attacks. We therefore use post-drift Macro-F1 as the primary predictive metric and report it alongside Accuracy, Attack Recall (True Positive Rate, TPR), False Positive Rate (FPR), and False Negative Rate (FNR), defined in Eqs. (7)–(9):"
    )
    doc.add_equation("Accuracy  =  (TP + TN) / (TP + TN + FP + FN)", "7")
    doc.add_equation("FPR  =  FP / (FP + TN),        FNR  =  FN / (FN + TP),        Recall (TPR)  =  1 − FNR", "8")
    doc.add_equation("F1~c~  =  (2 · Precision~c~ · Recall~c~) / (Precision~c~ + Recall~c~),        Macro-F1  =  (1 / 2) · (F1~0~ + F1~1~)", "9")
    doc.add_para(
        "Systems efficiency is measured via total queried labels, stationary false alarms, serialized model footprint (KB), and isolated per-stage wall-clock latency (ms). For offline explainability audits, attribution rank stability and cross-explainer agreement are evaluated using Spearman ρ, Kendall τ, mean-centered Pearson r (to avoid positive-orthant cosine inflation), and Top-10 Jaccard overlap. Causal faithfulness is quantified via the Top-5 deletion probability drop in Eq. (10):"
    )
    doc.add_equation("Δp~del,5~  =  (1 / |X~audit~|) Σ~x ∈ X_audit~  [ p~ŷ~(x) − p~ŷ~(x~∖Top5~) ]", "10")
    doc.add_para(
        "Here x~∖Top5~ replaces a flow's five highest-attributed features with their reference-background means. Across all 88 paired comparative evaluations (A-DL-IID against 11 baselines × 8 scenarios, n = 10 paired seeds), we compute 95% confidence intervals, paired Student's t-tests (df = 9), and exact two-sided Wilcoxon signed-rank tests (minimum exact p = 2/2^10^ = 0.001953). We apply Shapiro–Wilk normality checks, within-scenario Holm–Bonferroni correction (Holm-11) [49], global Holm–Bonferroni correction (Holm-88), and global Benjamini–Hochberg FDR q-values [50]. Paired effect sizes follow bias-corrected Hedges' g~z~ in Eq. (11):"
    )
    doc.add_equation("g~z~  =  [ 1 − 3 / (4n − 5) ] · (d̄ / s~d~)", "11")
    doc.add_para(
        "Whenever Shapiro–Wilk rejects normality of the paired differences (p < 0.05, observed in 14 of 88 tests due to static-model collapse tails), the exact Wilcoxon signed-rank test provides the primary statistical inference."
    )

    doc.add_h2("2.7. Reproducibility and software environment")
    doc.add_para(
        "All 1,287 runs and warm-up-stabilized latency timings (20 warm-up calls followed by 30–200 timed trials) ran on an Apple M1 Pro workstation (8-core ARM64 CPU, 16 GB RAM, macOS 15.7.7). The software stack uses Python 3.11.13, PyTorch 2.5.1 (ARM64 INT8 backend), XGBoost 2.1.4, LightGBM 4.7.0, River 0.22.0, scikit-learn, SciPy, LIME 0.2.0.1, and SHAP 0.47.2. All source code, configuration files, automated leakage tests (11/11 passing), result CSVs, statistical matrices, figure scripts, and four self-contained Jupyter and Google Colab notebooks are publicly archived at https://github.com/aravindjey/A-DL-IID."
    )

    # =========================================================================
    # 3. RESULTS (STRICT SEQUENTIAL TABLES 5..13 AND FIGURES 2..9)
    # =========================================================================
    doc.add_h1("3. Results")

    doc.add_h2("3.1. Dataset partitions and stream non-stationarity")
    doc.add_para(
        "Table 5 summarizes the exact five-way disjoint partitions and streaming window allocations across both benchmarks. All 100 automated leakage-audit certificates passed with zero cross-split overlaps and zero inter-window sample duplicates. Across all 1,287 runs, zero consecutive-adaptation violations occurred."
    )
    doc.add_para(
        "Exploratory analysis confirms clear natural distribution shift in both datasets even before any controlled perturbations are introduced. In UNSW-NB15, attack prevalence falls from 68.06% in the 175,341-flow training capture to 55.06% in the 82,332-flow official testing capture. In CICIDS2017, attack prevalence drops from 23.09% during Tuesday and early Wednesday initialization to 4.28% in late Wednesday, followed by sparse Thursday WebAttacks, high-volume Friday DDoS bursts, and brief Friday afternoon PortScan probes."
    )
    if inline:
        emit_table(doc, 5)

    doc.add_h2("3.2. Overall comparative performance and Pareto frontier")
    doc.add_para(
        "Table 6 and Fig. 2 report post-drift Macro-F1 across all 12 models and 8 evaluation scenarios over 10 random seeds. Table 7 expands multi-metric Accuracy, Macro-F1, Attack Recall (TPR), FPR, and FNR on the primary natural, unseen-attack, and stationary regimes. Table 8 and Fig. 3 present the three-way footprint, annotation budget, and accuracy Pareto frontier, while Table 9 lists representative paired hypothesis tests from the full 88-test matrix."
    )
    doc.add_para(
        "Within the neural family, A-DL-IID (132.7–150.7 KB) outperforms Static DL-IID (INT8), Static DL-IID + GA, and Static MLP on all 10 seeds across all seven non-stationary regimes (+1.50 to +32.42 pp; all significant under exact Wilcoxon Holm-11, p = 0.0215). Averaged over the seven drift scenarios, A-DL-IID lifts mean non-stationary Macro-F1 from 76.92% (Static DL-IID) to 85.77% (+8.85 pp). At the same time, it records 0.0% false alarms on UNSW Stationary, preserving 93.71% Macro-F1, 94.61% Accuracy, and 97.40% Attack Recall with zero adaptations. Across the 88 paired comparisons, A-DL-IID logs 26 statistically significant global Holm-88 wins (and 43 within-scenario Wilcoxon Holm-11 wins) over static, periodic, and streaming baselines. All 9 global losses occur solely against our larger adaptive GBDT models and static tree ensembles in specific tabular regimes."
    )
    if inline:
        emit_table(doc, 6)
        emit_figure(doc, 2, embed=True)
        emit_table(doc, 7)
    doc.add_para(
        "Viewed along the Pareto frontier (Table 8 and Fig. 3), four distinct operating points stand out. Static MLP (56.5–74.5 KB) occupies the zero-label minimum-size corner at 77.90% mean non-stationary F1. A-DL-IID (132.7–150.7 KB, 759 mean drift labels across the seven drift streams) anchors the ultra-compact adaptive knee at 85.77% non-stationary F1 and 0.0 stationary false alarms. Adaptive XGBoost (170.8–250.8 KB, 926 mean labels) raises mean non-stationary F1 to 88.08% (78.03% across the two natural shifts) at roughly 1.7× the neural footprint. Adaptive LightGBM (379.3–408.4 KB, 973 mean labels) reaches 88.25% non-stationary F1 (78.56% across natural shifts). Both Streaming River HAT (5.49–9.11 MB, 2,636 mean labels, 79.95% non-stationary F1) and Static RandomForest (2.81–19.22 MB, 84.17%) are strictly Pareto-dominated in both memory footprint and accuracy."
    )
    if inline:
        emit_table(doc, 8)
        emit_figure(doc, 3, embed=True)
        emit_table(doc, 9)

    doc.add_h2("3.3. Backbone-specific behavior, natural shifts, and diagnostic regimes")
    doc.add_para(
        "Applying the same label-free hybrid monitor and class-balanced replay buffer to gradient-boosted trees yields large gains over static trees. Adaptive XGBoost improves by +18.21 pp on CICIDS2017 (45.54% to 63.75%; Accuracy 88.77%) and +5.33 pp on UNSW Official (86.99% to 92.32%; Accuracy 92.45%). Adaptive LightGBM improves by +22.92 pp on CICIDS2017 (41.85% to 64.77%; Accuracy 89.12%) and +5.30 pp on UNSW Official (87.04% to 92.34%; Accuracy 92.47%)."
    )
    doc.add_para(
        "Both adaptive tree ensembles significantly outperform A-DL-IID on CICIDS2017 Natural Multi-Day (63.75% and 64.77% vs. 56.12%, 0/10 wins for A-DL-IID, global Holm-88 p = 0.00485 and 0.00014). The same pattern holds on UNSW Official Shift (92.32% and 92.34% vs. 89.41%, global Holm-88 p = 0.00014 and 0.00036). On CICIDS2017, A-DL-IID does not significantly surpass Oracle ADWIN (54.92%, p = 0.145), Periodic K = 4 (55.62%, p = 0.594), or Streaming River HAT (55.81%, p = 0.763). Across all seven UNSW regimes, however, A-DL-IID beats River HAT by +1.40 to +8.90 pp while using 45×–68× less memory."
    )
    doc.add_para(
        "Tracking the chronological CICIDS2017 stream day by day (Fig. 4b) shows exactly why adaptive trees lead on multi-day traffic. On Thursday WebAttacks, raw Accuracy stays above 98.3% while minority-class FNR remains between 52.2% and 55.0%; here A-DL-IID (61.33% Macro-F1) slightly edges Adaptive XGBoost (59.93%) and Adaptive LightGBM (60.30%). On Friday DDoS, A-DL-IID (79.44%, FNR 9.6%) closely matches both adaptive tree ensembles (80.39–80.50%). The entire −7.6 to −8.7 pp overall deficit comes from Friday PortScan. Axis-aligned tree splits rapidly isolate ultra-short scan probes from 300 queried flows (51.6–51.9% Macro-F1, FNR 74.4–75.0%), whereas six low-learning-rate neural fine-tuning epochs mixed 1.5:1 with historical replay cannot move the DNN-BiLSTM boundary quickly enough (27.2% Macro-F1, FNR 100%). On UNSW Official Shift (Fig. 4a), a single label-free trigger at w = 6 (300 labels) cuts A-DL-IID post-drift FPR from 29.88% (Static DL-IID) to 16.04% (−13.84 pp) and raises Accuracy from 85.50% to 89.66%."
    )
    if inline:
        emit_figure(doc, 4, embed=True)
    doc.add_para(
        "The controlled diagnostic regimes (Fig. 5) reveal where the compact neural backbone holds its own or leads. On de-confounded UNSW Pure Unseen Attacks (Fig. 5a, zero covariate shift), A-DL-IID achieves 94.81% Macro-F1 (94.81% Accuracy, 95.62% Recall). It ties Adaptive XGBoost (94.85%, p = 0.760) and significantly beats supervised Oracle ADWIN (93.31%, global Holm-88 p = 0.00059) because ADWIN never triggers on any of the 10 seeds. One label-free update (300 labels, half the 600–780 labels queried by adaptive GBDTs) reduces post-drift FPR from 10.56% to 5.99%. On compound UNSW Unseen + Covariate, static XGBoost (84.35%) and static LightGBM (83.07%) exhibit wide seed variance, while A-DL-IID (93.52%) matches or leads all 12 models using 300 labels. On UNSW Gradual Covariate (Fig. 5b), A-DL-IID produces zero pre-drift alarms prior to w = 6, triggers 3.0 times (900 labels) across the raised-cosine ramp, reaches 89.29% Macro-F1 (+16.09 pp over Static DL-IID), and beats Oracle ADWIN (+1.86 pp, 10/10 wins, global Holm-88 p = 0.00493)."
    )
    if inline:
        emit_figure(doc, 5, embed=True)

    doc.add_h2("3.4. Sensitivity, ablation, and explainability audits")
    doc.add_para(
        "Ablation 1 (Table 10 and Fig. 6; 200 runs across 5 seeds and 5 scenarios) confirms that every single-statistic unsupervised monitor suffers a clear blind spot on at least one regime. Both KS-only and PSI-only miss UNSW Official Shift completely (0.0 triggers across all 5 seeds; 84.74% vs. 89.55% for the hybrid monitor, −4.82 pp, p = 0.0004). MMD-only misses 4 of 5 UNSW Official seeds (85.68%, −3.87 pp, p = 0.0078)."
    )
    doc.add_para(
        "Entropy-only catches UNSW Official Shift cleanly (89.60%) but misses shifts on UNSW Sudden Covariate (75.47%, 0.6 triggers), UNSW Pure Unseen (93.88%, p = 0.0183), and CICIDS2017 (51.56%, 0.8 triggers). Supervised Oracle ADWIN fails to trigger on UNSW Pure Unseen (0.0 triggers, −1.47 pp, p = 0.0006), while Periodic K = 4 spends 1,200 labels on stationary traffic and lowers stationary Macro-F1 (−0.52 pp, p = 0.0033). The hybrid label-free monitor is the only unsupervised design covering all five regimes at 0.0% stationary FAR, though MMD-only edges it non-significantly on CICIDS2017 (57.61% vs. 56.00%, p = 0.240)."
    )
    if inline:
        emit_table(doc, 10)
        emit_figure(doc, 6, embed=True)
    doc.add_para(
        "Ablation 2 (Table 11 and Fig. 7; 120 runs across 5 seeds) separates the effects of replay, proximal regularization, query strategy, pseudo-labeling, and label budget. Removing class-balanced replay lowers Macro-F1 on sudden covariate shift (−1.27 pp, 5/5 losses, p = 0.0258) and recurring drift (−1.65 pp, 5/5 losses, p = 0.0623; forgetting rises from 0.43% to 0.70%), while showing no advantage on one-way UNSW Official shift (+0.15 pp, NS). Removing proximal L2 anchoring (setting λ = 0 while keeping replay) changes Macro-F1 by less than 0.1 pp across all three regimes (−0.02 to +0.09 pp, all p ≥ 0.17), confirming that λ = 10^-3^ weight anchoring is redundant once replay is active."
    )
    doc.add_para(
        "Uncertainty-stratified querying yields a small, non-significant edge over uniform random querying at B = 300 (0.00 to +0.54 pp, all p ≥ 0.055) while cutting recurring forgetting from 1.15% to 0.43%. Zero-label high-confidence pseudo-labeling loses on all 5 seeds in every tested regime and breaks down under covariate shift (69.79 ± 24.36%) due to confirmation bias. Budget sweeps show steady gains from B = 100 (86.76–88.42%) to B = 300 (88.87–90.06%), with smaller marginal gains at B = 600 (+0.91 pp on UNSW Official, p = 0.0208; +0.14–0.30 pp NS elsewhere). Finally, across all 8 scenarios and 10 seeds (Fig. 7b), static GA wrapper feature pruning (retaining 9 features on UNSW Full, 8 on UNSW Known, and 30 on CICIDS2017) trails full-feature Static DL-IID in every regime (−0.16 to −13.74 pp)."
    )
    if inline:
        emit_table(doc, 11)
        emit_figure(doc, 7, embed=True)
    doc.add_para(
        "Ablation 3 (Table 12 and Fig. 8; 3 seeds on identical 100-flow balanced post-drift panels and 1,000-flow calibration backgrounds) assesses post-adaptation interpretability. Selective updates preserve high within-explainer feature-ranking stability for both LIME (Spearman ρ = 0.963 on UNSW Official, 0.953 on UNSW Sudden; centered Pearson r = 0.991–0.992) and KernelSHAP (ρ = 0.936 and 0.910; r = 0.961–0.989). Both explainers highlight domain-relevant TTL, TCP window, and connection-state attributes. Top-5 deletion faithfulness also improves after adaptation for LIME (0.127 to 0.215 on Official; 0.198 to 0.291 on Sudden) and KernelSHAP (0.227 to 0.246; 0.212 to 0.299). Even so, cross-explainer rank agreement between LIME and KernelSHAP on the exact same adapted model and flows stays weak to moderate (Spearman ρ = 0.412 on Official, 0.384 on Sudden; Top-10 Jaccard = 0.470–0.508). Auditing 100 flows takes 6.5–11.6 s with LIME and 19.1–23.4 s with KernelSHAP."
    )
    if inline:
        emit_table(doc, 12)
        emit_figure(doc, 8, embed=True)

    doc.add_h2("3.5. Isolated nine-component latency and resource profile")
    doc.add_para(
        "Table 13 and Fig. 9 report warm-up-stabilized latencies across all nine pipeline stages on Apple M1 Pro ARM64 CPU. Single-flow INT8 inference takes 0.40 ms (median 0.36 ms, p95 0.57 ms; 2,509 flows/s). Batched INT8 classification over a full 1,500-flow window completes in 10.58 ms (0.0071 ms/flow; 141,726 flows/s). Penultimate FP32 embedding extraction takes 8.81 ms, PSI computation 15.90 ms, unbiased RBF-kernel MMD 12.41 ms, and predictive entropy 0.04 ms. SciPy's per-feature KS loop across 42 features is the heaviest monitoring stage at 74.40 ms."
    )
    doc.add_para(
        "The six isolated inline and monitoring stages sum to 122.14 ms, yet sequential end-to-end window execution measures 231.71 ms (0.1545 ms/flow; 6,474 flows/s). That ≈109.6 ms overhead exposes CPU thread-pool contention when PyTorch tensor kernels and SciPy statistical routines alternate inside one process. When an alarm fires, shadow FP32 fine-tuning (B = 300, 6 epochs) finishes in 281.91 ms, and dynamic INT8 re-quantization plus atomic model swap adds only 6.62 ms (288.52 ms total)."
    )
    if inline:
        emit_table(doc, 13)
        emit_figure(doc, 9, embed=True)

    # =========================================================================
    # 4. DISCUSSION
    # =========================================================================
    doc.add_h1("4. Discussion")

    doc.add_h2("4.1. Key empirical insights and reconciliation with prior work")
    doc.add_para(
        "These empirical findings directly answer RQ1 through RQ3 and clarify how lightweight adaptive NIDS should be built. Much of the lightweight IDS literature treats compression as an offline static optimization task [1–3,10]. Conversely, continual-learning IDS papers usually test one neural architecture against static baselines without evaluating equivalently adapted tree ensembles [24–26,32–35]. Decoupling label-free monitoring and class-balanced replay from the classifier shows that adaptation produces substantial gains across both model families. It raises Static DL-IID by +8.85 pp on average across seven drift regimes and boosts static XGBoost and LightGBM by +18.21 to +22.92 pp on multi-day CICIDS2017, while revealing clear structural trade-offs between neural and tree learners."
    )

    doc.add_h2("4.2. Why adaptive gradient-boosted trees lead on heterogeneous tabular shifts")
    doc.add_para(
        "A central finding of this study is that Adaptive XGBoost and Adaptive LightGBM significantly outperform A-DL-IID on heterogeneous multi-day and official capture shifts under the exact same drift alarms and label budgets. The day-by-day CICIDS2017 breakdown offers a straightforward mechanical reason. When an emerging attack produces crisp threshold signatures on a few tabular features, such as the tiny packet durations and destination-port bursts of Friday PortScan, axis-aligned tree splits carve out clean decision regions immediately from 300 queried flows."
    )
    doc.add_para(
        "A compact recurrent neural network behaves differently. Six low-learning-rate fine-tuning epochs over a 1.5:1 replay-heavy batch stabilize prior knowledge, yet they also resist sharp boundary shifts on new attack geometry. This observation does not undermine A-DL-IID; instead, it defines its deployment niche. When memory is capped below 160 KB and discrete-shift label budgets are tight (300 labels), A-DL-IID matches or leads every competitor on unseen-attack streams and swaps quantized weights atomically in 6.62 ms."
    )

    doc.add_h2("4.3. Negative design lessons: GA feature pruning, pseudo-labeling, and regularization")
    doc.add_para(
        "Three controlled negative results carry direct engineering value. Offline wrapper GA feature pruning is widely used to shrink lightweight IoT detectors [1,5,9], yet it reduced shift resilience in all eight tested scenarios. Dropping correlated attributes saved only 16–24 KB while costing up to 13.74 pp of Macro-F1 under sudden covariate shift, because pruning strips away natural feature redundancy when distributions move."
    )
    doc.add_para(
        "Zero-label high-confidence pseudo-labeling also proved unreliable, losing on all 5 seeds in every tested regime as miscalibrated post-drift logits reinforced wrong predictions. Bounded, alarm-gated ground-truth querying remains necessary for stable recovery. In addition, once a class-balanced replay buffer is present, proximal L2 weight anchoring (λ = 10^-3^) changes Macro-F1 by under 0.1 pp and can be omitted without loss. This aligns with broader continual-learning findings that experience replay outperforms weight regularization [23]."
    )

    doc.add_h2("4.4. Actionable deployment guidance and explainability boundaries")
    doc.add_para(
        "Four practical guidelines follow from our Pareto, latency, and XAI audits. Practitioners should first select the classifier backbone explicitly along the Pareto frontier. A-DL-IID (132.7–150.7 KB) fits strict edge memory ceilings below 160 KB or minimal discrete-shift label budgets, whereas Adaptive XGBoost (170.8–250.8 KB) or Adaptive LightGBM (379.3–408.4 KB) belong inside the same monitor and replay loop whenever 170–410 KB is available and heterogeneous tabular shifts dominate."
    )
    doc.add_para(
        "Teams should also retain full standardized feature sets rather than applying aggressive offline wrapper pruning. On the systems side, windowed drift checks, especially SciPy KS loops affected by CPU thread-pool contention, should run on an asynchronous telemetry thread so the 0.40 ms single-flow classification path stays isolated. Finally, LIME and KernelSHAP should run strictly offline during SOC incident review. Given their weak cross-explainer rank agreement (ρ = 0.384–0.412), analysts should treat their outputs as complementary local cues rather than interchangeable ground truth."
    )

    doc.add_h2("4.5. Limitations and future directions")
    doc.add_para(
        "Several scope boundaries qualify these findings and point toward future research. Although motivated by edge and IoT security, UNSW-NB15 and CICIDS2017 are enterprise and general TCP/UDP tabular benchmarks. Extending our five-way zero-leakage harness to native IoT protocol telemetry (such as MQTT, CoAP, Zigbee, and Modbus in TON-IoT or Edge-IIoTset) is a necessary next step for external validity. All timings were likewise recorded on an Apple M1 Pro ARM64 workstation rather than physical low-power gateways such as Raspberry Pi or Jetson Nano boards, where hardware-in-the-loop power and latency profiling is needed."
    )
    doc.add_para(
        "Our evaluation focuses on binary intrusion detection, yet sparse minority families already show high FNR (52.2–55.0% on Thursday WebAttacks and 74.4–100% on Friday PortScan). Extending selective replay to continual multi-class tracking across minority attacks remains an open problem. We also assume that queried labels (B = 300) arrive cleanly before the next window starts, whereas real SOC workflows involve verification lag and analyst label noise. Stationary-calibrated thresholds target operational shifts rather than adaptive adversaries deliberately pacing drift below detection bounds. Finally, while 100/100 runtime certificates guarantee zero record-level overlap across splits and windows, public CSV benchmarks contain inherent identical feature rows [39,41]. Static GA masks for the GA baseline were selected on seed 42 and reused across seeds 100–909, which cannot inflate any proposed-method result because GA pruning consistently lagged full-feature baselines."
    )

    # =========================================================================
    # 5. CONCLUSION
    # =========================================================================
    doc.add_h1("5. Conclusion")
    doc.add_para(
        "This study developed and evaluated a model-agnostic, label-free hybrid drift-monitoring and selective-adaptation framework for lightweight network intrusion detection across 1,287 zero-leakage prequential runs on UNSW-NB15 and CICIDS2017. Rather than positioning one classifier as universally best, the results define a clear size, label-budget, and accuracy Pareto frontier. Stationary-calibrated input, representation, and entropy monitoring paired with bounded querying (B = 300) and class-balanced replay removes single-detector blind spots at 0.0% stationary false alarms. This holds across both quantized neural (A-DL-IID, 132.7–150.7 KB, 6.62 ms atomic swap) and gradient-boosted tree (Adaptive XGBoost, 170.8–250.8 KB; Adaptive LightGBM, 379.3–408.4 KB) backbones."
    )
    doc.add_para(
        "Unconfounded ablations also establish concrete engineering boundaries regarding offline GA feature pruning, zero-label pseudo-labeling collapse, redundant proximal L2 anchoring, CPU thread-pool contention during inline monitoring, and LIME-versus-KernelSHAP disagreement. Future work will extend this leakage-free protocol to native IoT protocol benchmarks, physical low-power ARM edge gateways, multi-class minority-attack tracking, and delayed or noisy SOC labelling workflows."
    )

    # =========================================================================
    # MANDATORY ELSEVIER DECLARATIONS
    # =========================================================================
    doc.add_h1("CRediT authorship contribution statement")
    doc.add_para(
        "**[Author 1 Full Name]:** Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing – original draft, Visualization. **[Author 2 Full Name]:** Supervision, Methodology, Validation, Writing – review & editing. **[Author 3 Full Name]:** Resources, Writing – review & editing.",
        no_indent=True,
    )

    doc.add_h1("Funding")
    doc.add_para(
        "This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.",
        no_indent=True,
    )

    doc.add_h1("Declaration of competing interest")
    doc.add_para(
        "The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.",
        no_indent=True,
    )

    doc.add_h1("Data availability")
    doc.add_para(
        "Both benchmark datasets are publicly available from their original institutional repositories: UNSW-NB15 (Australian Centre for Cyber Security, UNSW Canberra: https://research.unsw.edu.au/projects/unsw-nb15-dataset) and CICIDS2017 (Canadian Institute for Cybersecurity, University of New Brunswick: https://www.unb.ca/cic/datasets/ids-2017.html). All source code, five-way zero-leakage split scripts, experimental manifests, statistical test matrices, publication asset generators, and four executable Jupyter / Google Colab notebooks are openly available at https://github.com/aravindjey/A-DL-IID.",
        no_indent=True,
    )

    doc.add_h1("Ethics statement")
    doc.add_para(
        "This study analyzes exclusively public, anonymized network-traffic benchmark datasets (UNSW-NB15 and CICIDS2017) containing no human-subject, clinical, or personally identifiable information. Institutional review board approval and informed consent were therefore not required.",
        no_indent=True,
    )

    doc.add_h1("Acknowledgements")
    doc.add_para(
        "[Optional: Acknowledge faculty mentors, colleagues, or institutional computing resources that supported this research without meeting authorship criteria.]",
        no_indent=True,
    )

    # =========================================================================
    # REFERENCES (ALL 50 VERIFIED)
    # =========================================================================
    doc.add_h1("References", page_break_before=True)
    for ref in _load_references():
        doc.add_reference(ref)

    # =========================================================================
    # SEPARATE-FIGURE PORTAL COPY ONLY: TABLES & FIGURE CAPTIONS AT BACK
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
