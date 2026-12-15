"""Generate a two-column IEEE Access-style Microsoft Word (.docx) manuscript matching
the visual layout of published IEEE Access research articles (e.g., Khan et al., 2025):

  - Blue (#00629B) RESEARCH ARTICLE badge, full-width Title, ALL-CAPS Authors,
    ABSTRACT, and INDEX TERMS
  - True two-column body layout with continuous full-width breaks for wide tables
    (TABLE 1-TABLE 13) and 300-DPI figures (FIGURE 1-FIGURE 9) placed inline
  - Roman section hierarchy:
      I. INTRODUCTION
      II. LITERATURE SURVEY
      III. METHODOLOGY (with Algorithm 1, 11 equations, Architecture & Hyperparams)
      IV. RESULTS AND DISCUSSION
      V. CONCLUSION AND FUTURE SCOPE
      STATEMENTS AND DECLARATIONS
      ACKNOWLEDGEMENT
      REFERENCES (all 50 verified references in 2-column IEEE format)
      Author Biography placeholders
  - Running header and centered page numbers (suppressed on page 1)

Output:
  - research/publication/A_DL_IID_IEEE_Access_2Column.docx
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

from experiments.v2.build_elsevier_docx import (
    CONTENT_TYPES_XML,
    FOOTER1_XML,
    PUB_DIR,
    RELS_XML,
    SETTINGS_XML,
    DocxBuilder,
    _load_references,
    _runs_from_inline,
    emit_figure,
    emit_table,
)

IEEE_OUT = PUB_DIR / "A_DL_IID_IEEE_Access_2Column.docx"
IEEE_BLUE = "00629B"

IEEE_HEADER_XML = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:p>
    <w:pPr>
      <w:jc w:val="right"/>
      <w:pBdr><w:bottom w:val="single" w:sz="6" w:space="4" w:color="{IEEE_BLUE}"/></w:pBdr>
      <w:spacing w:after="60"/>
    </w:pPr>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>
        <w:b/>
        <w:sz w:val="17"/>
        <w:szCs w:val="17"/>
        <w:color w:val="{IEEE_BLUE}"/>
      </w:rPr>
      <w:t xml:space="preserve">[Author 1] et al.: </w:t>
    </w:r>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>
        <w:sz w:val="17"/>
        <w:szCs w:val="17"/>
        <w:color w:val="333333"/>
      </w:rPr>
      <w:t>Model-Agnostic Drift Detection and Selective Adaptation for Lightweight NIDS</w:t>
    </w:r>
  </w:p>
</w:hdr>
"""

IEEE_STYLES_XML = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:docDefaults>
    <w:rPrDefault>
      <w:rPr>
        <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>
        <w:sz w:val="19"/>
        <w:szCs w:val="19"/>
        <w:color w:val="1A1A1A"/>
      </w:rPr>
    </w:rPrDefault>
    <w:pPrDefault>
      <w:pPr>
        <w:spacing w:after="90" w:line="236" w:lineRule="auto"/>
      </w:pPr>
    </w:pPrDefault>
  </w:docDefaults>

  <w:style w:type="paragraph" w:default="1" w:styleId="Normal">
    <w:name w:val="Normal"/>
    <w:pPr>
      <w:jc w:val="both"/>
      <w:spacing w:after="90" w:line="236" w:lineRule="auto"/>
    </w:pPr>
  </w:style>

  <w:style w:type="paragraph" w:styleId="Heading1">
    <w:name w:val="heading 1"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr>
      <w:keepNext/>
      <w:jc w:val="left"/>
      <w:spacing w:before="200" w:after="70" w:line="230" w:lineRule="auto"/>
      <w:outlineLvl w:val="0"/>
    </w:pPr>
    <w:rPr>
      <w:b/>
      <w:sz w:val="21"/>
      <w:szCs w:val="21"/>
      <w:color w:val="{IEEE_BLUE}"/>
    </w:rPr>
  </w:style>

  <w:style w:type="paragraph" w:styleId="Heading2">
    <w:name w:val="heading 2"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr>
      <w:keepNext/>
      <w:jc w:val="left"/>
      <w:spacing w:before="150" w:after="55" w:line="230" w:lineRule="auto"/>
      <w:outlineLvl w:val="1"/>
    </w:pPr>
    <w:rPr>
      <w:b/>
      <w:i/>
      <w:sz w:val="19"/>
      <w:szCs w:val="19"/>
      <w:color w:val="112B4A"/>
    </w:rPr>
  </w:style>

  <w:style w:type="paragraph" w:styleId="TableCaption">
    <w:name w:val="Table Caption"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr>
      <w:keepNext/>
      <w:jc w:val="left"/>
      <w:spacing w:before="140" w:after="55" w:line="220" w:lineRule="auto"/>
    </w:pPr>
    <w:rPr>
      <w:b/>
      <w:sz w:val="18"/>
      <w:szCs w:val="18"/>
      <w:color w:val="{IEEE_BLUE}"/>
    </w:rPr>
  </w:style>

  <w:style w:type="paragraph" w:styleId="Reference">
    <w:name w:val="Reference"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr>
      <w:jc w:val="both"/>
      <w:ind w:left="340" w:hanging="340"/>
      <w:spacing w:after="55" w:line="216" w:lineRule="auto"/>
    </w:pPr>
    <w:rPr>
      <w:sz w:val="16"/>
      <w:szCs w:val="16"/>
    </w:rPr>
  </w:style>
</w:styles>
"""


class IeeeAccessBuilder(DocxBuilder):
    """Extends DocxBuilder with IEEE Access styling and 1-col <-> 2-col continuous breaks."""

    def _sect_pr_xml(self, num_cols: int, continuous: bool) -> str:
        stype = '<w:type w:val="continuous"/>' if continuous else ""
        cols = f'<w:cols w:num="{num_cols}" w:space="320"/>' if num_cols > 1 else '<w:cols w:num="1"/>'
        return (
            "<w:sectPr>"
            '<w:headerReference w:type="default" r:id="rId3"/>'
            '<w:footerReference w:type="default" r:id="rId4"/>'
            "<w:titlePg/>"
            f"{stype}"
            '<w:pgSz w:w="12240" w:h="15840"/>'
            '<w:pgMar w:top="1080" w:right="1080" w:bottom="1080" w:left="1080" w:header="520" w:footer="520" w:gutter="0"/>'
            f"{cols}"
            "</w:sectPr>"
        )

    def end_section_columns(self, closing_cols: int) -> None:
        """Close the current continuous section with `closing_cols` columns so the next block changes layout."""
        self.blocks.append(f"<w:p><w:pPr>{self._sect_pr_xml(closing_cols, continuous=True)}</w:pPr></w:p>")

    def add_badge(self) -> None:
        self.blocks.append(
            "<w:tbl><w:tblPr>"
            '<w:tblW w:w="10080" w:type="dxa"/>'
            '<w:tblBorders><w:top w:val="none"/><w:bottom w:val="single" w:sz="12" w:space="0" w:color="00629B"/>'
            '<w:left w:val="none"/><w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/></w:tblBorders>'
            "</w:tblPr>"
            '<w:tblGrid><w:gridCol w:w="2600"/><w:gridCol w:w="7480"/></w:tblGrid>'
            "<w:tr><w:tc>"
            f'<w:tcPr><w:tcW w:w="2600" w:type="dxa"/><w:shd w:val="clear" w:color="auto" w:fill="{IEEE_BLUE}"/></w:tcPr>'
            '<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="40" w:after="40"/></w:pPr>'
            '<w:r><w:rPr><w:b/><w:sz w:val="20"/><w:color w:val="FFFFFF"/></w:rPr><w:t>RESEARCH ARTICLE</w:t></w:r></w:p>'
            "</w:tc><w:tc>"
            '<w:tcPr><w:tcW w:w="7480" w:type="dxa"/><w:vAlign w:val="bottom"/></w:tcPr>'
            '<w:p><w:pPr><w:jc w:val="right"/><w:spacing w:after="30"/></w:pPr>'
            f'<w:r><w:rPr><w:b/><w:sz w:val="22"/><w:color w:val="{IEEE_BLUE}"/></w:rPr><w:t>IEEE Access Style Manuscript Draft</w:t></w:r></w:p>'
            "</w:tc></w:tr></w:tbl>"
            '<w:p><w:pPr><w:spacing w:after="80"/></w:pPr></w:p>'
        )

    def add_ieee_title(self, text: str) -> None:
        self.blocks.append(
            '<w:p><w:pPr><w:jc w:val="left"/><w:spacing w:before="40" w:after="120" w:line="280" w:lineRule="auto"/></w:pPr>'
            f'{_runs_from_inline(text, base_sz=38, base_bold=True, color=IEEE_BLUE)}</w:p>'
        )

    def add_ieee_authors(self) -> None:
        self.blocks.append(
            '<w:p><w:pPr><w:jc w:val="left"/><w:spacing w:after="45"/></w:pPr>'
            f'{_runs_from_inline("**[AUTHOR 1 FULL NAME]**^1^, **[AUTHOR 2 FULL NAME]**^1^, AND **[AUTHOR 3 FULL NAME]**^1^", base_sz=21, color="111111")}</w:p>'
        )
        self.blocks.append(
            '<w:p><w:pPr><w:jc w:val="left"/><w:spacing w:after="35"/></w:pPr>'
            f'{_runs_from_inline("^1^[Department, Institution, City, State/Province, Postal Code, Country]", base_sz=17, color="333333")}</w:p>'
        )
        self.blocks.append(
            '<w:p><w:pPr><w:jc w:val="left"/><w:spacing w:after="130"/></w:pPr>'
            f'{_runs_from_inline("Corresponding author: [Author 1 Full Name] ([email address]).", base_sz=17, base_italic=True, color="333333")}</w:p>'
        )

    def add_ieee_abstract_box(self, abstract: str, index_terms: str) -> None:
        self.blocks.append(
            '<w:p><w:pPr><w:jc w:val="both"/><w:ind w:left="140"/>'
            f'<w:pBdr><w:left w:val="single" w:sz="16" w:space="8" w:color="{IEEE_BLUE}"/></w:pBdr>'
            '<w:spacing w:after="110" w:line="240" w:lineRule="auto"/></w:pPr>'
            f'{_runs_from_inline("**ABSTRACT**   ", base_sz=19, color=IEEE_BLUE)}'
            f'{_runs_from_inline(abstract, base_sz=19, color="1A1A1A")}</w:p>'
        )
        self.blocks.append(
            '<w:p><w:pPr><w:jc w:val="both"/><w:ind w:left="140"/>'
            f'<w:pBdr><w:left w:val="single" w:sz="16" w:space="8" w:color="{IEEE_BLUE}"/></w:pBdr>'
            '<w:spacing w:after="140" w:line="236" w:lineRule="auto"/></w:pPr>'
            f'{_runs_from_inline("**INDEX TERMS**   ", base_sz=19, color=IEEE_BLUE)}'
            f'{_runs_from_inline(index_terms, base_sz=19, color="1A1A1A")}</w:p>'
        )

    def add_h1(self, text: str, page_break_before: bool = False) -> None:
        pb = "<w:pageBreakBefore/>" if page_break_before else ""
        self.blocks.append(
            f'<w:p><w:pPr><w:pStyle w:val="Heading1"/>{pb}</w:pPr>'
            f'{_runs_from_inline(text, base_sz=21, base_bold=True, color=IEEE_BLUE)}</w:p>'
        )

    def add_h2(self, text: str) -> None:
        self.blocks.append(
            '<w:p><w:pPr><w:pStyle w:val="Heading2"/></w:pPr>'
            f'{_runs_from_inline(text, base_sz=19, base_bold=True, base_italic=True, color="112B4A")}</w:p>'
        )

    def add_para(self, text: str, jc: str = "both", space_after: int = 90) -> None:
        self.blocks.append(
            f'<w:p><w:pPr><w:jc w:val="{jc}"/><w:spacing w:after="{space_after}" w:line="236" w:lineRule="auto"/></w:pPr>'
            f'{_runs_from_inline(text, base_sz=19)}</w:p>'
        )

    def add_bullet(self, text: str, prefix: str = "• ") -> None:
        self.blocks.append(
            '<w:p><w:pPr><w:jc w:val="both"/><w:ind w:left="340" w:hanging="220"/>'
            '<w:spacing w:after="65" w:line="230" w:lineRule="auto"/></w:pPr>'
            f'<w:r><w:rPr><w:b/><w:sz w:val="19"/></w:rPr><w:t xml:space="preserve">{escape(prefix)}</w:t></w:r>'
            f'{_runs_from_inline(text, base_sz=19)}</w:p>'
        )

    def add_equation(self, eq_text: str, eq_num: str) -> None:
        # Compact 2-column-width equation table (4,880 twips ≈ 3.39 in)
        tbl = (
            "<w:tbl><w:tblPr>"
            '<w:tblW w:w="4800" w:type="dxa"/>'
            "<w:tblBorders>"
            '<w:top w:val="none"/><w:bottom w:val="none"/><w:left w:val="none"/>'
            '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
            "</w:tblBorders>"
            '<w:tblCellMar><w:top w:w="30" w:type="dxa"/><w:bottom w:w="30" w:type="dxa"/>'
            '<w:left w:w="20" w:type="dxa"/><w:right w:w="20" w:type="dxa"/></w:tblCellMar>'
            "</w:tblPr>"
            '<w:tblGrid><w:gridCol w:w="4260"/><w:gridCol w:w="540"/></w:tblGrid>'
            "<w:tr><w:trPr><w:cantSplit/></w:trPr>"
            '<w:tc><w:tcPr><w:tcW w:w="4260" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
            '<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:after="0" w:line="220" w:lineRule="auto"/></w:pPr>'
            f'{_runs_from_inline(eq_text, base_sz=17, color="111111")}</w:p></w:tc>'
            '<w:tc><w:tcPr><w:tcW w:w="540" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
            '<w:p><w:pPr><w:jc w:val="right"/><w:spacing w:after="0" w:line="220" w:lineRule="auto"/></w:pPr>'
            f'<w:r><w:rPr><w:sz w:val="17"/><w:color w:val="333333"/></w:rPr><w:t>({escape(eq_num)})</w:t></w:r>'
            "</w:p></w:tc>"
            "</w:tr></w:tbl>"
            '<w:p><w:pPr><w:spacing w:after="45"/></w:pPr></w:p>'
        )
        self.blocks.append(tbl)

    def add_reference(self, ref_text: str) -> None:
        self.blocks.append(
            f'<w:p><w:pPr><w:pStyle w:val="Reference"/></w:pPr>{_runs_from_inline(ref_text, base_sz=16)}</w:p>'
        )

    def add_bio(self, name_caps: str, bio_text: str) -> None:
        self.blocks.append(
            '<w:p><w:pPr><w:jc w:val="both"/><w:spacing w:before="100" w:after="90" w:line="224" w:lineRule="auto"/></w:pPr>'
            f'{_runs_from_inline(f"**{name_caps}** ", base_sz=18, color=IEEE_BLUE)}'
            f'{_runs_from_inline(bio_text, base_sz=18, color="222222")}</w:p>'
        )

    def emit_full_width(self, fn) -> None:
        """Temporarily switch from 2-column prose to 1-column full width for crisp wide tables/figures, then resume 2-col."""
        self.end_section_columns(closing_cols=2)
        fn()
        self.end_section_columns(closing_cols=1)

    def write_ieee(self, docx_path: Path) -> None:
        final_sect = self._sect_pr_xml(num_cols=2, continuous=True)
        doc_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document'
            ' xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
            ' xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
            ' xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"'
            ' xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'
            ' xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f"<w:body>{''.join(self.blocks)}{final_sect}</w:body>"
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
            zf.writestr("word/styles.xml", IEEE_STYLES_XML)
            zf.writestr("word/settings.xml", SETTINGS_XML)
            zf.writestr("word/header1.xml", IEEE_HEADER_XML)
            zf.writestr("word/footer1.xml", FOOTER1_XML)
            zf.writestr("word/document.xml", doc_xml)
            for _, media_name, data in self.images:
                zf.writestr(f"word/media/{media_name}", data)


def build_ieee_access_docx() -> None:
    doc = IeeeAccessBuilder()

    # =========================================================================
    # FULL-WIDTH HEADER BANNER (1 COLUMN)
    # =========================================================================
    doc.add_badge()
    doc.add_ieee_title(
        "A Model-Agnostic Framework for Drift Detection and Selective Adaptation in Lightweight Network Intrusion Detection Systems"
    )
    doc.add_ieee_authors()
    doc.add_ieee_abstract_box(
        abstract=(
            "Lightweight network intrusion detection systems (NIDS) increasingly rely on quantized neural models or compact tree ensembles to satisfy tight gateway memory and latency budgets. Once trained offline and frozen, however, static classifiers deteriorate sharply when operational network traffic evolves across capture sessions, day-to-day workloads, or previously unseen attack families, while practical security operations centers (SOCs) rarely possess immediate ground-truth labels for supervised drift monitoring. This paper presents a model-agnostic, label-free hybrid drift-monitoring and selective-adaptation framework that decouples shift detection and continual updating from the underlying classifier backbone. The monitor combines stationary-calibrated input-space statistics (top-k Kolmogorov–Smirnov distance and Population Stability Index), representation-space unbiased RBF-kernel Maximum Mean Discrepancy when latent embeddings exist, and output-space predictive entropy inside a cooldown-gated trigger. Upon confirmed drift, the system requests a bounded annotation budget (B = 300 flows per alarm) and updates the active model via class-balanced experience replay. Evaluated across 1,287 prequential runs (10 seeds × 8 stationary and non-stationary regimes × 12 models, plus 320 unconfounded ablations, 6 controlled 100-flow explainability audits, and an isolated 9-component latency profile) on UNSW-NB15 and CICIDS2017 under programmatically verified five-way disjoint splits (100/100 zero-overlap certificates), our results establish an explicit size–labels–accuracy Pareto frontier. Coupling the framework to an INT8-quantized DNN-BiLSTM backbone (A-DL-IID, 132.7–150.7 KB) yields unanimous 10/10-seed improvements over static neural baselines across all seven drift regimes (+1.50 to +32.42 percentage points), maintains 0.0% stationary false alarms, and matches or leads all competitors on unseen-attack streams (94.81% pure unseen; 93.52% unseen with covariate shift) using 300 labels. Applying the exact same framework to gradient-boosted trees (Adaptive XGBoost, 170.8–250.8 KB; Adaptive LightGBM, 379.3–408.4 KB) significantly outperforms A-DL-IID on heterogeneous multi-day and official capture shifts (+7.63 to +8.66 percentage points on CICIDS2017; +2.91 to +2.93 percentage points on UNSW official, global Holm-88 p ≤ 0.00485) at 1.3×–3.0× larger footprint. Unconfounded ablations further show that hybrid monitoring eliminates single-detector blind spots, class-balanced replay drives covariate and recurring stability whereas proximal L2 regularization (λ = 10^-3^) contributes less than 0.1 percentage points, static genetic-algorithm feature pruning degrades shift robustness across all eight regimes (-0.16 to -13.74 percentage points), zero-label pseudo-labeling collapses on 5/5 seeds, and LIME versus KernelSHAP exhibit low cross-explainer rank agreement (Spearman ρ = 0.384–0.412) despite strong individual post-adaptation stability (ρ = 0.910–0.963)."
        ),
        index_terms="Concept drift, dynamic quantization, explainable artificial intelligence, experience replay, gradient boosted decision trees, label-free drift detection, lightweight deep learning, network intrusion detection.",
    )

    # Switch from 1-column Title/Abstract header into 2-column IEEE body!
    doc.end_section_columns(closing_cols=1)

    # =========================================================================
    # I. INTRODUCTION
    # =========================================================================
    doc.add_h1("I. INTRODUCTION")
    doc.add_para(
        "Modern enterprise, campus, and edge networks carry an expanding volume of heterogeneous traffic generated by workstations, cloud microservices, and resource-constrained connected devices [1], [12], [42]. Signature-based intrusion detection remains reliable against known exploits, yet it cannot generalize to novel attack variants, obfuscated payloads, or rapidly changing network topologies. Machine learning (ML) and deep learning (DL) network intrusion detection systems (NIDS) have therefore emerged as a primary defense for flagging malicious flows automatically from flow-level telemetry. To satisfy strict gateway memory and latency ceilings, recent studies have prioritized compact architectures—including quantized deep neural network–bidirectional long short-term memory (DNN-BiLSTM) hybrids [1]–[3], lightweight convolutional-recurrent networks [4]–[6], compact gateway neural models [8], and pruned or distilled detectors [10], [11]."
    )
    doc.add_para(
        "A prominent example in this lineage is DL-IID, proposed by Khan et al. [1], which pairs a wrapper genetic algorithm (GA) for feature selection with a compact DNN-BiLSTM classifier, post-training INT8 dynamic quantization (shrinking serialized weights to roughly 108–151 KB), and Local Interpretable Model-Agnostic Explanations (LIME) [36]. Despite impressive accuracy on stationary test splits, offline-trained lightweight NIDS share a critical operational vulnerability: real network traffic is inherently non-stationary [15], [16], [30], [31]. Firmware upgrades, service churn, routing shifts, and emerging attack families continually alter both the input feature distribution P~t~(X) (covariate drift) and the conditional threat boundary P~t~(Y | X) (real concept drift). In our multi-day and controlled evaluations, deploying a frozen INT8 DNN-BiLSTM causes Macro-F1 to drop by 4.7 to 18.7 percentage points (pp) on UNSW-NB15 and collapse to 48.46% on multi-day CICIDS2017 traffic, while static gradient-boosted trees degrade by up to 22.9 pp."
    )
    doc.add_para(
        "Addressing non-stationary traffic inside practical lightweight NIDS requires resolving four coupled operational constraints simultaneously: (1) continuous ground-truth labels are unavailable in real SOCs, rendering error-driven monitors like ADWIN [17] impractical for live triggering [30]; (2) single unsupervised drift statistics suffer severe blind spots across distinct shift modalities [22]; (3) existing adaptive NIDS bind adaptation to a single neural backbone while omitting fair comparisons against equivalently adapted tabular tree ensembles [43], [44] or leaking calibration/replay data across evaluation streams [30], [39]; and (4) lightweight IDS evaluations rarely isolate windowed monitoring overhead, CPU thread contention, atomic swap cost, or quantitative post-adaptation LIME-versus-KernelSHAP faithfulness [37], [38]."
    )
    doc.add_para(
        "In this study, we extend the lightweight DL-IID lineage into a model-agnostic, label-free drift-monitoring and selective-adaptation framework capable of driving quantized neural networks (A-DL-IID) and lightweight gradient-boosted trees (Adaptive XGBoost and Adaptive LightGBM) under identical prequential budgets. The main contributions of this work are explicitly organized into methodological/analytical and systems/engineering advances:"
    )
    doc.add_bullet(
        "**Model-agnostic label-free monitoring and selective adaptation:** We formalize a stationary-calibrated, cooldown-gated hybrid monitor (KS, PSI, unbiased RBF-kernel MMD^2^, and predictive entropy) coupled with bounded uncertainty-stratified querying (B = 300) and class-balanced experience replay that interfaces identically with quantized neural and GBDT backbones.",
        prefix="1) ",
    )
    doc.add_bullet(
        "**Empirical proof of detector complementarity and Pareto frontier:** Across 10 seeds and 8 cleanly separated regimes (960 comparative runs plus 200 detector ablations), we show that hybrid monitoring eliminates single-detector blind spots at 0.0% stationary false-alarm rate (FAR), and establish an actionable size–labels–accuracy Pareto frontier separating A-DL-IID (132.7–150.7 KB) from Adaptive XGBoost (170.8–250.8 KB) and Adaptive LightGBM (379.3–408.4 KB).",
        prefix="2) ",
    )
    doc.add_bullet(
        "**Unconfounded negative and mechanistic design findings:** Through isolated ablations (120 component runs and 6 controlled 100-flow XAI audits), we prove that static GA pruning degrades shift robustness across all 8 regimes, zero-label pseudo-labeling consistently collapses, proximal L2 anchoring (λ = 10^-3^) is redundant once replay is active, and LIME versus KernelSHAP exhibit weak cross-explainer rank agreement despite strong individual post-adaptation stability.",
        prefix="3) ",
    )
    doc.add_bullet(
        "**Zero-leakage prequential harness and isolated nine-component latency profile:** We engineer a five-way stratified disjoint splitting harness verified by 100/100 runtime overlap certificates and profile every inline, monitoring, fine-tuning, and atomic INT8 swap stage on Apple M1 Pro ARM64 hardware.",
        prefix="4) ",
    )
    doc.add_para(
        "The remainder of this paper is organized as follows. Section II reviews related lightweight, drift-adaptive, and explainable NIDS literature. Section III presents the datasets, five-way disjoint splitting protocol, mathematical formulation, and Algorithm 1. Section IV presents comparative results, Pareto trade-offs, per-day CICIDS2017 diagnosis, isolated latency profiling, ablations, and limitations. Section V concludes the study and outlines future work. Table 2 summarizes all abbreviations and mathematical notations."
    )

    # =========================================================================
    # II. LITERATURE SURVEY
    # =========================================================================
    doc.add_h1("II. LITERATURE SURVEY")
    doc.add_para(
        "Lightweight intrusion detection systems aim to reduce memory footprint and inference latency without forfeiting detection sensitivity. Kitsune [18] pioneered compact ensembles of lightweight autoencoders for online gateway anomaly detection, while Realguard [8] demonstrated millisecond-level neural inference on edge routers. Subsequent works paired convolutional and recurrent layers (CNN-BiLSTM, DNN-BiLSTM, GRU) to capture nonlinear feature interactions on UNSW-NB15 and IoT benchmarks [4]–[7], [12]–[14]. Wang et al. [2] applied post-training dynamic INT8 quantization to DNN-BiLSTM intrusion detectors, followed by Misrak and Melaku [3] and Khan et al. [1] (DL-IID), who integrated wrapper GA feature selection and single-instance LIME explanations. More recently, Benaddi et al. [10] and Udurume et al. [11] explored SHAP-guided feature pruning and knowledge-distilled Kronecker networks. Crucially, all of these lightweight classifiers assume stationary traffic distributions after offline training and do not test whether static feature pruning survives distribution shift [5], [9]."
    )
    doc.add_para(
        "Concept drift adaptation in streaming systems was formalized by Gama et al. [15] and Lu et al. [16], distinguishing virtual covariate shift from real concept drift alongside strict prequential evaluation. Classical supervised detectors such as ADWIN [17] and Hoeffding Adaptive Trees (HAT) [47] provide formal error bounds and have recently been benchmarked in leak-free streaming IDS setups using River [31], [48], yet they assume continuous ground-truth label streams rarely available in real SOCs [19], [20], [30]. Unsupervised shift detectors—including Equal-Intensity k-Means [21], KS ensembles [27], and Gaussian-kernel MMD [35], [46]—reduce label dependence, though empirical surveys show that no single unsupervised statistic reliably detects all shift modalities [22]. Recent continual-learning NIDS proposals—including AOC-IDS [24], ReCDA [25], multi-agent online deep learning [26], GDD-MKA [33], LoRA-adapted GRU autoencoders [34], DRIFT-CL [32], and replay-based continual IDS [28]—confirm that experience replay consistently outperforms pure parameter regularization [23]. Yet these frameworks remain tied to single neural architectures and omit fair adaptive GBDT baselines [43], [44]."
    )
    doc.add_para(
        "Explainable intrusion detection (X-IDS) predominantly employs post-hoc perturbation explainers such as LIME [36] and KernelSHAP [45] to support analyst alert triage [29], [37], [38]. Gaspar et al. [37] highlighted runtime and stability trade-offs between LIME and SHAP on static MLP classifiers, while Neupane et al. [38] noted that most X-IDS papers rely on small qualitative snapshots rather than auditing post-adaptation rank stability, cross-explainer consistency, and deletion faithfulness on identical drifted traffic. Table 1 synthesizes these representative works alongside our proposed model-agnostic framework."
    )

    # Full-width TABLE 1 & TABLE 2 right inside Section II!
    doc.emit_full_width(lambda: (emit_table(doc, 1, ieee_caps=True), emit_table(doc, 2, ieee_caps=True)))

    # =========================================================================
    # III. METHODOLOGY
    # =========================================================================
    doc.add_h1("III. METHODOLOGY")
    doc.add_para(
        "Fig. 1 presents the overall architecture of our model-agnostic label-free drift-monitoring and selective-adaptation framework, and Algorithm 1 outlines its complete prequential workflow. Unlike monolithic adaptive neural pipelines, the framework isolates deployment inference, stationary-calibrated shift detection, bounded querying, and class-balanced experience replay behind three standard classifier primitives: predict_proba(X), optional extract_embeddings(X) (for neural backbones), and adapt(X~mix~, y~mix~)."
    )

    # Full-width FIGURE 1 & Algorithm 1 right at the start of Methodology!
    def _emit_fig1_and_alg1() -> None:
        emit_figure(doc, 1, embed=True, ieee_caps=True, max_width_in=6.7)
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

    doc.emit_full_width(_emit_fig1_and_alg1)

    doc.add_h2("A. DETAILS OF THE DATASETS AND DRIFT SCENARIOS")
    doc.add_para(
        "All experiments use two public enterprise/mixed network-flow benchmarks: UNSW-NB15 [40] and CICIDS2017 [41]. UNSW-NB15 comprises an official 175,341-flow training capture (68.06% attack across nine attack families) and an 82,332-flow official testing capture (55.06% attack) exhibiting a genuine inter-capture shift, yielding d = 42 clean features after stripping id, attack_cat, and label. CICIDS2017 captures five chronological working days via CICFlowMeter (d = 78 clean flow features); we initialize strictly on Tuesday plus the first 70% of Wednesday (76,499 flows) and stream chronologically across late Wednesday (Wed In-Dist), Thursday WebAttacks, Friday DDoS, and Friday PortScan. We explicitly note that UNSW-NB15 and CICIDS2017 are enterprise/general flow benchmarks rather than native IoT protocol captures (e.g., MQTT/CoAP/Modbus)."
    )
    doc.add_para(
        "To eliminate confounding across shift mechanisms, we evaluate eight cleanly separated scenarios: (1) UNSW Stationary (18 non-overlapping in-distribution windows of 1,500 flows); (2) UNSW Official Shift (w = 0..5 training pool → w = 6..17 official test capture); (3) CICIDS2017 Natural Multi-Day (15 chronological 2,000-flow windows across Wed tail, Thu WebAttacks, Fri DDoS, and Fri PortScan); (4) UNSW Pure Unseen Attacks (trained on Normal + 3 known families [Generic, Exploits, Fuzzers; 147,577 flows], injecting 6 same-capture unseen families [DoS, Reconnaissance, Analysis, Backdoor, Shellcode, Worms; 27,764 flows] at w = 6 with strictly zero covariate shift, cov = 0.0); (5) UNSW Unseen + Covariate (same unseen split paired with 0.55-intensity covariate shift at w = 6); (6) UNSW Sudden Covariate (abrupt feature shift at w = 6); (7) UNSW Gradual Covariate (0.0 intensity for w < 6, ramping smoothly along a raised-cosine curve across w = 6..12); and (8) UNSW Recurring Regime (alternating A → B → A → B every 4 windows)."
    )

    doc.add_h2("B. DATA PREPROCESSING AND FIVE-WAY DISJOINT SPLITTING")
    doc.add_para(
        "Every record receives a globally unique 64-bit sample_id prior to splitting. Training-capture data is partitioned into five strictly disjoint stratified subsets: train (60% UNSW / 70% CICIDS init), val (10% / 14%, early stopping only), ref_cal (5% / 8%, unlabeled drift calibration), replay_init (5% / 8%, initial replay seeding), and stream_pool (20% UNSW; strictly future captures for CICIDS2017). Non-finite CICIDS values are imputed using training-split medians, categorical UNSW fields (proto, service, state) are ordinal-encoded with unseen-category fallback, and TabularIDSPreprocessor standardizes all features strictly on train only. Automated runtime assertions verify empty pairwise intersections and zero inter-window duplicates across all 10 seeds (100/100 certificates passed, Table 5)."
    )

    doc.add_h2("C. MODEL-AGNOSTIC LABEL-FREE DRIFT MONITORING")
    doc.add_para(
        "At window w, the active deployed model first predicts on all N~w~ flows prior to any drift check (strict test-first evaluation). The hybrid monitor then computes up to four complementary label-free statistics against reference state R~w~: top-k mean two-sample KS distance (k = min(5, d)), top-k mean decile PSI (Laplace smoothing ε = 10^-6^), unbiased RBF-kernel MMD^2^ [46] over m = 300 penultimate embeddings (for neural backbones), and standardized predictive entropy shift:"
    )
    doc.add_equation("s~KS~(w) = (1/k) Σ~r=1..k~ D~KS~^((r))^", "1")
    doc.add_equation("s~PSI~(w) = (1/k) Σ~r=1..k~ Σ~b=1..10~ (q~w,b~−p~ref,b~) ln((q~w,b~+ε)/(p~ref,b~+ε))", "2")
    doc.add_equation("s~MMD~(w) = MMD^2^~u~(Z~ref~, Z~w~)", "3")
    doc.add_equation("s~Ent~(w) = |H̄~w~ − μ~H~| / (σ~H~ + 10^-4^)", "4")
    doc.add_para(
        "Prior to deployment, B~cal~ = 20 disjoint stationary sub-windows are bootstrapped from ref_cal to calibrate conservative upper bounds τ~m~ floored by safety minimums τ~m~^min^ (Table 4). The normalized composite drift score fuses active signals via:"
    )
    doc.add_equation("τ~m~ = max(τ~m~^min^, μ~m~^cal^ + κ·σ~m~^cal^),  S~w~ = max~m∈A~(s~m~(w)/τ~m~)", "5")
    doc.add_para(
        "An alarm triggers if and only if S~w~ > 1.0 and elapsed windows since the previous adaptation satisfy c~w~ > L~cd~ (L~cd~ = 1, ensuring at least one non-adapting cooldown window between updates)."
    )

    doc.add_h2("D. SELECTIVE ADAPTATION, BACKBONES, AND INT8 QUANTIZATION")
    doc.add_para(
        "Upon alarm, B = 300 flows are queried via uncertainty-stratified sampling (70% highest predictive entropy, 30% uniform random coverage) and stored in a fixed-capacity class-balanced reservoir M (M = 4,000, equal Benign/Attack capacity). We draw ⌊r·B⌋ = 450 replay flows (r = 1.5) to form U~w~ = Q~w~ ∪ M~batch~. We instantiate three lightweight backbones: (1) A-DL-IID, preserving the compact DNN-BiLSTM architecture of [1] (Table 3; 80,578 UNSW / 85,186 CICIDS parameters, outputting raw logits for cross-entropy stability), fine-tuned on an FP32 shadow copy for 6 epochs (Adam, η = 5 × 10^-4^, batch size 64) minimizing:"
    )
    doc.add_equation("L~adapt~(θ) = (1/|U~w~|) Σ CE(f~θ~(x), y) + (λ/2)||θ − θ~prev~||~2~^2^", "6")
    doc.add_para(
        "followed by post-training INT8 dynamic quantization on nn.LSTM (qnnpack, 132.7–150.7 KB) and atomic model swap; (2) Adaptive XGBoost [43] (150 trees, max_depth = 6; 170.8–250.8 KB); and (3) Adaptive LightGBM [44] (150 trees, max_depth = 8; 379.3–408.4 KB), refitted over the updated balanced reservoir with up-weighted newly queried flows. Refreshing R~w+1~ enforces reset_cooldown = False and preserve_calibrated_ent_std = True, preventing denominator collapse in Eq. (4) and guaranteeing zero consecutive-adaptation storms."
    )

    doc.add_h2("E. EVALUATION METRICS, XAI AUDIT, AND STATISTICAL PROTOCOL")
    doc.add_para(
        "Primary detection quality is evaluated via post-drift Macro-F1 alongside Accuracy, Attack Recall (TPR), FPR, and FNR:"
    )
    doc.add_equation("Accuracy = (TP + TN) / (TP + TN + FP + FN)", "7")
    doc.add_equation("FPR = FP/(FP+TN),  FNR = FN/(FN+TP),  TPR = 1−FNR", "8")
    doc.add_equation("Macro-F1 = (1/2)(F1~0~ + F1~1~)", "9")
    doc.add_para(
        "Offline XAI audits evaluate Static and Adapted INT8 models on identical 100-flow balanced post-drift panels and ref_cal[:1000] backgrounds using LIME [36] and KernelSHAP [45] via Spearman ρ, Kendall τ, centered Pearson r, Top-10 Jaccard, and Top-5 deletion faithfulness:"
    )
    doc.add_equation("Δp~del,5~ = (1/|X~audit~|) Σ [p~ŷ~(x) − p~ŷ~(x~∖Top5~)]", "10")
    doc.add_para(
        "All 88 paired comparisons (11 baselines × 8 scenarios, n = 10 seeds) report paired t-tests, exact Wilcoxon signed-rank tests (min p = 0.001953), Shapiro–Wilk normality diagnostics, within-scenario Holm-11 and global Holm-88 corrections [49], Benjamini–Hochberg FDR q-values [50], and Hedges' g~z~:"
    )
    doc.add_equation("g~z~ = [1 − 3/(4n − 5)] · (d̄ / s~d~)", "11")
    doc.add_para(
        "All 1,287 runs (960 comparative + 200 Ablation 1 + 120 Ablation 2 + 6 Ablation 3 + 1 latency profile) were executed on an Apple M1 Pro workstation (8-core ARM64 CPU, 16 GB RAM, macOS 15.7.7) using Python 3.11.13, PyTorch 2.5.1 (qnnpack), XGBoost 2.1.4, LightGBM 4.7.0, River 0.22.0, LIME 0.2.0.1, and SHAP 0.47.2."
    )

    # Full-width TABLE 3, TABLE 4, TABLE 5!
    doc.emit_full_width(
        lambda: (
            emit_table(doc, 3, ieee_caps=True),
            emit_table(doc, 4, ieee_caps=True),
            emit_table(doc, 5, ieee_caps=True),
        )
    )

    # =========================================================================
    # IV. RESULTS AND DISCUSSION
    # =========================================================================
    doc.add_h1("IV. RESULTS AND DISCUSSION")

    doc.add_h2("A. COMPARATIVE BENCHMARK AND PARETO FRONTIER")
    doc.add_para(
        "Tables 6–9 and Figs. 2–3 present the complete 12-model × 8-scenario comparative benchmark (10 seeds), multi-metric Accuracy/Recall/FPR/FNR breakdown, size–labels–accuracy Pareto trade-offs, and corrected statistical tests. All 100 zero-leakage certificates passed with 0 split overlaps and 0 inter-window duplicates, and 0 consecutive-adaptation violations occurred across all 1,287 runs."
    )
    doc.add_para(
        "Within the neural family, A-DL-IID (132.7–150.7 KB) defeats Static DL-IID (INT8), Static DL-IID + GA, and Static MLP on 10/10 seeds across all seven drift regimes (+1.50 to +32.42 pp, exact Wilcoxon Holm-11 p = 0.0215), lifting mean non-stationary Macro-F1 from 76.96% to 85.77% (+8.81 pp) while preserving 0.0% stationary false alarms (93.71% Macro-F1, 94.61% Accuracy, 97.40% Recall). Across all 88 tests, A-DL-IID earns 26 global Holm-88 wins (43 within-scenario Wilcoxon Holm-11 wins), with all 9 global losses occurring exclusively against our larger adaptive GBDTs and static trees in specific tabular regimes. On de-confounded UNSW Pure Unseen Attacks (Fig. 5a), A-DL-IID (94.81% Macro-F1, 95.62% Recall) ties Adaptive XGBoost (94.85%) and beats supervised Oracle ADWIN (93.31%, global Holm-88 p = 0.00059) using half the labels of adaptive trees (300 vs. 600–780). On compound UNSW Unseen + Covariate, A-DL-IID (93.52%) leads all 12 models using 300 labels. On UNSW Gradual Covariate (Fig. 5b), A-DL-IID records 0.0 pre-drift alarms prior to w = 6, achieves 89.29% Macro-F1 (+16.09 pp over static), and beats Oracle ADWIN (+1.86 pp, global Holm-88 p = 0.00493)."
    )
    doc.add_para(
        "The Pareto frontier (Table 8, Fig. 3) clearly separates deployment regimes: Static MLP (56.5–74.5 KB) sits at the zero-label minimum-size corner (77.87% non-stat F1); A-DL-IID (132.7–150.7 KB, 759 mean drift labels) defines the ultra-compact adaptive knee (85.77% non-stat F1, 0.0 stationary alarms); Adaptive XGBoost (170.8–250.8 KB, 926 labels) reaches 88.08% (78.03% natural shifts); and Adaptive LightGBM (379.3–408.4 KB, 973 labels) reaches 88.23% (78.56% natural shifts). Streaming River HAT (5.49–9.11 MB, 2,636 labels, 79.96%) and Static RandomForest (2.81–19.22 MB, 84.11%) are strictly Pareto-dominated."
    )

    doc.emit_full_width(
        lambda: (
            emit_table(doc, 6, ieee_caps=True),
            emit_figure(doc, 2, embed=True, ieee_caps=True, max_width_in=6.7),
            emit_table(doc, 7, ieee_caps=True),
            emit_table(doc, 8, ieee_caps=True),
            emit_figure(doc, 3, embed=True, ieee_caps=True, max_width_in=6.7),
            emit_table(doc, 9, ieee_caps=True),
        )
    )

    doc.add_h2("B. NATURAL-SHIFT TRAJECTORIES AND CICIDS2017 DIAGNOSIS")
    doc.add_para(
        "Plugging XGBoost and LightGBM into our exact label-free monitor and replay loop lifts them dramatically over their static versions (+18.21 pp and +22.92 pp on CICIDS2017; +5.33 pp and +5.30 pp on UNSW Official), outperforming A-DL-IID significantly on CICIDS2017 (63.75% and 64.77% vs. 56.12%, global Holm-88 p = 0.00485 and 0.00014) and UNSW Official (92.32% and 92.34% vs. 89.41%, p = 0.00014 and 0.00036). On CICIDS2017, A-DL-IID (56.12%) does not statistically outperform Oracle ADWIN (54.92%, p = 0.145), Periodic K = 4 (55.62%, p = 0.594), or full-train River HAT (55.81%, p = 0.763), though A-DL-IID beats River HAT significantly on all seven UNSW regimes (+1.40 to +8.90 pp) at 45×–68× smaller size."
    )
    doc.add_para(
        "Per-day trajectory analysis on CICIDS2017 (Fig. 4b) isolates the exact mechanism behind the GBDT advantage. On Thursday WebAttacks (sparse minority attacks where raw Accuracy exceeds 98.3% yet FNR stays 52.2–55.0%), A-DL-IID (61.33%) slightly edges Adaptive XGBoost (59.93%) and Adaptive LightGBM (60.30%). On Friday DDoS, A-DL-IID (79.44%, FNR 9.6%) nearly matches both GBDTs (80.39–80.50%). The entire −7.6 to −8.7 pp aggregate deficit arises on Friday PortScan, where axis-aligned tree splits rapidly isolate ultra-short scan probes from B = 300 queried flows (51.6–51.9% F1, FNR 74.4–75.0%), whereas six epochs of low-LR neural fine-tuning blended 1.5:1 with replay fail to shift the DNN-BiLSTM boundary (27.2% F1, FNR 100%). On UNSW Official (Fig. 4a), a single alarm at w = 6 (300 labels) reduces A-DL-IID post-drift FPR from 29.88% (Static) to 16.04% (−13.84 pp) and raises Accuracy from 85.50% to 89.66%."
    )

    doc.emit_full_width(
        lambda: (
            emit_figure(doc, 4, embed=True, ieee_caps=True, max_width_in=6.7),
            emit_figure(doc, 5, embed=True, ieee_caps=True, max_width_in=6.7),
        )
    )

    doc.add_h2("C. ABLATION STUDIES AND CONTROLLED XAI AUDIT")
    doc.add_para(
        "Ablation 1 (Table 10, Fig. 6; 200 runs) proves detector complementarity: KS_Only and PSI_Only completely miss UNSW Official Shift (0.0 triggers, −4.82 pp, p = 0.0004), and MMD_Only misses 4/5 UNSW Official seeds (−3.87 pp, p = 0.0078), whereas Entropy_Only catches UNSW Official (89.60%) yet fails on Sudden Covariate (75.47%), Pure Unseen (93.88%), and CICIDS2017 (51.56%). Oracle_ADWIN misses Pure Unseen (0.0 triggers), and Periodic_K4 wastes 1,200 stationary labels (−0.52 pp, p = 0.0033). Hybrid_LF is the sole label-free detector covering all five regimes at 0.0% stationary FAR."
    )
    doc.add_para(
        "Ablation 2 (Table 11, Fig. 7; 120 runs) isolates each adaptation ingredient: class-balanced replay drives covariate (+1.27 pp, p = 0.0258) and recurring (+1.65 pp, 5/5 wins; forgetting 0.70% → 0.43%) stability; proximal L2 anchoring (λ = 10^-3^) changes Macro-F1 by <0.1 pp (all p ≥ 0.17, redundant once replay is active); uncertainty querying yields only a small non-significant edge over uniform random querying at B = 300 while lowering recurring forgetting (0.43% vs. 1.15%); and zero-label pseudo-labeling (τ~pseudo~ = 0.90) collapses on 5/5 seeds in every regime (69.79 ± 24.36% under sudden covariate shift). Across all 8 scenarios and 10 seeds (Fig. 7b), static GA wrapper pruning from [1] degrades Macro-F1 everywhere (−0.16 to −13.74 pp), proving offline feature pruning undermines drift resilience."
    )
    doc.add_para(
        "Ablation 3 (Table 12, Fig. 8; 3 seeds × 100 identical post-drift flows) confirms strong within-explainer stability after adaptation for LIME (ρ = 0.953–0.963, centered r = 0.991–0.992) and KernelSHAP (ρ = 0.910–0.936, r = 0.961–0.989), anchored on genuine security features (dttl, sttl, ct_state_ttl, swin, is_sm_ips_ports), with improved Top-5 deletion faithfulness for both explainers (LIME: 0.127 → 0.215 Official, 0.198 → 0.291 Sudden; SHAP: 0.227 → 0.246 and 0.212 → 0.299). However, LIME and KernelSHAP exhibit low cross-explainer rank agreement (ρ = 0.384–0.412, Top-10 Jaccard 0.470–0.508) and require 6.5–23.4 s per 100 flows, confirming post-hoc XAI belongs strictly offline."
    )

    doc.emit_full_width(
        lambda: (
            emit_table(doc, 10, ieee_caps=True),
            emit_figure(doc, 6, embed=True, ieee_caps=True, max_width_in=6.7),
            emit_table(doc, 11, ieee_caps=True),
            emit_figure(doc, 7, embed=True, ieee_caps=True, max_width_in=6.7),
            emit_table(doc, 12, ieee_caps=True),
            emit_figure(doc, 8, embed=True, ieee_caps=True, max_width_in=6.7),
        )
    )

    doc.add_h2("D. ISOLATED LATENCY PROFILE, GUIDANCE, AND LIMITATIONS")
    doc.add_para(
        "Table 13 and Fig. 9 detail isolated latencies on Apple M1 Pro ARM64. Single-flow INT8 inference takes 0.40 ms (2,509 flows/s), batched inference over N = 1,500 takes 10.58 ms (141,726 flows/s), and background shadow adaptation takes 288.52 ms with only 6.62 ms for dynamic INT8 re-quantization and atomic swap. Crucially, while the six inline and monitoring stages sum to 122.14 ms (dominated by 74.40 ms for SciPy's 42-feature KS loop), sequential end-to-end window execution takes 231.71 ms (6,474 flows/s), revealing ≈109.6 ms of PyTorch/SciPy CPU thread-pool contention. Decoupling monitoring onto an asynchronous telemetry thread immediately protects the 0.40 ms single-flow path."
    )
    doc.add_para(
        "Operationally, deployments capped below 160 KB or minimizing discrete-shift annotation budgets (300 labels) should deploy A-DL-IID (132.7–150.7 KB), whereas deployments with 170–410 KB facing heterogeneous tabular shifts gain +2.9 to +8.7 pp by plugging XGBoost or LightGBM into the same framework. Six explicit limitations bound this study: (1) UNSW-NB15 and CICIDS2017 are enterprise/mixed benchmarks rather than native IoT protocol telemetry (MQTT/CoAP/Modbus); (2) latency was profiled on Apple M1 Pro ARM64 rather than physical 5 W Raspberry Pi/Jetson edge nodes; (3) evaluation focused on binary detection rather than multi-class 10-family tracking; (4) queried labels are assumed immediate and noise-free upon alarm; (5) thresholds target natural/operational shifts rather than adversarial slow-drip evasion; and (6) raw benchmark CSVs contain known duplicate feature rows [39], [41], while static GA masks for the baseline were selected on seed 42 and reused across seeds 100–909."
    )

    doc.emit_full_width(
        lambda: (
            emit_table(doc, 13, ieee_caps=True),
            emit_figure(doc, 9, embed=True, ieee_caps=True, max_width_in=6.7),
        )
    )

    # =========================================================================
    # V. CONCLUSION AND FUTURE SCOPE
    # =========================================================================
    doc.add_h1("V. CONCLUSION AND FUTURE SCOPE")
    doc.add_para(
        "This paper presented a model-agnostic, label-free hybrid drift-monitoring and selective-adaptation framework for lightweight network intrusion detection and audited it across 1,287 zero-leakage prequential runs on UNSW-NB15 and CICIDS2017. Combining stationary-calibrated input, representation, and entropy statistics with bounded uncertainty-stratified querying (B = 300) and class-balanced experience replay eliminates single-detector blind spots at 0.0% stationary false alarms across both quantized neural (A-DL-IID, 132.7–150.7 KB, 6.62 ms atomic swap) and gradient-boosted tree (Adaptive XGBoost, 170.8–250.8 KB; Adaptive LightGBM, 379.3–408.4 KB) backbones, defining a transparent size–labels–accuracy Pareto frontier. Equally important, our unconfounded ablations establish clear negative design lessons regarding static GA feature pruning, zero-label pseudo-labeling collapse, redundant proximal L2 regularization, inline CPU thread contention, and LIME-versus-KernelSHAP rank disagreement."
    )
    doc.add_para(
        "Future research will extend this exact five-way zero-leakage harness to native IoT protocol benchmarks (such as TON_IoT and Edge-IIoTset), conduct hardware-in-the-loop latency and power profiling on physical Raspberry Pi and Jetson Nano gateways, evaluate multi-class minority-attack continual tracking, incorporate delayed and noisy SOC analyst feedback models, and investigate adversarially robust drift monitors resistant to slow-drip poisoning."
    )

    # =========================================================================
    # STATEMENTS AND DECLARATIONS (EXACT IEEE ACCESS FORMAT)
    # =========================================================================
    doc.add_h1("STATEMENTS AND DECLARATIONS")
    doc.add_para(
        "**Availability of data and material:** The benchmark datasets utilized in this study are publicly available at UNSW-NB15 (https://research.unsw.edu.au/projects/unsw-nb15-dataset) and CICIDS2017 (https://www.unb.ca/cic/datasets/ids-2017.html). All source code, five-way zero-leakage split scripts, experimental manifests, statistical test matrices, publication asset generators, and four executable Jupyter / Google Colab notebooks are openly available at https://github.com/aravindjey/A-DL-IID."
    )
    doc.add_para(
        "**Competing interest:** The authors declare that they have no competing financial or non-financial interests that could have appeared to influence the work reported in this paper."
    )
    doc.add_para(
        "**Author's contributions:** [Author 1 Full Name] designed the methodology, implemented the software, executed the experiments, and drafted the manuscript. [Author 2 Full Name] supervised the study, validated the experimental protocol, and reviewed and edited the manuscript. [Author 3 Full Name] contributed to validation and manuscript revision."
    )
    doc.add_para(
        "**Funding:** This research received no specific grant from any funding agency in the public, commercial, or not-for-profit sectors. *(Update if publication funding is provided.)*"
    )

    # =========================================================================
    # ACKNOWLEDGEMENT
    # =========================================================================
    doc.add_h1("ACKNOWLEDGEMENT")
    doc.add_para(
        "The authors gratefully acknowledge the guidance, constructive feedback, and institutional support of [Guide / Mentor Name], [Department, Institution], throughout the development and evaluation of this research."
    )

    # =========================================================================
    # REFERENCES (ALL 50 VERIFIED IN 2-COLUMN IEEE STYLE)
    # =========================================================================
    doc.add_h1("REFERENCES")
    for ref in _load_references():
        doc.add_reference(ref)

    # =========================================================================
    # AUTHOR BIOGRAPHIES (IEEE ACCESS PLACEHOLDERS)
    # =========================================================================
    doc.add_h1("AUTHOR BIOGRAPHIES")
    doc.add_bio(
        "[AUTHOR 1 FULL NAME]",
        "[Insert short biography: degree program, department, institution, research interests in cybersecurity, machine learning, lightweight intrusion detection, and concept drift adaptation.]",
    )
    doc.add_bio(
        "[AUTHOR 2 FULL NAME]",
        "[Insert short biography: academic title, department, institution, degrees, publications, and primary research interests.]",
    )
    doc.add_bio(
        "[AUTHOR 3 FULL NAME]",
        "[Insert short biography: optional third co-author biography, or delete if two authors.]",
    )

    doc.write_ieee(IEEE_OUT)
    print(f"WROTE {IEEE_OUT} ({IEEE_OUT.stat().st_size / 1024:.1f} KB, {len(doc.images)} embedded PNGs)")


if __name__ == "__main__":
    build_ieee_access_docx()
