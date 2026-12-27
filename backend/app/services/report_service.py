"""Local PDF analysis report generator using ReportLab."""

import base64
import io
from typing import Dict, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# Brand palette matching UI design tokens
COLOR_GRAPHITE = colors.HexColor("#343D39")
COLOR_EUCALYPTUS = colors.HexColor("#71847A")
COLOR_STONE = colors.HexColor("#EEEFEA")
COLOR_SAGE = colors.HexColor("#DCE3DC")
COLOR_BORDER = colors.HexColor("#E5E6E0")
COLOR_MUTED = colors.HexColor("#5D6662")


def _b64_to_rl_image(b64_str: Optional[str], size_cm: float = 4.6) -> Optional[RLImage]:
    if not b64_str:
        return None
    try:
        data = base64.b64decode(b64_str)
        stream = io.BytesIO(data)
        img = RLImage(stream, width=size_cm * cm, height=size_cm * cm, kind="proportional")
        return img
    except Exception:
        return None


def build_pdf_report(analysis: Dict) -> bytes:
    """Render a clean academic PDF report purely in memory."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title="NeuroScan AI Analysis Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "NSTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=19,
        textColor=COLOR_GRAPHITE,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "NSSubtitle",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=COLOR_MUTED,
        spaceAfter=14,
    )
    heading_style = ParagraphStyle(
        "NSH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        textColor=COLOR_GRAPHITE,
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "NSBody",
        parent=styles["Normal"],
        fontSize=9.2,
        leading=13.5,
        textColor=COLOR_GRAPHITE,
    )
    note_style = ParagraphStyle(
        "NSNote",
        parent=styles["Normal"],
        fontSize=8.3,
        leading=12,
        textColor=COLOR_MUTED,
    )

    elements = []

    # Header
    elements.append(Paragraph("NeuroScan AI — MRI Analysis Report", title_style))
    elements.append(
        Paragraph(
            "Intelligent Brain Tumor Classification and Explainable MRI Analysis (Academic Research Report)",
            subtitle_style,
        )
    )

    # Metadata table
    meta_rows = [
        ["Analysis ID", analysis.get("analysis_id", "—"), "Model Version", analysis.get("model_version", "—")],
        ["Timestamp (UTC)", analysis.get("timestamp", "—"), "Architecture", analysis.get("model_architecture", "—")],
        ["Source File", analysis.get("filename", "—"), "Inference Time", f"{analysis.get('processing_time_ms', 0):.1f} ms"],
    ]
    meta_table = Table(meta_rows, colWidths=[3.0 * cm, 6.1 * cm, 3.0 * cm, 5.2 * cm])
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), COLOR_STONE),
                ("GRID", (0, 0), (-1, -1), 0.5, COLOR_BORDER),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("TEXTCOLOR", (0, 0), (-1, -1), COLOR_GRAPHITE),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(meta_table)
    elements.append(Spacer(1, 0.35 * cm))

    # Classification summary
    pred_class = analysis.get("predicted_class", "—")
    confidence_pct = float(analysis.get("confidence", 0.0)) * 100.0
    elements.append(Paragraph("1. Classification Result", heading_style))

    summary_table = Table(
        [
            [
                Paragraph(f"<b>Predicted Category:</b> {pred_class}", body_style),
                Paragraph(f"<b>Confidence Score:</b> {confidence_pct:.2f}%", body_style),
            ]
        ],
        colWidths=[8.65 * cm, 8.65 * cm],
    )
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), COLOR_SAGE),
                ("BOX", (0, 0), (-1, -1), 0.8, COLOR_EUCALYPTUS),
                ("PADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    elements.append(summary_table)
    elements.append(Spacer(1, 0.25 * cm))

    # Probabilities table
    probs = analysis.get("probabilities", {})
    prob_rows = [["Category", "Probability", "Relative Share"]]
    for cls_name, value in probs.items():
        pct = float(value) * 100.0
        bar_len = int(round(pct / 5))
        prob_rows.append([cls_name, f"{pct:.2f}%", "■" * bar_len if bar_len > 0 else "·"])

    prob_table = Table(prob_rows, colWidths=[4.8 * cm, 3.2 * cm, 9.3 * cm])
    prob_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), COLOR_GRAPHITE),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, COLOR_BORDER),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, COLOR_STONE]),
                ("PADDING", (0, 0), (-1, -1), 6),
                ("TEXTCOLOR", (2, 1), (2, -1), COLOR_EUCALYPTUS),
            ]
        )
    )
    elements.append(prob_table)

    # Interpretation
    elements.append(Paragraph("Educational Interpretation", heading_style))
    elements.append(Paragraph(analysis.get("interpretation", ""), body_style))

    # Preprocessing info
    prep = analysis.get("preprocessing", {})
    elements.append(Paragraph("2. Image Preprocessing Details", heading_style))
    orig_dims = prep.get("original_dimensions", [0, 0])
    in_shape = prep.get("input_shape", [224, 224, 3])
    prep_text = (
        f"Original dimensions: {orig_dims[0]} × {orig_dims[1]} px | "
        f"Target CNN tensor: {in_shape[0]} × {in_shape[1]} × {in_shape[2]} | "
        f"Pixel range: [{prep.get('pixel_min', 0):.3f}, {prep.get('pixel_max', 1):.3f}] | "
        f"Mean: {prep.get('pixel_mean', 0):.3f}, Std: {prep.get('pixel_std', 0):.3f}.<br/>"
        f"{prep.get('normalization_method', '')} {prep.get('enhancement_applied', '')}"
    )
    elements.append(Paragraph(prep_text, body_style))

    # Grad-CAM visuals
    elements.append(Paragraph("3. Grad-CAM Explainability Visualizations", heading_style))
    gradcam = analysis.get("gradcam", {})
    orig_img = _b64_to_rl_image(prep.get("original_base64"), 5.1)
    heat_img = _b64_to_rl_image(gradcam.get("heatmap_base64"), 5.1)
    over_img = _b64_to_rl_image(gradcam.get("overlay_base64"), 5.1)

    if orig_img and heat_img and over_img:
        img_table = Table(
            [
                [orig_img, heat_img, over_img],
                [
                    Paragraph("<b>Original MRI</b>", note_style),
                    Paragraph("<b>Raw Grad-CAM Heatmap</b>", note_style),
                    Paragraph("<b>Grad-CAM Overlay</b>", note_style),
                ],
            ],
            colWidths=[5.75 * cm, 5.75 * cm, 5.75 * cm],
        )
        img_table.setStyle(
            TableStyle(
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("BOX", (0, 0), (-1, -1), 0.5, COLOR_BORDER),
                    ("INNERGRID", (0, 0), (-1, -1), 0.5, COLOR_BORDER),
                    ("BACKGROUND", (0, 1), (-1, 1), COLOR_STONE),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        elements.append(img_table)
        elements.append(Spacer(1, 0.2 * cm))
        elements.append(
            Paragraph(
                f"Target layer: <b>{gradcam.get('target_layer', '—')}</b> | "
                f"Colormap: {gradcam.get('colormap', 'OpenCV JET')}. "
                f"{gradcam.get('explanation', '')}",
                note_style,
            )
        )
    else:
        elements.append(
            Paragraph(
                gradcam.get("error") or "Grad-CAM images were unavailable for this analysis.",
                note_style,
            )
        )

    # Disclaimer footer box
    elements.append(Spacer(1, 0.45 * cm))
    disclaimer_text = (
        "<b>Medical &amp; Academic Disclaimer:</b> " + analysis.get("disclaimer", "")
    )
    disc_table = Table([[Paragraph(disclaimer_text, note_style)]], colWidths=[17.3 * cm])
    disc_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), COLOR_STONE),
                ("BOX", (0, 0), (-1, -1), 0.7, COLOR_EUCALYPTUS),
                ("PADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    elements.append(disc_table)

    doc.build(elements)
    buffer.seek(0)
    return buffer.read()
