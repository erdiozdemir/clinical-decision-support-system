"""
Report generation — produces both PDF and HTML clinical reports.
"""
import os
from datetime import datetime
from pathlib import Path


# ─── PDF REPORT ────────────────────────────────────────────────────────────────

def generate_pdf(
    prediction: dict,
    patient_id: str = "Unknown",
    shap_plot_path: str | None = None,
    top_features: list | None = None,
    output: str | Path = "data/reports/report.pdf",
) -> str:
    """Generate clinical PDF report using ReportLab.

    Args:
        prediction: dict from predict() with 'label', 'confidence', 'probabilities'.
        patient_id: Patient identifier string.
        shap_plot_path: Optional path to SHAP waterfall PNG.
        top_features: Optional list of {feature, importance} dicts.
        output: Output PDF path.
    Returns:
        Absolute path to the generated PDF.
    """
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.lib import colors
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, HRFlowable
    )

    Path(output).parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(output), pagesize=letter, topMargin=0.75 * inch)
    styles = getSampleStyleSheet()
    story = []

    # ── Header
    title_style = ParagraphStyle(
        "Title", parent=styles["Title"],
        fontSize=22, textColor=colors.HexColor("#1A73E8"),
        spaceAfter=4,
    )
    sub_style = ParagraphStyle(
        "Sub", parent=styles["Normal"],
        fontSize=10, textColor=colors.HexColor("#555555"),
    )
    story.append(Paragraph("Clinical Decision Support System", title_style))
    story.append(Paragraph("Drug Response Prediction Report", sub_style))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#1A73E8")))
    story.append(Spacer(1, 0.2 * inch))

    # ── Patient Info
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    info_data = [
        ["Patient ID", patient_id],
        ["Report Generated", now],
        ["Analysis Type", "Drug Response Prediction (XGBoost + SHAP)"],
    ]
    info_table = Table(info_data, colWidths=[2 * inch, 4 * inch])
    info_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EEF2FF")),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#333333")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, colors.HexColor("#F8F9FA")]),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CCCCCC")),
        ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#DDDDDD")),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(info_table)
    story.append(Spacer(1, 0.3 * inch))

    # ── Prediction Result
    result_color = colors.HexColor("#34A853") if prediction.get("prediction") == 1 else colors.HexColor("#EA4335")
    result_style = ParagraphStyle(
        "Result", parent=styles["Heading2"],
        fontSize=16, textColor=result_color,
    )
    story.append(Paragraph(f"Prediction: {prediction.get('label', 'N/A')}", result_style))

    confidence = prediction.get("confidence", 0)
    probs = prediction.get("probabilities", {})
    pred_data = [
        ["Confidence Score", f"{confidence}%"],
        ["Probability — Responder", f"{probs.get('responder', 0)}%"],
        ["Probability — Non-Responder", f"{probs.get('non_responder', 0)}%"],
    ]
    pred_table = Table(pred_data, colWidths=[2.5 * inch, 3.5 * inch])
    pred_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E8F5E9")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 11),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CCCCCC")),
        ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#DDDDDD")),
        ("PADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(pred_table)
    story.append(Spacer(1, 0.3 * inch))

    # ── Top Features Table
    if top_features:
        story.append(Paragraph("Top Biomarkers (SHAP Feature Importance)", styles["Heading2"]))
        story.append(Spacer(1, 0.1 * inch))
        feat_data = [["Rank", "Biomarker", "SHAP Importance"]]
        for i, f in enumerate(top_features[:8], 1):
            feat_data.append([str(i), f["feature"], f"{f['importance']:.4f}"])
        feat_table = Table(feat_data, colWidths=[0.6 * inch, 3 * inch, 2 * inch])
        feat_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1A73E8")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F0F4FF")]),
            ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CCCCCC")),
            ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#DDDDDD")),
            ("PADDING", (0, 0), (-1, -1), 6),
            ("ALIGN", (0, 0), (0, -1), "CENTER"),
        ]))
        story.append(feat_table)
        story.append(Spacer(1, 0.3 * inch))

    # ── SHAP Plot
    if shap_plot_path and Path(shap_plot_path).exists():
        story.append(Paragraph("SHAP Explanation Plot", styles["Heading2"]))
        story.append(Spacer(1, 0.1 * inch))
        story.append(Image(str(shap_plot_path), width=6 * inch, height=3.5 * inch))
        story.append(Spacer(1, 0.2 * inch))

    # ── Disclaimer
    disclaimer_style = ParagraphStyle(
        "Disclaimer", parent=styles["Normal"],
        fontSize=8, textColor=colors.HexColor("#999999"),
        borderPad=6,
    )
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#CCCCCC")))
    story.append(Spacer(1, 0.1 * inch))
    story.append(Paragraph(
        "⚠️ This report is generated by an AI system for research and decision support purposes only. "
        "It does not constitute a medical diagnosis. Clinical decisions must be made by qualified healthcare professionals.",
        disclaimer_style,
    ))

    doc.build(story)
    return str(Path(output).resolve())


# ─── HTML REPORT ───────────────────────────────────────────────────────────────

def generate_html(
    prediction: dict,
    patient_id: str = "Unknown",
    shap_plot_path: str | None = None,
    top_features: list | None = None,
    output: str | Path = "data/reports/report.html",
) -> str:
    """Generate interactive HTML report."""
    Path(output).parent.mkdir(parents=True, exist_ok=True)

    label = prediction.get("label", "N/A")
    confidence = prediction.get("confidence", 0)
    probs = prediction.get("probabilities", {})
    is_responder = prediction.get("prediction") == 1
    label_color = "#34A853" if is_responder else "#EA4335"
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # SHAP image embed (base64) if available
    shap_img_html = ""
    if shap_plot_path and Path(shap_plot_path).exists():
        import base64
        with open(shap_plot_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode()
        shap_img_html = f'<img src="data:image/png;base64,{img_b64}" class="shap-img" alt="SHAP Plot"/>'

    # Feature rows
    feature_rows = ""
    if top_features:
        for i, feat in enumerate(top_features[:10], 1):
            bar_width = min(int(feat["importance"] * 200), 100)
            feature_rows += f"""
            <tr>
                <td class="rank">#{i}</td>
                <td class="feat-name">{feat["feature"]}</td>
                <td class="feat-bar">
                    <div class="bar-track">
                        <div class="bar-fill" style="width:{bar_width}%"></div>
                    </div>
                </td>
                <td class="feat-val">{feat["importance"]:.4f}</td>
            </tr>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Clinical Report — {patient_id}</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{font-family:'Inter',sans-serif;background:#0f1117;color:#e2e8f0;min-height:100vh;padding:2rem}}
  .container{{max-width:900px;margin:0 auto}}
  .header{{background:linear-gradient(135deg,#1A73E8,#6C63FF);border-radius:16px;padding:2rem;margin-bottom:2rem}}
  .header h1{{font-size:1.8rem;font-weight:700;color:#fff}}
  .header p{{color:rgba(255,255,255,.8);font-size:.9rem;margin-top:.25rem}}
  .grid{{display:grid;grid-template-columns:1fr 1fr;gap:1.5rem;margin-bottom:2rem}}
  .card{{background:#1e2130;border-radius:12px;padding:1.5rem;border:1px solid #2d3148}}
  .card h3{{font-size:.75rem;text-transform:uppercase;letter-spacing:.1em;color:#7c8db0;margin-bottom:.75rem}}
  .prediction-label{{font-size:2rem;font-weight:700;color:{label_color}}}
  .confidence{{font-size:1rem;color:#94a3b8;margin-top:.25rem}}
  .prob-bar{{margin-top:1rem}}
  .prob-row{{display:flex;align-items:center;gap:.75rem;margin-bottom:.5rem;font-size:.875rem}}
  .prob-track{{flex:1;height:8px;background:#2d3148;border-radius:4px;overflow:hidden}}
  .prob-fill-resp{{height:100%;background:#34A853;border-radius:4px}}
  .prob-fill-non{{height:100%;background:#EA4335;border-radius:4px}}
  .info-row{{display:flex;justify-content:space-between;padding:.5rem 0;border-bottom:1px solid #2d3148;font-size:.875rem}}
  .info-row:last-child{{border-bottom:none}}
  .info-label{{color:#7c8db0}}
  .info-value{{color:#e2e8f0;font-weight:500}}
  .feat-table{{width:100%;border-collapse:collapse;font-size:.875rem}}
  .feat-table th{{text-align:left;color:#7c8db0;font-weight:500;padding:.5rem .75rem;border-bottom:1px solid #2d3148;font-size:.75rem;text-transform:uppercase}}
  .feat-table td{{padding:.5rem .75rem;border-bottom:1px solid #1a1f35}}
  .rank{{color:#7c8db0;font-weight:600}}
  .feat-name{{font-weight:500;color:#93c5fd}}
  .bar-track{{width:120px;height:6px;background:#2d3148;border-radius:3px}}
  .bar-fill{{height:100%;background:linear-gradient(90deg,#6C63FF,#1A73E8);border-radius:3px}}
  .feat-val{{color:#94a3b8}}
  .shap-section{{background:#1e2130;border-radius:12px;padding:1.5rem;border:1px solid #2d3148;margin-bottom:2rem}}
  .shap-img{{width:100%;border-radius:8px;margin-top:1rem}}
  .disclaimer{{background:#1a1f35;border-radius:12px;padding:1rem 1.5rem;border-left:4px solid #f59e0b;font-size:.8rem;color:#94a3b8;margin-top:2rem}}
  .badge{{display:inline-block;padding:.25rem .75rem;border-radius:9999px;font-size:.75rem;font-weight:600;background:rgba(52,168,83,.15);color:#34A853}}
  .badge.non{{background:rgba(234,67,53,.15);color:#EA4335}}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <h1>🧬 Clinical Decision Support Report</h1>
    <p>Drug Response Prediction — XGBoost + SHAP Analysis | Generated: {now}</p>
  </div>

  <div class="grid">
    <div class="card">
      <h3>Prediction Result</h3>
      <div class="prediction-label">{label}</div>
      <div class="confidence">Confidence: {confidence}%</div>
      <span class="badge {'non' if not is_responder else ''}">{label}</span>
      <div class="prob-bar">
        <div class="prob-row">
          <span style="width:110px;color:#34A853">Responder</span>
          <div class="prob-track"><div class="prob-fill-resp" style="width:{probs.get('responder',0)}%"></div></div>
          <span>{probs.get('responder',0)}%</span>
        </div>
        <div class="prob-row">
          <span style="width:110px;color:#EA4335">Non-Resp.</span>
          <div class="prob-track"><div class="prob-fill-non" style="width:{probs.get('non_responder',0)}%"></div></div>
          <span>{probs.get('non_responder',0)}%</span>
        </div>
      </div>
    </div>

    <div class="card">
      <h3>Patient Information</h3>
      <div class="info-row"><span class="info-label">Patient ID</span><span class="info-value">{patient_id}</span></div>
      <div class="info-row"><span class="info-label">Report Date</span><span class="info-value">{now}</span></div>
      <div class="info-row"><span class="info-label">Model</span><span class="info-value">XGBoost Classifier</span></div>
      <div class="info-row"><span class="info-label">Explainability</span><span class="info-value">SHAP TreeExplainer</span></div>
    </div>
  </div>

  {'<div class="card" style="margin-bottom:2rem"><h3>Top Biomarkers — SHAP Feature Importance</h3><table class="feat-table"><thead><tr><th>Rank</th><th>Biomarker</th><th>Importance</th><th>Score</th></tr></thead><tbody>' + feature_rows + '</tbody></table></div>' if feature_rows else ''}

  {'<div class="shap-section"><h3 style="color:#7c8db0;font-size:.75rem;text-transform:uppercase;letter-spacing:.1em;margin-bottom:.5rem">SHAP Explanation Plot</h3>' + shap_img_html + '</div>' if shap_img_html else ''}

  <div class="disclaimer">
    ⚠️ <strong>Disclaimer:</strong> This report is generated by an AI system for research and decision support purposes only.
    It does not constitute a medical diagnosis. All clinical decisions must be reviewed and made by qualified healthcare professionals.
  </div>
</div>
</body>
</html>"""

    with open(output, "w", encoding="utf-8") as f:
        f.write(html)
    return str(Path(output).resolve())
