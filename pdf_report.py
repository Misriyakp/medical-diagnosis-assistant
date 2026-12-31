from datetime import datetime
from io import BytesIO
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                Image, Table, TableStyle)

def make_pdf(name, age, lines, heat=None):
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4)
    s = getSampleStyleSheet()

    story = [Paragraph("Patient Analysis Report", s["Title"]),
             Paragraph(datetime.now().strftime("%d-%m-%Y %H:%M"),
                       s["Normal"]),
             Spacer(1, 14)]

    info = Table([["Name", name or "-"], ["Age", age or "-"]],
                 colWidths=[80, 350], hAlign="LEFT")
    info.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#dbeafe"))]))
    story += [info, Spacer(1, 14), Paragraph("Results", s["Heading2"])]

    for line in lines:
        story.append(Paragraph(line, s["Normal"]))
        story.append(Spacer(1, 4))

    if heat is not None:
        img = BytesIO()
        PILImage.fromarray(heat).save(img, format="PNG")
        img.seek(0)
        story += [Spacer(1, 10),
                  Paragraph("X-ray heatmap (red = most influence)",
                            s["Heading3"]),
                  Image(img, width=220, height=220)]

    story += [Spacer(1, 18),
              Paragraph("Recommendation: Consult a healthcare "
                        "professional.", s["Normal"]),
              Spacer(1, 6),
              Paragraph("<i>Learning project only. Not a medical "
                        "diagnosis.</i>", s["Normal"])]

    doc.build(story)
    return buf.getvalue()