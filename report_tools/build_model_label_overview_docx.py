from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


ROWS = [
    ("ACCOUNT_NUMBER", 0.2829, 0.8102, 0.6419, "CRF5"),
    ("API_KEY", 0.0213, 0.8435, 0.8667, "SVM"),
    ("BANK_ACCOUNT_NUMBER", 0.0052, 0.6354, 0.5780, "CRF5"),
    ("COORDINATES", 0.0235, 0.7118, 1.0000, "SVM"),
    ("CREDIT_CARD_CVV", 0.1061, 0.4819, 0.0935, "CRF5"),
    ("CREDIT_CARD_NUMBER", 0.4197, 0.8675, 0.8759, "SVM"),
    ("CUSTOMER_ID", 0.0044, 0.6420, 0.7063, "SVM"),
    ("DRIVER_LICENSE_NUMBER", 0.0881, 0.9067, 0.5091, "CRF5"),
    ("EMAIL", 0.9770, 0.9646, 0.9989, "SVM"),
    ("EMPLOYEE_ID", 0.0069, 0.6398, 0.7197, "SVM"),
    ("IBAN", 0.1563, 0.5810, 0.9900, "SVM"),
    ("ID_CARD_NUMBER", 0.1781, 0.8328, 0.7024, "CRF5"),
    ("IPV4", 0.8438, 0.7441, 0.9574, "SVM"),
    ("IPV6", 0.9737, 0.8265, 1.0000, "SVM"),
    ("PASSPORT_NUMBER", 0.0202, 0.4960, 0.0154, "CRF5"),
    ("PASSWORD", 0.0500, 0.8986, 0.9620, "SVM"),
    ("PHONE_NUMBER", 0.3005, 0.9453, 0.9592, "SVM"),
    ("PIN_NUMBER", 0.0357, 0.3333, 0.0877, "CRF5"),
    ("ROUTING_NUMBER", 0.1613, 0.5133, 0.1564, "CRF5"),
    ("SSN", 0.2099, 0.9086, 0.6942, "CRF5"),
    ("STREET_ADDRESS", 0.0200, 0.7608, 0.9508, "SVM"),
    ("SWIFT_CODE", 0.2293, 0.7848, 0.9724, "SVM"),
    ("TAX_NUMBER", 0.0712, 0.8947, 0.6190, "CRF5"),
]


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_margins(cell, top=90, start=110, bottom=90, end=110):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for key, value in {"top": top, "start": start, "bottom": bottom, "end": end}.items():
        node = tc_mar.find(qn(f"w:{key}"))
        if node is None:
            node = OxmlElement(f"w:{key}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def style_table(table):
    table.style = "Table Grid"
    table.autofit = False
    widths = [Cm(6.0), Cm(2.4), Cm(2.4), Cm(2.4), Cm(3.0)]
    for row in table.rows:
        for idx, width in enumerate(widths):
            row.cells[idx].width = width
            row.cells[idx].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(row.cells[idx])


def set_repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


output_dir = Path(__file__).resolve().parent / "outputs" / "model_label_overview"
output_dir.mkdir(parents=True, exist_ok=True)
output_path = output_dir / "model_label_overview.docx"

doc = Document()
section = doc.sections[0]
section.left_margin = Cm(1.7)
section.right_margin = Cm(1.7)
section.top_margin = Cm(1.7)
section.bottom_margin = Cm(1.7)

normal_style = doc.styles["Normal"]
normal_style.font.name = "Calibri"
normal_style.font.size = Pt(10.5)

title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = title.add_run("Modeloversigt pr. label")
run.bold = True
run.font.size = Pt(16)
run.font.color.rgb = RGBColor(31, 78, 121)

subtitle = doc.add_paragraph()
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
sub_run = subtitle.add_run("Sammenligning af REGEX, CRF5 og SVM baseret på F1-score")
sub_run.italic = True
sub_run.font.size = Pt(10.5)

intro = doc.add_paragraph()
intro_format = intro.paragraph_format
intro_format.space_after = Pt(6)
intro.add_run(
    "Tabellen viser F1-score pr. labeltype. "
    "Kolonnen 'Bedste model' angiver den model, der opnår højeste F1 for den pågældende label."
)

macro = doc.add_paragraph()
macro.paragraph_format.space_after = Pt(10)
macro.add_run("Makro-niveau: ").bold = True
macro.add_run("REGEX = 0.2254, CRF5 = 0.7375, SVM = 0.7101.")

table = doc.add_table(rows=1, cols=5)
style_table(table)
header = table.rows[0].cells
headers = ["Label", "REGEX F1", "CRF5 F1", "SVM F1", "Bedste model"]
for idx, text in enumerate(headers):
    p = header[idx].paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if idx else WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run(text)
    r.bold = True
    r.font.color.rgb = RGBColor(255, 255, 255)
    r.font.size = Pt(10.5)
    set_cell_shading(header[idx], "1F4E78")
set_repeat_table_header(table.rows[0])

for label, regex_f1, crf5_f1, svm_f1, best in ROWS:
    row_cells = table.add_row().cells
    values = [label, f"{regex_f1:.4f}", f"{crf5_f1:.4f}", f"{svm_f1:.4f}", best]
    for idx, value in enumerate(values):
        p = row_cells[idx].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(value)
        run.font.size = Pt(10)
        if (
            (best == "REGEX" and idx == 1)
            or (best == "CRF5" and idx == 2)
            or (best == "SVM" and idx == 3)
            or idx == 4
        ):
            run.bold = True
        if idx == 4:
            run.font.color.rgb = RGBColor(31, 78, 121)

    if best == "CRF5":
        set_cell_shading(row_cells[2], "EAF2F8")
    if best == "SVM":
        set_cell_shading(row_cells[3], "E2F0D9")

doc.add_paragraph()
foot = doc.add_paragraph()
foot.paragraph_format.space_before = Pt(4)
foot_run = foot.add_run(
    "Note: CRF5-værdierne er aggregeret fra B- og I-labels med support-vægtning. "
    "SVM bruger test_summary.labels direkte."
)
foot_run.italic = True
foot_run.font.size = Pt(9)

doc.save(output_path)
print(output_path)
