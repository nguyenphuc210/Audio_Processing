# -*- coding: utf-8 -*-
"""
Xay dung Bao cao Do an cuoi ky (.docx) ban hoan chinh sau ra soat Codex:
- 100% nhat quan voi ma nguon thuc te (prosody_predictor.py, align_vietnamese_ctc.py,
  data/textgrids/, /health, /api/v1/classify-sentence, /api/v1/tts, /api/v1/tts-triplet, /api/v1/audio/{filename}).
- Khong mo ta Multi-Head Self-Attention; mo ta chinh xac PhonemeTextEncoder (Conv1D+BN+BiLSTM)
  + 2 nhanh BiLSTM 2 tang + OrdinalRegressionLoss (BCE with logits tren 14 nguong thu tu).
- Lam ro vai tro ProsodyPredictor (du doan & hien thi nhan 15 cum) va Praat TD-PSOLA (dieu bien
  waveform theo luat Q/C/R), cung co che rule-based auto_detect_dialogue_act() va speaker mapping.
- 100% chu den, khong to nen bang, All Borders, chi trang bia co page border, can le trai
  muc lon, khong cham/gach dau dong, trich dan [1]-[11], danh so trang 3 Section (i..ix, 1..N).
"""

from pathlib import Path
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.section import WD_SECTION
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

PROJECT_DIR = Path(r"D:\Year4\XLAT\Project")
FIG_DIR = PROJECT_DIR / "report_figures"
EVAL_FIG_DIR = PROJECT_DIR / "evaluation" / "figures"

TLU_LOGO_PATH = FIG_DIR / "tlu_logo_0_Im1.png"
OUTPUT_DOCX = PROJECT_DIR / "Bao_cao_Do_an_TTS_Hoi_thoai_Chinh_thuc.docx"

BLACK = RGBColor(0, 0, 0)
FONT_NAME = "Times New Roman"


def _set_run_font(run, size=13, bold=False, italic=False):
    run.font.name = FONT_NAME
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = BLACK
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), FONT_NAME)
    rFonts.set(qn("w:hAnsi"), FONT_NAME)
    rFonts.set(qn("w:cs"), FONT_NAME)


def configure_styles_black(doc):
    normal = doc.styles["Normal"]
    normal.font.name = FONT_NAME
    normal.font.size = Pt(13)
    normal.font.color.rgb = BLACK
    rPr = normal.element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("ascii", "hAnsi", "cs"):
        rFonts.set(qn(f"w:{attr}"), FONT_NAME)

    specs = {
        "Heading 1": (15, True, False, WD_ALIGN_PARAGRAPH.LEFT, 6, 14),
        "Heading 2": (13.5, True, False, WD_ALIGN_PARAGRAPH.LEFT, 12, 6),
        "Heading 3": (13, True, True, WD_ALIGN_PARAGRAPH.LEFT, 9, 4),
    }
    for sname, (sz, b, it, align, sb, sa) in specs.items():
        st = doc.styles[sname]
        st.font.name = FONT_NAME
        st.font.size = Pt(sz)
        st.font.bold = b
        st.font.italic = it
        st.font.color.rgb = BLACK
        st.paragraph_format.alignment = align
        st.paragraph_format.space_before = Pt(sb)
        st.paragraph_format.space_after = Pt(sa)
        st.paragraph_format.keep_with_next = True
        srPr = st.element.get_or_add_rPr()
        srFonts = srPr.find(qn("w:rFonts"))
        if srFonts is None:
            srFonts = OxmlElement("w:rFonts")
            srPr.insert(0, srFonts)
        for attr in ("ascii", "hAnsi", "cs"):
            srFonts.set(qn(f"w:{attr}"), FONT_NAME)
        for c in list(srPr.findall(qn("w:color"))):
            srPr.remove(c)
        c_el = OxmlElement("w:color")
        c_el.set(qn("w:val"), "000000")
        srPr.append(c_el)


def enable_update_fields_on_open(doc):
    settings = doc.settings.element
    for existing in list(settings.findall(qn("w:updateFields"))):
        settings.remove(existing)
    uf = OxmlElement("w:updateFields")
    uf.set(qn("w:val"), "true")
    settings.append(uf)


def set_page_border(section, enabled=True):
    sectPr = section._sectPr
    for old in list(sectPr.findall(qn("w:pgBorders"))):
        sectPr.remove(old)
    pgBorders = OxmlElement("w:pgBorders")
    pgBorders.set(qn("w:offsetFrom"), "page")
    if enabled:
        pgBorders.set(qn("w:display"), "firstPage")
        for side in ("top", "left", "bottom", "right"):
            b = OxmlElement(f"w:{side}")
            b.set(qn("w:val"), "single")
            b.set(qn("w:sz"), "8")
            b.set(qn("w:space"), "24")
            b.set(qn("w:color"), "000000")
            pgBorders.append(b)
    else:
        for side in ("top", "left", "bottom", "right"):
            b = OxmlElement(f"w:{side}")
            b.set(qn("w:val"), "none")
            pgBorders.append(b)
    sectPr.append(pgBorders)


def set_section_page_numbering(section, fmt=None, start=None):
    section.footer.is_linked_to_previous = False
    section.header.is_linked_to_previous = False
    for p in list(section.footer.paragraphs):
        p.text = ""

    sectPr = section._sectPr
    for old in list(sectPr.findall(qn("w:pgNumType"))):
        sectPr.remove(old)

    if fmt is None:
        return

    pgNumType = OxmlElement("w:pgNumType")
    pgNumType.set(qn("w:fmt"), fmt)
    if start is not None:
        pgNumType.set(qn("w:start"), str(start))
    sectPr.append(pgNumType)

    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)

    r_begin = p.add_run()
    _set_run_font(r_begin, size=11)
    r_begin._r.append(parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w")))

    r_instr = p.add_run()
    _set_run_font(r_instr, size=11)
    r_instr._r.append(parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w")))

    r_sep = p.add_run()
    _set_run_font(r_sep, size=11)
    r_sep._r.append(parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w")))

    r_val = p.add_run("1" if fmt == "decimal" else "i")
    _set_run_font(r_val, size=11)

    r_end = p.add_run()
    _set_run_font(r_end, size=11)
    r_end._r.append(parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w")))


def add_toc_field(doc):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)

    r_begin = p.add_run()
    _set_run_font(r_begin, size=12)
    r_begin._r.append(parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w")))

    r_instr = p.add_run()
    _set_run_font(r_instr, size=12)
    r_instr._r.append(parse_xml(
        r'<w:instrText %s xml:space="preserve"> TOC \o "1-3" \h \z \u </w:instrText>' % nsdecls("w")
    ))

    r_sep = p.add_run()
    _set_run_font(r_sep, size=12)
    r_sep._r.append(parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w")))

    r_msg = p.add_run("Nhấn chuột phải và chọn Update Field (hoặc phím F9) để cập nhật số trang mục lục.")
    _set_run_font(r_msg, size=12, italic=True)

    r_end = p.add_run()
    _set_run_font(r_end, size=12)
    r_end._r.append(parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w")))


def add_unindexed_title(doc, title, page_break=False):
    if page_break:
        doc.add_page_break()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(14)
    p.paragraph_format.keep_with_next = True
    _set_run_font(p.add_run(title.upper()), size=15, bold=True)
    return p


def add_chapter_heading(doc, title, page_break=True):
    if page_break:
        doc.add_page_break()
    p = doc.add_paragraph(style="Heading 1")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    _set_run_font(p.add_run(title.upper()), size=15, bold=True)
    return p


def add_h2(doc, text):
    p = doc.add_paragraph(style="Heading 2")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    _set_run_font(p.add_run(text), size=13.5, bold=True)
    return p


def add_h3(doc, text):
    p = doc.add_paragraph(style="Heading 3")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    _set_run_font(p.add_run(text), size=13, bold=True, italic=True)
    return p


def add_body(doc, text, indent=True, space_after=6):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    if indent:
        p.paragraph_format.first_line_indent = Cm(0.8)
    _set_run_font(p.add_run(text), size=13, bold=False)
    return p


def add_grid_table(doc, caption, headers, rows, col_widths=None, font_size=11):
    if caption:
        pc = doc.add_paragraph()
        pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pc.paragraph_format.space_before = Pt(8)
        pc.paragraph_format.space_after = Pt(4)
        pc.paragraph_format.keep_with_next = True
        _set_run_font(pc.add_run(caption), size=11.5, bold=False, italic=True)

    table = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    table._tbl.tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:left w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:right w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '</w:tblBorders>'
    ))

    def set_cell_margins(cell, top=60, bottom=60, left=85, right=85):
        tcPr = cell._tc.get_or_add_tcPr()
        tcMar = OxmlElement("w:tcMar")
        for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
            node = OxmlElement(f"w:{m}")
            node.set(qn("w:w"), str(val))
            node.set(qn("w:type"), "dxa")
            tcMar.append(node)
        tcPr.append(tcMar)

    hdr_row = table.rows[0]
    hdr_row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for j, htext in enumerate(headers):
        cell = hdr_row.cells[j]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        if col_widths:
            cell.width = Cm(col_widths[j])
        set_cell_margins(cell, top=75, bottom=75)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.15
        _set_run_font(p.add_run(htext), size=font_size, bold=True)

    for i, rdata in enumerate(rows):
        row = table.rows[i + 1]
        for j, val in enumerate(rdata):
            cell = row.cells[j]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
            if col_widths:
                cell.width = Cm(col_widths[j])
            set_cell_margins(cell, top=55, bottom=55)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            _set_run_font(p.add_run(str(val)), size=font_size, bold=False)

    ps = doc.add_paragraph()
    ps.paragraph_format.space_before = Pt(0)
    ps.paragraph_format.space_after = Pt(6)
    return table


def add_figure(doc, img_path, caption, width_cm=15.0):
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(8)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(10)
    _set_run_font(p_cap.add_run(caption), size=11.5, bold=False, italic=True)


def add_borderless_meta_table(doc, rows):
    table = doc.add_table(rows=len(rows), cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table._tbl.tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none"/><w:bottom w:val="none"/>'
        '<w:left w:val="none"/><w:right w:val="none"/>'
        '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    ))
    widths = [5.8, 6.4]
    for i, (k, v) in enumerate(rows):
        row = table.rows[i]
        for j, (txt, is_bold) in enumerate([(k, False), (v, True)]):
            cell = row.cells[j]
            cell.width = Cm(widths[j])
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(3)
            _set_run_font(p.add_run(txt), size=13, bold=is_bold)


def build_docx_report():
    doc = Document()
    configure_styles_black(doc)
    enable_update_fields_on_open(doc)

    # ==========================================================================
    # SECTION 1: TRANG BIA (CO PAGE BORDER, KHONG SO TRANG)
    # ==========================================================================
    sec1 = doc.sections[0]
    sec1.page_width = Cm(21.0)
    sec1.page_height = Cm(29.7)
    sec1.top_margin = Cm(2.5)
    sec1.bottom_margin = Cm(2.5)
    sec1.left_margin = Cm(2.5)
    sec1.right_margin = Cm(2.5)
    set_page_border(sec1, enabled=True)
    set_section_page_numbering(sec1, fmt=None)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    _set_run_font(p.add_run("TRƯỜNG ĐẠI HỌC THỦY LỢI"), size=14, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(18)
    _set_run_font(p.add_run("KHOA CÔNG NGHỆ THÔNG TIN"), size=14, bold=True)

    if TLU_LOGO_PATH.exists():
        p_logo = doc.add_paragraph()
        p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_logo.paragraph_format.space_before = Pt(4)
        p_logo.paragraph_format.space_after = Pt(24)
        p_logo.add_run().add_picture(str(TLU_LOGO_PATH), width=Cm(3.4))

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    _set_run_font(p.add_run("BÁO CÁO ĐỒ ÁN CUỐI KỲ"), size=17, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(22)
    _set_run_font(p.add_run("Học phần: Xử lý Âm thanh và Tiếng nói"), size=13.5, bold=False)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(34)
    p.paragraph_format.line_spacing = 1.35
    _set_run_font(
        p.add_run("TỔNG HỢP TIẾNG NÓI HỘI THOẠI TRONG NGỮ CẢNH \nPHÂN BIỆT CÂU HỎI, XÁC NHẬN VÀ NHẮC LẠI"),
        size=15.5, bold=True
    )

    add_borderless_meta_table(doc, [
        ("Sinh viên thực hiện:", "Nguyễn Hồng Phúc"),
        ("Mã số sinh viên:", "2351260680"),
        ("Lớp:", "65TTNT"),
        ("Giảng viên hướng dẫn:", "[Điền tên giảng viên hướng dẫn]"),
    ])

    for _ in range(5):
        sp = doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(8)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(12)
    _set_run_font(p.add_run("Hà Nội, tháng 12 năm 2026"), size=13, bold=True)

    # ==========================================================================
    # SECTION 2: PHAN DAU (KHONG PAGE BORDER, DANH SO LA MA i, ii, iii, ...)
    # ==========================================================================
    sec2 = doc.add_section(WD_SECTION.NEW_PAGE)
    sec2.page_width = Cm(21.0)
    sec2.page_height = Cm(29.7)
    sec2.top_margin = Cm(2.5)
    sec2.bottom_margin = Cm(2.5)
    sec2.left_margin = Cm(3.0)
    sec2.right_margin = Cm(2.0)
    set_page_border(sec2, enabled=False)
    set_section_page_numbering(sec2, fmt="lowerRoman", start=1)

    add_unindexed_title(doc, "MỤC LỤC", page_break=False)
    add_toc_field(doc)

    add_chapter_heading(doc, "DANH MỤC HÌNH ẢNH", page_break=True)
    for item in [
        "Hình 3.1. Biểu đồ Use Case tổng thể của hệ thống VN-ConvTTS",
        "Hình 3.2. Sơ đồ thực thể và luồng dữ liệu của hệ thống",
        "Hình 3.3. Kiến trúc hệ thống 3 tầng và luồng xử lý lai Neural-DSP",
        "Hình 3.4. Biểu đồ tuần tự (Sequence Diagram) cho luồng tổng hợp tiếng nói (UC-01)",
        "Hình 3.5. Biểu đồ hoạt động (Activity Diagram) quy trình tiền xử lý và huấn luyện không rò rỉ",
        "Hình 3.6. Đường cong tần số cơ bản (F0) trung bình theo 3 loại ngữ cảnh trên 5 câu thử nghiệm",
        "Hình 3.7. Kết quả dự đoán ngữ điệu và phân cụm F0 của mô hình ConversationalProsodyPredictor",
        "Hình 3.8. Ma trận nhầm lẫn phân loại hành vi lời nói và điểm MOS đánh giá chủ quan sơ bộ",
    ]:
        pf = doc.add_paragraph()
        pf.paragraph_format.space_after = Pt(5)
        pf.paragraph_format.line_spacing = 1.2
        _set_run_font(pf.add_run(item), size=12.5)

    add_chapter_heading(doc, "DANH MỤC BẢNG", page_break=True)
    for item in [
        "Bảng 1.1. Tổng hợp các kiến thức lý thuyết nền tảng và vai trò áp dụng trong đề tài",
        "Bảng 1.2. So sánh đặc tính kỹ thuật giữa STFT Phase Vocoder và Praat TD-PSOLA",
        "Bảng 2.1. So sánh kiến trúc giải pháp đề xuất với bài báo tham khảo và các nghiên cứu nền tảng",
        "Bảng 2.2. Trích dẫn một số bộ ba ngữ cảnh mẫu trong kịch bản thu thập dữ liệu",
        "Bảng 2.3. Thông số kiến trúc và cấu hình huấn luyện mạng ConversationalProsodyPredictor",
        "Bảng 2.4. Danh sách 9 giọng đọc tiếng Việt tích hợp trong động cơ TTS nền",
        "Bảng 2.5. Cấu hình luật điều biến ngữ điệu Praat TD-PSOLA cho 3 hành vi lời nói",
        "Bảng 3.1. Danh sách các tác nhân (Actors) tương tác với hệ thống",
        "Bảng 3.2. Danh sách 9 User Stories theo cấu trúc chuẩn",
        "Bảng 3.3. Đặc tả ca sử dụng UC-01: Tổng hợp tiếng nói theo ngữ cảnh",
        "Bảng 3.4. Đặc tả ca sử dụng UC-02: So sánh đối chiếu bộ ba ngữ cảnh (Triplet)",
        "Bảng 3.5. Đặc tả ca sử dụng UC-03, UC-04 và UC-06 của hệ thống",
        "Bảng 3.6. Danh sách các điểm cuối (API Endpoints) của Backend FastAPI",
        "Bảng 3.7. Cấu trúc tổ chức mã nguồn và vai trò từng mô-đun trong dự án",
        "Bảng 3.8. Phân bố tập dữ liệu Train / Validation / Test theo cấp độ Triplet",
        "Bảng 3.9. Kết quả kiểm thử chức năng và kiểm thử tự động (Smoke Test)",
        "Bảng 3.10. Kết quả huấn luyện và đánh giá mô hình ConversationalProsodyPredictor",
        "Bảng 3.11. Kết quả đánh giá độ lệch tần số cơ bản F0 theo 3 loại ngữ cảnh (5 câu thử nghiệm)",
        "Bảng 3.12. So sánh định lượng 3 chế độ (neutral / rule_based / predictor_driven) trên cùng dạng sóng nền",
        "Bảng 3.13. Kết quả đánh giá chủ quan sơ bộ (N = 1, 15 lượt đánh giá)",
    ]:
        pb = doc.add_paragraph()
        pb.paragraph_format.space_after = Pt(4)
        pb.paragraph_format.line_spacing = 1.15
        _set_run_font(pb.add_run(item), size=11.5)

    # --- TOM TAT ---
    add_chapter_heading(doc, "TÓM TẮT", page_break=True)
    add_body(
        doc,
        "Trong giao tiếp hội thoại tự nhiên, cùng một chuỗi văn bản tiếng Việt có thể biểu đạt các hành vi ngôn ngữ hoàn toàn khác nhau phụ thuộc vào đặc trưng ngữ điệu (prosody) [1]. Cụ thể, câu hỏi (Question) thường nâng tần số cơ bản (F0) ở các âm tiết cuối câu, câu xác nhận (Confirmation) thể hiện đường bao cao độ ổn định và giảm dần ở cuối câu, còn câu nhắc lại (Repetition) thường tăng cường cao độ ở phần đầu câu kèm khoảng ngắt nghỉ ngắn để làm rõ thông tin. Tuy nhiên, phần lớn các hệ thống tổng hợp tiếng nói (Text-to-Speech – TTS) tiếng Việt hiện nay vẫn tổng hợp từng câu độc lập với ngữ điệu trung tính, chưa đáp ứng tốt yêu cầu phân biệt ba hành vi hội thoại này [3], [4]."
    )
    add_body(
        doc,
        "Báo cáo này trình bày việc xây dựng một hệ thống tổng hợp tiếng nói hội thoại tiếng Việt lai giữa học sâu và xử lý tín hiệu số (Hybrid Neural-DSP, gọi là VN-ConvTTS), lấy cảm hứng từ phương pháp biểu diễn ngữ điệu rời rạc cấp độ âm vị trong bài báo tham khảo của nhóm nghiên cứu Samsung AI [2]. Về mặt dữ liệu, nhóm xây dựng bộ dữ liệu bộ ba ngữ cảnh (Triplet Corpus) gồm 162 tệp âm thanh WAV tổng hợp chất lượng cao từ ElevenLabs (27 bộ ba × 3 hành vi × 2 người nói el_nam và el_nu), chuẩn hóa về 22.050 Hz Mono và gióng hàng cưỡng bức CTC bằng Wav2Vec2 thành 162 tệp .TextGrid (7.203 phân đoạn âm vị) [8], [10]. Trên cơ sở phân chia nghiêm ngặt theo cấp độ Triplet (19 Train / 4 Validation / 4 Held-out Test) và tăng cường 13 lần duy nhất trên tập Train (6 mức pitch shift và 6 mức tempo scaling, tạo 1.482 mẫu), mạng học sâu ConversationalProsodyPredictor (PhonemeTextEncoder gồm Conv1D, BatchNorm và BiLSTM kết hợp hai nhánh BiLSTM 2 tầng dự đoán 15 cụm F0 và 15 cụm Duration bằng hàm mất mát Ordinal Regression Loss) được huấn luyện thành công trên CPU."
    )
    add_body(
        doc,
        "Trong kiến trúc triển khai hiện tại, hệ thống hỗ trợ đồng thời hai chế độ điều biến Praat TD-PSOLA một lượt trên nền động cơ TTS tiền huấn luyện (VieNeu-TTS v3 Turbo với 6 giọng chuẩn Bắc, Edge-TTS và gTTS) [6], [9]: chế độ rule_based áp dụng bộ luật cao độ và trường độ tường minh cho ba hành vi hội thoại (mặc định trên Web UI để đạt độ tương phản thính giác mạnh), và chế độ predictor_driven (hỗ trợ qua API và kịch bản thực nghiệm) nối trực tiếp chuỗi nhãn 15 cụm F0 và Duration do ConversationalProsodyPredictor dự đoán vào PitchTier và DurationTier của Praat TD-PSOLA (tiệm cận quy trình suy luận của bài báo tham khảo [2]). Trên tập Held-out Test độc lập (24 mẫu), ProsodyPredictor đạt F0 MAE = 1,265 và F0 Acc ±1 = 66,36% (Duration Acc ±1 = 35,06%). Thực nghiệm so sánh có kiểm soát trên đúng 5 cặp câu–waveform nền trong evaluation/audio_samples/ xác nhận chế độ predictor_driven tạo đúng chiều dịch chuyển ngữ điệu cho cả ba hành vi (Câu hỏi +0,60 Hz cuối câu, Xác nhận −4,59 Hz cuối câu, Nhắc lại +7,36 Hz đầu câu; RTF = 0,085–0,100), trong khi chế độ rule_based tạo biên độ phân tách F0 mạnh hơn (RTF = 0,056–0,060). Khảo sát nghe chủ quan sơ bộ (N = 1, 15 mẫu) đạt độ chính xác 100% và MOS tự nhiên 4,00/5,00."
    )
    p_kw = doc.add_paragraph()
    p_kw.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_kw.paragraph_format.space_before = Pt(6)
    _set_run_font(p_kw.add_run("Từ khóa: "), size=13, bold=True)
    _set_run_font(
        p_kw.add_run("Tổng hợp tiếng nói hội thoại, TTS tiếng Việt, ngữ điệu rời rạc, Ordinal Regression, TD-PSOLA, pYIN, BiLSTM, hành vi lời nói."),
        size=13, italic=True
    )

    # --- DANH MUC THUAT NGU VA KY HIEU (KHONG DUNG BANG) ---
    add_chapter_heading(doc, "DANH MỤC THUẬT NGỮ VÀ KÝ HIỆU", page_break=True)
    for term, desc in [
        ("TTS (Text-to-Speech): ", "Hệ thống tổng hợp tiếng nói từ văn bản đầu vào."),
        ("F0 (Fundamental Frequency): ", "Tần số cơ bản của dao động dây thanh (đơn vị Hz), đại lượng vật lý quyết định cao độ tiếng nói."),
        ("TD-PSOLA (Time-Domain Pitch-Synchronous Overlap-Add): ", "Thuật toán biến đổi cao độ và trường độ tín hiệu tiếng nói trực tiếp trên miền thời gian đồng bộ theo chu kỳ cơ bản."),
        ("STFT (Short-Time Fourier Transform): ", "Biến đổi Fourier ngắn hạn dùng để phân tích tín hiệu trên miền thời gian – tần số."),
        ("pYIN (Probabilistic YIN): ", "Thuật toán ước lượng xác suất đường cong tần số cơ bản F0 kết hợp mô hình Markov ẩn nhằm hạn chế lỗi nhảy quãng tám."),
        ("CTC (Connectionist Temporal Classification): ", "Hàm mất mát cho phép huấn luyện và thực hiện gióng hàng cưỡng bức (forced alignment) giữa chuỗi âm vị và tín hiệu âm thanh."),
        ("BiLSTM (Bidirectional Long Short-Term Memory): ", "Mạng nơ-ron hồi tiếp hai chiều có khả năng học phụ thuộc ngữ cảnh từ cả hai phía của chuỗi âm vị."),
        ("Ordinal Regression Loss: ", "Hàm mất mát hồi quy thứ tự dựa trên Binary Cross-Entropy with Logits trên các ngưỡng phân lớp liên tiếp, bảo toàn quan hệ thứ tự giữa các cụm ngữ điệu."),
        ("Formant: ", "Các dải tần số cộng hưởng đặc trưng của đường thanh quản, quyết định âm sắc nguyên âm và đặc trưng nhận diện người nói."),
        ("MOS (Mean Opinion Score): ", "Chỉ số đánh giá chất lượng chủ quan trung bình của người nghe trên thang điểm từ 1 đến 5."),
        ("RMSE (Root Mean Square Error): ", "Sai số căn bậc hai trung bình đo mức độ chênh lệch giữa đường cong F0 tổng hợp và đường cong F0 tham chiếu."),
        ("GPE (Gross Pitch Error): ", "Tỷ lệ khung tín hiệu hữu thanh có sai lệch tương đối về tần số cơ bản F0 vượt quá ngưỡng 20%."),
        ("VDE (Voicing Decision Error): ", "Tỷ lệ khung tín hiệu bị phân loại sai giữa trạng thái hữu thanh (voiced) và vô thanh (unvoiced)."),
        ("RTF (Real-Time Factor): ", "Hệ số thời gian thực, bằng tỷ số giữa thời gian tính toán và thời lượng âm thanh đầu ra (RTF < 1 thể hiện tốc độ nhanh hơn thời gian thực)."),
        ("Triplet (Q / C / R): ", "Bộ ba mẫu câu có cùng chủ đề hội thoại biểu đạt 3 hành vi khác nhau: Câu hỏi (Question), Xác nhận (Confirmation) và Nhắc lại (Repetition)."),
    ]:
        pg = doc.add_paragraph()
        pg.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pg.paragraph_format.space_before = Pt(0)
        pg.paragraph_format.space_after = Pt(4)
        pg.paragraph_format.line_spacing = 1.2
        _set_run_font(pg.add_run(term), size=12.5, bold=True)
        _set_run_font(pg.add_run(desc), size=12.5, bold=False)

    # --- LOI MO DAU ---
    add_chapter_heading(doc, "LỜI MỞ ĐẦU", page_break=True)
    add_body(
        doc,
        "Trong thập kỷ gần đây, sự phát triển mạnh mẽ của trí tuệ nhân tạo và xử lý ngôn ngữ tự nhiên đã thúc đẩy các hệ thống tương tác bằng giọng nói như trợ lý ảo, tổng đài chăm sóc khách hàng tự động và các tác tử hội thoại đa phương thức. Trong chuỗi xử lý của những hệ thống này, thành phần tổng hợp tiếng nói (Text-to-Speech – TTS) đóng vai trò giao diện truyền đạt thông tin trực tiếp tới người dùng [1]. Tuy nhiên, người nghe hiện đại không chỉ đòi hỏi máy tính phát âm đúng chính tả và rõ ràng, mà còn kỳ vọng tiếng nói tổng hợp thể hiện đúng sắc thái ngữ điệu tương ứng với mục đích giao tiếp trong từng lượt lời hội thoại [3], [4]."
    )
    add_body(
        doc,
        "Đối với tiếng Việt – một ngôn ngữ đơn lập có hệ thống sáu thanh điệu từ vựng – bài toán điều khiển ngữ điệu hội thoại mang tính đặc thù và độ khó cao. Nguyên nhân là tần số cơ bản F0 đồng thời đảm nhiệm hai chức năng chồng lấp nhau: duy trì đường nét thanh điệu cục bộ trên từng âm tiết để phân biệt nghĩa từ vựng và tạo lập đường bao ngữ điệu toàn cục ở cấp câu để biểu đạt ý định giao tiếp [1]. Do đó, giải pháp xử lý ngữ điệu cần bảo toàn hình dạng tương đối của thanh điệu cục bộ, đồng thời tạo ra độ tương phản rõ ràng giữa các hành vi hội thoại."
    )
    add_body(
        doc,
        "Xuất phát từ nhu cầu thực tiễn và các thách thức kỹ thuật nêu trên, đồ án cuối kỳ học phần Xử lý Âm thanh và Tiếng nói thực hiện đề tài “Tổng hợp tiếng nói hội thoại trong ngữ cảnh phân biệt câu hỏi, xác nhận và nhắc lại”. Lấy cảm hứng từ phương pháp biểu diễn ngữ điệu rời rạc cấp âm vị của bài báo tham khảo Samsung AI [2], đồ án hướng tới bốn mục tiêu cụ thể: hệ thống hóa cơ sở lý thuyết về ngữ điệu tiếng nói và biến đổi tín hiệu miền thời gian; xây dựng quy trình dữ liệu bộ ba ngữ cảnh (Triplet Corpus) không rò rỉ dữ liệu cùng gióng hàng cưỡng bức Wav2Vec2-CTC; thiết kế và huấn luyện mô hình học sâu dự đoán nhãn ngữ điệu rời rạc kết hợp bộ tổng hợp nền VieNeu-TTS v3 Turbo và bộ điều biến Praat TD-PSOLA một lượt; và đóng gói thành ứng dụng web ba tầng hoàn chỉnh kèm quy trình đánh giá khách quan và chủ quan."
    )
    add_body(
        doc,
        "Bố cục của báo cáo gồm ba chương chính cùng phần Kết luận và Tài liệu tham khảo. Chương I trình bày đặt vấn đề nghiên cứu và hệ thống cơ sở lý thuyết nền tảng áp dụng. Chương II trình bày chi tiết giải pháp kiến trúc lai Hybrid Neural-DSP, chỉ rõ phần kế thừa từ bài báo tham khảo [2] và phần thiết kế riêng của nhóm, từ dữ liệu, trích xuất đặc trưng, kiến trúc mạng nơ-ron cho đến bộ điều biến Praat TD-PSOLA. Chương III đi sâu vào phân tích, thiết kế hệ thống theo chuẩn UML cùng toàn bộ kết quả kiểm thử tự động, huấn luyện mô hình, đánh giá khách quan và khảo sát nghe mù."
    )

    # ==========================================================================
    # SECTION 3: NOI DUNG CHINH (KHONG PAGE BORDER, DANH SO A RAP 1, 2, 3, ...)
    # ==========================================================================
    sec3 = doc.add_section(WD_SECTION.NEW_PAGE)
    sec3.page_width = Cm(21.0)
    sec3.page_height = Cm(29.7)
    sec3.top_margin = Cm(2.5)
    sec3.bottom_margin = Cm(2.5)
    sec3.left_margin = Cm(3.0)
    sec3.right_margin = Cm(2.0)
    set_page_border(sec3, enabled=False)
    set_section_page_numbering(sec3, fmt="decimal", start=1)

    # ==========================================================================
    # CHUONG I: CO SO LY THUYET
    # ==========================================================================
    add_chapter_heading(doc, "CHƯƠNG I. CƠ SỞ LÝ THUYẾT", page_break=False)

    add_h2(doc, "1.1. Đặt vấn đề: Tại sao thực hiện đề tài?")
    add_body(
        doc,
        "Trong hội thoại tự nhiên, cùng một chuỗi từ vựng tiếng Việt có thể biểu thị những hành vi giao tiếp khác biệt tùy thuộc vào đường nét ngữ điệu [1]. Xét câu thoại phổ biến: “Chiều nay nhóm mình họp lúc năm giờ”. Khi người nói nâng tần số cơ bản F0 ở các âm tiết cuối câu, người nghe nhận diện ngay đây là một Câu hỏi (Question) nhằm xác minh lịch họp. Ngược lại, nếu đường cong F0 duy trì ổn định và hạ xuống dứt khoát ở cuối câu, phát ngôn mang ý nghĩa Xác nhận (Confirmation) cho biết thông tin đã được thống nhất. Trong trường hợp đối phương nghe chưa rõ hoặc bày tỏ sự bất ngờ, người nói sử dụng Câu nhắc lại (Repetition) với cao độ đầu câu tăng mạnh, nhấn rõ cụm từ trọng tâm và có khoảng ngắt nghỉ ngắn giữa các vế."
    )
    add_body(
        doc,
        "Tuy nhiên, đa số các hệ thống tổng hợp tiếng nói tiếng Việt hiện hành vẫn hoạt động theo cơ chế tổng hợp câu đơn độc lập (sentence-level TTS). Do đầu vào chỉ gồm chuỗi văn bản thuần túy mà không kèm thông tin về hành vi lời nói, âm thanh đầu ra thường mang ngữ điệu trung tính đồng nhất, làm giảm tính tự nhiên và gây khó khăn cho việc phân biệt ý định giao tiếp trong các ứng dụng như trợ lý ảo hay tổng đài tự động [3], [4]."
    )
    add_body(
        doc,
        "Ở góc độ nghiên cứu, bài báo tham khảo Samsung AI [2] và các công trình Conversational TTS [3], [4] đề xuất tích hợp trực tiếp biểu diễn ngữ điệu vào bộ mã hóa âm học (acoustic model) và bộ giải mã sóng âm (vocoder) toàn trình. Tuy nhiên, việc huấn luyện từ đầu một mô hình TTS toàn trình như FastSpeech 2 [5] hay VITS [11] đòi hỏi hàng chục giờ dữ liệu thu âm phòng thu chuẩn cùng hạ tầng GPU công suất lớn, vượt quá điều kiện nguồn lực của một đồ án học phần. Vì vậy, đề tài lựa chọn hướng tiếp cận lai giữa học sâu và xử lý tín hiệu số (Hybrid Neural-DSP): kế thừa kỹ thuật biểu diễn ngữ điệu rời rạc (15 cụm F0 và Duration, chuẩn hóa Z-score, phân cụm K-Means và Balanced Clustering, hồi quy thứ tự Ordinal Regression) từ bài báo tham khảo [2] để xây dựng mô hình dự đoán ngữ điệu cấp âm vị, đồng thời kết hợp động cơ TTS nền tiền huấn luyện với thuật toán Praat TD-PSOLA một lượt [6], [9] để biến đổi trực tiếp dạng sóng theo ba hành vi hội thoại."
    )

    add_h2(doc, "1.2. Đặc trưng âm học của tiếng nói và ngữ điệu trong ngôn ngữ thanh điệu")
    add_body(
        doc,
        "Theo mô hình nguồn – bộ lọc (source-filter model) trong giáo trình Spoken Language Processing của Huang, Acero và Hon [1], tín hiệu tiếng nói được hình thành từ sự kết hợp giữa nguồn kích thích và bộ lọc đường thanh quản. Nguồn kích thích phát sinh từ dao động tuần hoàn của dây thanh đối với âm hữu thanh (voiced) hoặc luồng khí nhiễu loạn đối với âm vô thanh (unvoiced), tạo nên tần số cơ bản F0 (đơn vị Hz) quyết định cao độ (pitch). Bộ lọc đường thanh quản tạo ra các dải tần số cộng hưởng gọi là formant (F1, F2, F3...), quyết định âm sắc nguyên âm và đặc trưng nhận diện người nói [1]."
    )
    add_body(
        doc,
        "Ở cấp độ siêu đoạn tính, ngữ điệu (prosody) bao gồm ba đặc trưng âm học cơ bản là đường cong tần số cơ bản F0, trường độ âm vị (segmental duration) và năng lượng tín hiệu (energy) [1]. Trong các mục 14.3.7, 15.2 và 15.4.6 của giáo trình [1], các tác giả nhấn mạnh rằng biến thiên F0 ở vùng biên cuối câu là dấu hiệu âm học then chốt để phân định câu nghi vấn và câu khẳng định, trong khi sự tăng cao độ vùng đầu câu kết hợp với thay đổi nhịp ngắt nghỉ thường đảm nhiệm chức năng nhấn mạnh hoặc nhắc lại. Riêng với tiếng Việt, đường cong F0 vừa biểu diễn sáu thanh điệu từ vựng (ngang, huyền, sắc, hỏi, ngã, nặng) ở cấp âm tiết, vừa biểu diễn ngữ điệu ở cấp câu. Vì vậy, phép điều biến F0 phải tuân theo quy tắc nhân tỷ lệ mượt trên đường bao toàn cục nhằm bảo toàn hình dạng thanh điệu cục bộ của từng âm tiết [1]."
    )

    add_h2(doc, "1.3. Biểu diễn ngữ điệu rời rạc và tổng quan các mô hình TTS hiện đại")
    add_body(
        doc,
        "Công nghệ tổng hợp tiếng nói hiện đại đã chuyển dịch từ tổng hợp ghép nối đơn vị âm thanh [1], [6] sang các mô hình học sâu thần kinh như FastSpeech 2 [5] và VITS [11]. Trong FastSpeech 2 [5], khối Variance Adaptor dự đoán trực tiếp giá trị liên tục của cao độ, trường độ và năng lượng ở cấp độ âm vị. Tuy nhiên, khi dữ liệu huấn luyện có quy mô hạn chế hoặc biến thiên lớn giữa nhiều người nói, hồi quy giá trị liên tục dễ gặp hiện tượng suy giảm về giá trị trung bình (over-smoothing). Để khắc phục hạn chế này, bài báo tham khảo Samsung AI [2] đề xuất phương pháp biểu diễn ngữ điệu bằng nhãn rời rạc ở cấp độ âm vị: thực hiện gióng hàng cưỡng bức để lấy thời lượng âm vị, trích xuất F0 trung bình trên từng âm vị, chuẩn hóa Z-score theo từng người nói nhằm loại bỏ sai lệch giới tính và âm vực, sau đó phân cụm F0 bằng thuật toán K-Means thành 15 nhãn dùng chung và phân cụm trường độ bằng chiến lược cân bằng (balanced clustering) thành 15 nhãn."
    )
    add_body(
        doc,
        "Một đóng góp quan trọng khác được kế thừa từ bài báo [2] là việc huấn luyện bộ dự đoán ngữ điệu bằng hàm mất mát hồi quy thứ tự (Ordinal Regression Loss) thay vì phân loại đa lớp thông thường (Cross-Entropy). Do 15 nhãn F0 (từ 1 đến 15) và 15 nhãn Duration mang quan hệ thứ tự tăng dần tự nhiên, bài toán được chuyển đổi thành 14 bài toán phân loại nhị phân tại các ngưỡng thứ tự liên tiếp và tối ưu bằng Binary Cross-Entropy with Logits. Cách tiếp cận này phạt nặng hơn các dự đoán lệch xa ngưỡng thật và cho phép đánh giá đồng thời sai số MAE cũng như độ chính xác trong ngưỡng dung sai ±1 cụm. Bên cạnh đó, các nghiên cứu về TTS hội thoại [3], [4] nhấn mạnh vai trò của vector nhúng hành vi lời nói (dialogue act embedding) trong việc điều kiện hóa đường cong ngữ điệu theo từng lượt lời."
    )

    add_h2(doc, "1.4. Gióng hàng cưỡng bức CTC và nhận dạng tiếng nói Wav2Vec2")
    add_body(
        doc,
        "Để xây dựng tập nhãn ngữ điệu ở cấp độ âm vị cho 162 tệp âm thanh mà không tốn công gán nhãn thủ công, hệ thống áp dụng kỹ thuật gióng hàng cưỡng bức (forced alignment) dựa trên mô hình tự giám sát wav2vec 2.0 [8] kết hợp hàm mất mát Connectionist Temporal Classification (CTC) [10]. Mô hình wav2vec 2.0 học biểu diễn ngữ âm trực tiếp từ dạng sóng thô thông qua mạng tích chập đa tầng và khối mã hóa Transformer [8]. Khi tinh chỉnh trên dữ liệu tiếng Việt (mô hình nguyenvulebinh/wav2vec2-base-vietnamese-250h [8]) với hàm mục tiêu CTC [10], mô hình xuất ra ma trận xác suất hậu nghiệm của từng đơn vị ngữ âm theo từng khung thời gian. Bằng cách áp dụng giải mã Viterbi cưỡng bức theo chuỗi phiên âm chuẩn, hệ thống tự động xác định ranh giới thời gian [xmin, xmax] cho từng âm vị và xuất ra tệp chuẩn Praat .TextGrid [9]."
    )

    add_h2(doc, "1.5. Biến đổi tín hiệu miền thời gian TD-PSOLA và ước lượng F0 bằng pYIN")
    add_body(
        doc,
        "Trong khâu biến đổi tín hiệu âm thanh nền trung tính để tạo sắc thái ngữ điệu, hai phương pháp kỹ thuật phổ biến là Phase Vocoder trên miền tần số STFT và TD-PSOLA trên miền thời gian [1], [6]. Đối với STFT Phase Vocoder, việc kéo giãn thời gian hoặc nâng cao độ trên các cửa sổ tần số cố định dễ làm phát sinh sai lệch pha giữa các hài âm, gây suy giảm độ rõ và nhiễu vang kim loại ở các âm tiết cuối câu. Ngược lại, thuật toán TD-PSOLA do Moulines và Charpentier đề xuất [6] (được trình bày chi tiết tại Chương 16 của giáo trình [1]) tách các phân đoạn sóng âm bằng cửa sổ Hanning đồng bộ theo đúng chu kỳ dao động dây thanh (pitch marks), sau đó thay đổi khoảng cách giữa các phân đoạn và cộng chồng lấp (overlap-add) để điều chỉnh cao độ hoặc nhân bản/lược bớt phân đoạn để điều chỉnh trường độ. Do đáp ứng xung của đường thanh quản trong từng phân đoạn ngắn không bị biến dạng, cấu trúc cộng hưởng formant và âm sắc tự nhiên của người nói được bảo toàn nguyên vẹn [1], [6], [9]. Bảng 1.2 so sánh trực tiếp các đặc tính kỹ thuật giữa hai phương pháp."
    )

    add_grid_table(
        doc,
        "Bảng 1.2. So sánh đặc tính kỹ thuật giữa STFT Phase Vocoder và Praat TD-PSOLA",
        ["Tiêu chí kỹ thuật", "STFT Phase Vocoder (librosa)", "Praat TD-PSOLA 1 lượt (parselmouth)"],
        [
            ["Miền xử lý tín hiệu", "Miền thời gian – tần số (STFT với cửa sổ cố định).", "Miền thời gian đồng bộ theo chu kỳ dây thanh (pitch-synchronous) [1], [6]."],
            ["Bảo toàn cấu trúc Formant", "Dễ bị dịch chuyển formant khi đổi cao độ nếu không bù đường bao phổ.", "Bảo toàn nguyên vẹn đáp ứng đường thanh quản và âm sắc giọng đọc [6], [9]."],
            ["Chất lượng âm cuối câu", "Dễ phát sinh sai lệch pha gây suy giảm độ rõ và nhiễu vang kim loại.", "Sóng âm mượt, tự nhiên, không xuất hiện hiện tượng nhiễu pha cuối câu."],
            ["Hiệu năng tính toán", "Chi phí biến đổi FFT/IFFT nhiều bước liên tiếp.", "Xử lý 1 lượt trực tiếp trên miền thời gian, đạt RTF trung bình 0,0767."],
            ["Sai số phân loại hữu thanh", "Thử nghiệm nội bộ trên phiên bản Phase Vocoder trước ghi nhận VDE = 22,49%.", "Đánh giá trên tập Test hiện tại ghi nhận VDE = 20,09%."],
        ],
        col_widths=[3.8, 6.0, 6.2],
        font_size=10.5
    )

    add_body(
        doc,
        "Song song với thuật toán biến đổi tín hiệu, việc trích xuất quỹ đạo tần số cơ bản F0 cho cả pipeline tạo nhãn lẫn bước đánh giá đầu ra được thực hiện bằng thuật toán pYIN do Mauch và Dixon đề xuất [7]. Bằng cách kết hợp ước lượng xác suất đa ngưỡng với mô hình Markov ẩn (HMM) và giải mã Viterbi, pYIN giảm thiểu hiệu quả lỗi nhảy quãng tám (octave error) và nâng cao độ chính xác khi phân định ranh giới hữu thanh – vô thanh [7]."
    )

    add_h2(doc, "1.6. Phương pháp luận đánh giá hệ thống tổng hợp tiếng nói")
    add_body(
        doc,
        "Theo khung lý thuyết đánh giá trong Chương 17 (mục 17.1.3 và 17.2.2) của giáo trình Spoken Language Processing [1], chất lượng hệ thống TTS cần được kiểm chứng đồng thời bằng đánh giá khách quan (glass-box evaluation) và đánh giá chủ quan (black-box evaluation). Ở phía khách quan, mô hình dự đoán ngữ điệu được đánh giá bằng Ordinal Regression Loss, F0 MAE, F0 Exact Accuracy, F0 Accuracy ±1, Duration MAE và Duration Accuracy ±1 trên tập Validation và tập Held-out Test độc lập. Đối với tín hiệu âm thanh tổng hợp, các chỉ số đo lường gồm độ lệch F0 vùng đầu và cuối câu (Δ Head, Δ Tail), hệ số thời gian thực RTF, Raw F0 RMSE (Hz), Contour RMSE chuẩn hóa âm vực (semitones), tỷ lệ lỗi cao độ lớn GPE (>20%) và tỷ lệ lỗi phân loại hữu thanh VDE [1], [7]. Ở phía chủ quan, khảo sát nghe mù (blind listening test) sử dụng các mẫu âm thanh ẩn nhãn xáo trộn ngẫu nhiên để đo tỷ lệ nhận diện đúng hành vi hội thoại và điểm trung bình MOS (thang 1–5) cho Độ tự nhiên và Độ rõ ý định [1]."
    )

    add_grid_table(
        doc,
        "Bảng 1.1. Tổng hợp các kiến thức lý thuyết nền tảng và vai trò áp dụng trong đề tài",
        ["Lĩnh vực lý thuyết", "Kiến thức / Thuật toán cốt lõi", "Vai trò áp dụng trong hệ thống VN-ConvTTS"],
        [
            ["Âm học và Ngữ điệu", "Mô hình nguồn–lọc, đường cong F0, thanh điệu tiếng Việt [1]", "Cơ sở định lượng sự khác biệt ngữ điệu giữa 3 hành vi Câu hỏi, Xác nhận và Nhắc lại."],
            ["Ngữ điệu rời rạc", "Z-score, K-Means (15 cụm), Balanced Clustering, Ordinal Regression [2]", "Kế thừa trực tiếp để lượng tử hóa dữ liệu và huấn luyện mạng ProsodyPredictor."],
            ["TTS Hội thoại", "Điều kiện hóa ngữ cảnh và kiến trúc TTS thần kinh [3], [4], [5], [11]", "Định hướng thiết kế Dialogue Act Embedding và lựa chọn động cơ TTS nền."],
            ["Gióng hàng cưỡng bức", "Wav2Vec2 tự giám sát và giải mã CTC [8], [10]", "Gióng hàng tự động 162 WAV thành 7.203 phân đoạn âm vị trong data/textgrids/."],
            ["Xử lý tín hiệu số", "Praat TD-PSOLA 1 lượt [1], [6], [9] và ước lượng F0 pYIN [7]", "Điều biến waveform theo luật Q/C/R bảo toàn formant; trích xuất F0 kiểm chứng."],
            ["Đánh giá hệ thống", "Glass-box (RMSE, GPE, VDE, RTF) và Black-box (MOS) [1]", "Đánh giá toàn diện độ chính xác thuật toán lẫn cảm nhận người nghe."],
        ],
        col_widths=[3.6, 5.4, 7.0],
        font_size=10.5
    )

    # ==========================================================================
    # CHUONG II: GIAI PHAP DE XUAT
    # ==========================================================================
    add_chapter_heading(doc, "CHƯƠNG II. GIẢI PHÁP ĐỀ XUẤT", page_break=True)

    add_h2(doc, "2.1. Tổng quan kiến trúc lai Hybrid Neural-DSP và ranh giới kế thừa bài báo")
    add_body(
        doc,
        "Cần xác định rõ vai trò của bài báo tham khảo Samsung AI [2] trong đề tài này: bài báo cung cấp nền tảng phương pháp luận về biểu diễn ngữ điệu rời rạc ở cấp độ âm vị, không phải yêu cầu bắt buộc phải tái hiện nguyên bản mô hình acoustic TTS đầu–cuối. Trong bài báo gốc [2], chuỗi nhãn F0 và Duration rời rạc được đưa trực tiếp vào prosody encoder của acoustic model TTS để sinh phổ Mel-spectrogram và dạng sóng âm thanh. Tuy nhiên, việc huấn luyện một acoustic model toàn trình như vậy đòi hỏi hàng chục giờ dữ liệu thu âm phòng thu và hạ tầng GPU lớn."
    )
    add_body(
        doc,
        "Do đó, nhóm thiết kế kiến trúc lai giữa học sâu và xử lý tín hiệu số (Hybrid Neural-DSP) tiệm cận sát quy trình của bài báo Ellinas và cộng sự [2] trong điều kiện dữ liệu cỡ nhỏ. Trước hết, mô-đun học sâu ConversationalProsodyPredictor kế thừa trực tiếp từ [2] các kỹ thuật biểu diễn 15 cụm rời rạc, chuẩn hóa Z-score F0 theo người nói, phân cụm K-Means cho F0, balanced clustering cho trường độ, tăng cường dữ liệu trên tập Train (6 mức pitch shift và 6 mức tempo scaling) và hàm mất mát Ordinal Regression Loss. Tiếp đó, thay vì huấn luyện lại toàn bộ acoustic model và neural vocoder từ đầu, hệ thống dùng động cơ TTS nền tiền huấn luyện (VieNeu-TTS v3 Turbo, Edge-TTS, gTTS) kết hợp bộ điều biến Praat TD-PSOLA một lượt [6], [9] với hai chế độ vận hành lựa chọn trực tiếp qua tham số API prosody_mode: chế độ predictor_driven ánh xạ trực tiếp phần dư Z-score của 15 cụm F0 và Duration do ProsodyPredictor dự đoán vào PitchTier và DurationTier của Praat, và chế độ rule_based áp dụng bộ luật Q/C/R tường minh nhằm đạt độ tương phản ngữ điệu mạnh trên dữ liệu cỡ nhỏ."
    )

    add_grid_table(
        doc,
        "Bảng 2.1. So sánh kiến trúc giải pháp đề xuất với bài báo tham khảo và các nghiên cứu nền tảng",
        ["Tiêu chí kỹ thuật", "Bài báo tham khảo Samsung AI [2] & TTS toàn trình [3], [4]", "Giải pháp lai đề xuất (VN-ConvTTS)"],
        [
            ["Cơ chế tổng hợp waveform", "Đưa nhãn prosody trực tiếp vào Acoustic Model và Neural Vocoder để sinh sóng âm.", "TTS nền tiền huấn luyện + Praat TD-PSOLA 1 lượt [6], [9] hỗ trợ 2 chế độ: predictor_driven và rule_based."],
            ["Vai trò ProsodyPredictor", "Dự đoán nhãn F0/Duration khi suy luận để cấp cho Acoustic Model.", "Hiển thị nhãn 15 cụm trong JSON và điều khiển trực tiếp PitchTier/DurationTier ở chế độ predictor_driven."],
            ["Phần kế thừa trực tiếp", "Z-score F0, K-Means 15 cụm, Balanced Clustering 15 cụm, Ordinal Regression, Augmentation.", "Triển khai đầy đủ toàn bộ các kỹ thuật biểu diễn và huấn luyện này trong prosody_predictor.py."],
            ["Quy mô dữ liệu & Phần cứng", "Cần kho dữ liệu đa người nói hàng chục giờ và cụm GPU lớn.", "162 mẫu Triplet tổng hợp ElevenLabs (7,87 phút) + tăng cường ×13; huấn luyện trên CPU."],
            ["Ứng dụng thực tế", "Dừng ở nghiên cứu học thuật và thực nghiệm ngoại tuyến.", "Đóng gói hoàn chỉnh Web 3 tầng (FastAPI + Web SPA + Gradio) và bộ kiểm thử smoke test."],
        ],
        col_widths=[3.4, 6.2, 6.4],
        font_size=10.5
    )

    add_h2(doc, "2.2. Thiết kế bộ dữ liệu Triplet và quy trình gióng hàng cưỡng bức")
    add_body(
        doc,
        "Để cô lập ảnh hưởng của nội dung văn bản khỏi sắc thái ngữ điệu hội thoại, bộ dữ liệu của đề tài được thiết kế theo cấu trúc bộ ba đối xứng (Triplet Corpus) gồm 27 tình huống hội thoại quen thuộc (mã từ TRIP_001 đến TRIP_027 trong tệp recording_script_sample.csv). Mỗi bộ ba bao gồm đầy đủ ba hành vi Câu hỏi (Question – Q), Câu xác nhận (Confirmation – C) và Câu nhắc lại (Repetition – R) xoay quanh cùng chủ đề và từ khóa cốt lõi. Bảng 2.2 trích dẫn ba bộ ba ngữ cảnh tiêu biểu từ kịch bản dữ liệu."
    )

    add_grid_table(
        doc,
        "Bảng 2.2. Trích dẫn một số bộ ba ngữ cảnh mẫu trong kịch bản thu thập dữ liệu",
        ["Mã Triplet", "Hành vi", "Nội dung câu hội thoại tiếng Việt", "Đặc trưng ngữ điệu mục tiêu"],
        [
            ["TRIP_001", "Question (Q)", "Bạn vừa nộp bài tập lớn môn xử lý tiếng nói rồi à?", "Nâng cao độ F0 rõ rệt ở cuối câu (“rồi à”)."],
            ["TRIP_001", "Confirmation (C)", "Tôi vừa nộp bài tập lớn môn xử lý tiếng nói rồi đấy.", "Hạ giọng dứt khoát ở cuối câu (“rồi đấy”), nhịp đều."],
            ["TRIP_001", "Repetition (R)", "Bài tập lớn á? Nộp rồi cơ à?", "Tăng mạnh F0 và kéo dài cụm đầu câu, nhấn rõ trọng âm."],
            ["TRIP_002", "Question (Q)", "Chiều nay nhóm mình họp lúc năm giờ đúng không?", "Cao độ tăng dần về cuối câu (“đúng không”)."],
            ["TRIP_002", "Confirmation (C)", "Chiều nay nhóm mình họp lúc năm giờ nhé.", "Âm lượng ổn định, hạ nhẹ cao độ ở cuối câu."],
            ["TRIP_002", "Repetition (R)", "Năm giờ chiều? Sao họp muộn thế?", "Tăng vọt F0 ở đầu câu (“Năm giờ chiều”), nhấn mạnh thông tin."],
            ["TRIP_003", "Question (Q)", "Mô hình huấn luyện đã chạy xong hết chưa bạn?", "Nâng cao độ rõ rệt ở hai âm tiết cuối (“chưa bạn”)."],
            ["TRIP_003", "Confirmation (C)", "Mô hình huấn luyện đã chạy xong hết rồi bạn.", "Đường bao F0 đi ngang hoặc giảm nhẹ ở cuối câu."],
            ["TRIP_003", "Repetition (R)", "Chạy xong hết rồi? Nhanh thế á?", "Kéo dài trường độ âm tiết trọng tâm, đẩy cao F0 đầu câu."],
        ],
        col_widths=[2.1, 2.7, 6.2, 5.0],
        font_size=10
    )

    add_body(
        doc,
        "Do hạn chế về điều kiện thu âm phòng thu người thật, toàn bộ 27 bộ ba câu (81 câu ngữ cảnh) được tạo lập bằng công nghệ tổng hợp giọng đọc chất lượng cao của ElevenLabs trên hai giọng đọc khác giới tính là giọng nam (el_nam, 81 tệp) và giọng nữ (el_nu, 81 tệp), tạo thành kho dữ liệu cân bằng gồm 162 bản ghi âm MP3 gốc (54 tệp cho mỗi hành vi hội thoại). Việc ghi nhận rõ bản chất dữ liệu là âm thanh tổng hợp ElevenLabs giúp bảo đảm tính trung thực khoa học khi diễn giải kết quả huấn luyện và đánh giá."
    )
    add_body(
        doc,
        "Sau khi thu thập, toàn bộ 162 tệp âm thanh đi qua hai bước xử lý tự động. Trước hết, kịch bản preprocess_audio.py chuẩn hóa toàn bộ tín hiệu về tần số lấy mẫu 22.050 Hz, đơn kênh (Mono), định dạng PCM 16-bit, chuẩn hóa biên độ và cắt khoảng lặng dư thừa hai đầu, lưu tại thư mục data/wavs_clean/ với tổng thời lượng khoảng 7,87 phút (trung bình 2,91 giây/câu) và lập chỉ mục trong tệp data/dataset_manifest.csv thông qua kịch bản create_data_manifest.py. Tiếp theo, nhóm thực hiện kiểm tra nội dung phát âm nội bộ và chạy kịch bản align_vietnamese_ctc.py sử dụng mô hình Wav2Vec2 tiếng Việt (nguyenvulebinh/wav2vec2-base-vietnamese-250h) kết hợp giải mã CTC [8], [10] để gióng hàng cưỡng bức toàn bộ 162 câu thành 162 tệp Praat .TextGrid trong thư mục data/textgrids/ với tổng cộng 7.203 phân đoạn âm vị."
    )

    add_h2(doc, "2.3. Chiến lược phân chia theo cấp độ Triplet và tăng cường dữ liệu")
    add_body(
        doc,
        "Để loại bỏ nguy cơ rò rỉ dữ liệu (data leakage) khi huấn luyện trên tập dữ liệu cỡ nhỏ, kịch bản create_data_manifest.py áp dụng chiến lược phân chia nghiêm ngặt theo cấp độ Triplet trước khi thực hiện tăng cường dữ liệu. Toàn bộ 6 tệp âm thanh (3 hành vi × 2 người nói) mang cùng một mã triplet_id bắt buộc nằm trọn trong một phân tập duy nhất. Tổng số 27 Triplet được phân bổ thành 19 Triplet cho tập huấn luyện Train (114 WAV gốc), 4 Triplet cho tập thẩm định Validation (24 WAV gốc) và 4 Triplet cho tập kiểm thử độc lập Held-out Test (24 WAV gốc)."
    )
    add_body(
        doc,
        "Trên cơ sở ranh giới cố định đó, kỹ thuật tăng cường dữ liệu âm thanh (kế thừa định hướng mở rộng vùng prosody của bài báo [2]) chỉ được áp dụng duy nhất lên 114 mẫu gốc của tập Train. Cụ thể, mã nguồn thực hiện 12 phép biến đổi có kiểm soát gồm 6 mức dịch chuyển cao độ (pitch shifting) và 6 mức thay đổi tốc độ nói (tempo scaling), kết hợp với 1 bản gốc tạo thành 13 phiên bản cho mỗi tệp huấn luyện. Nhờ vậy, tập Train mở rộng từ 114 mẫu gốc lên 1.482 mẫu tensor (gồm 114 mẫu gốc và 1.368 mẫu tăng cường), trong khi tập Validation (24 mẫu) và tập Held-out Test (24 mẫu) được giữ nguyên bản gốc sạch 100%, tạo thành tổng cộng 1.530 mẫu trong tệp data/processed/prosody_dataset.pt."
    )

    add_h2(doc, "2.4. Trích xuất đặc trưng F0/Duration và lượng tử hóa 15 cụm rời rạc")
    add_body(
        doc,
        "Từ cặp tệp WAV sạch trong data/wavs_clean/ và tệp ranh giới âm vị trong data/textgrids/, hệ thống sử dụng thuật toán pYIN [7] để ước lượng đường cong F0 theo từng khung thời gian. Đối với mỗi phân đoạn âm vị hợp lệ, giá trị F0 đại diện được tính bằng trung bình cộng (np.mean) của các khung hữu thanh nằm trong khoảng gióng hàng [xmin, xmax], còn trường độ âm vị được tính trực tiếp từ độ dài khoảng thời gian phân đoạn. Các khoảng nghỉ (pau) hoặc phân đoạn vô thanh được đánh dấu riêng bằng nhãn 0 để loại trừ khỏi hàm mất mát thông qua mặt nạ valid_mask."
    )
    add_body(
        doc,
        "Kế thừa đúng quy trình của bài báo tham khảo Samsung AI [2], chuỗi giá trị F0 cấp âm vị của từng người nói (el_nam và el_nu) được chuẩn hóa bằng phương pháp Z-score theo thống kê trung bình và độ lệch chuẩn riêng của từng speaker (lưu trong trường speaker_stats của prosody_dataset.pt) nhằm triệt tiêu khác biệt âm vực giới tính. Sau khi chuẩn hóa, toàn bộ giá trị F0 hữu thanh được phân cụm bằng thuật toán K-Means thành 15 nhãn rời rạc (1..15) dùng chung cho mọi người nói (tâm cụm lưu tại f0_centers). Đối với trường độ âm vị, hệ thống áp dụng chiến lược phân cụm cân bằng (balanced clustering) thành 15 nhãn rời rạc (1..15) theo phân vị thống kê (per_phoneme_dur_thresholds và global_dur_thresholds), đảm bảo phân bố mẫu đồng đều giữa các lớp nhãn trước khi đưa vào huấn luyện."
    )

    add_h2(doc, "2.5. Kiến trúc thực tế của mạng ConversationalProsodyPredictor")
    add_body(
        doc,
        "Mạng học sâu ConversationalProsodyPredictor được cài đặt trong tệp prosody_predictor.py bằng thư viện PyTorch với kích thước trọng số gọn nhẹ (9,5 MB tại checkpoints/prosody_predictor_best.pt), cho phép huấn luyện và suy luận nhanh trên CPU. Khác với các kiến trúc dùng Transformer nặng, mạng được thiết kế chuyên biệt cho tiếng Việt gồm ba khối cấu trúc chính hoạt động nối tiếp nhau."
    )
    add_body(
        doc,
        "Khối thứ nhất là bộ mã hóa ngữ âm PhonemeTextEncoder có tích hợp đặc trưng thanh điệu tiếng Việt. Chuỗi đầu vào gồm 65 token âm vị (từ điển ph2id tạo bởi vietnamese_g2p.py) được ánh xạ qua tầng Phoneme Embedding (128 chiều), kết hợp với tầng Tone Embedding (32 chiều cho 7 lớp gồm 6 thanh điệu tiếng Việt và ký hiệu pause/pad). Hai vector này được ghép nối (160 chiều) và đưa qua khối tích chập một chiều Conv1D (kernel_size = 3, padding = 1, 256 kênh đầu ra) kèm hàm kích hoạt ReLU, chuẩn hóa lô BatchNorm1d và Dropout (0,15) để trích xuất đặc trưng ngữ âm cục bộ. Đầu ra của khối tích chập tiếp tục đi qua một lớp mạng hồi tiếp hai chiều BiLSTM (hidden_size = 128 mỗi chiều, đầu ra 256 chiều) để tổng hợp thông tin ngữ cảnh toàn chuỗi âm vị."
    )
    add_body(
        doc,
        "Khối thứ hai là tầng điều kiện hóa hội thoại và người nói, gồm hai tầng nhúng độc lập là Dialogue Act Embedding (3 lớp: question, confirmation, repetition) và Speaker Embedding (64 chiều cho hai người nói el_nam và el_nu). Hai vector điều kiện này được mở rộng dọc theo độ dài chuỗi và ghép nối với biểu diễn ngữ âm từ PhonemeTextEncoder. Đáng chú ý, ở tầng giao diện Web và API, hệ thống thực hiện ánh xạ trực tiếp 9 giọng đọc theo giới tính (các giọng nam ánh xạ về el_nam, các giọng nữ ánh xạ về el_nu) để truyền đúng mã speaker_id vào hàm predict_neural_prosody() khi suy luận."
    )
    add_body(
        doc,
        "Khối thứ ba gồm hai nhánh dự đoán độc lập dành riêng cho cao độ F0 và trường độ Duration. Mỗi nhánh sử dụng một mạng BiLSTM hai tầng hai chiều (2-layer BiLSTM, hidden_size = 128 mỗi chiều) nối tiếp với một tầng chiếu tuyến tính (Linear Head) xuất ra đúng 14 giá trị logits tương ứng với 14 ngưỡng thứ tự phân tách 15 cụm nhãn (1..15). Trong quá trình huấn luyện, hàm mất mát được sử dụng là OrdinalRegressionLoss: áp dụng hàm Sigmoid kết hợp Binary Cross-Entropy with Logits trên 14 ngưỡng thứ tự cho cả hai nhánh F0 và Duration, có nhân với mặt nạ valid_mask để loại bỏ hoàn toàn các vị trí pause và padding. Bảng 2.3 tóm tắt đầy đủ thông số kiến trúc thực tế của mô hình."
    )

    add_grid_table(
        doc,
        "Bảng 2.3. Thông số kiến trúc và cấu hình huấn luyện mạng ConversationalProsodyPredictor",
        ["Thành phần / Tham số", "Cấu hình thực tế trong prosody_predictor.py", "Vai trò kỹ thuật"],
        [
            ["Từ điển âm vị & Thanh điệu", "65 token âm vị (128-dim) + 7 lớp thanh điệu (32-dim)", "Biểu diễn đầy đủ âm vị và 6 thanh điệu tiếng Việt kèm pause."],
            ["PhonemeTextEncoder", "Conv1D (k=3, 256 ch) + ReLU + BatchNorm1d + Dropout(0,15) + 1-layer BiLSTM", "Trích xuất ngữ cảnh ngữ âm cục bộ và cấu trúc chuỗi hai chiều (256-dim)."],
            ["Điều kiện hóa", "Dialogue Act Embedding (3 lớp) + Speaker Embedding (64-dim)", "Phân tách ngữ điệu theo hành vi Q/C/R và giới tính người nói (el_nam/el_nu)."],
            ["Hai nhánh dự đoán", "Nhánh F0: 2-layer BiLSTM + Linear(14); Nhánh Duration: 2-layer BiLSTM + Linear(14)", "Dự đoán độc lập 14 ngưỡng thứ tự cho 15 nhãn F0 và 15 nhãn Duration."],
            ["Hàm mất mát", "OrdinalRegressionLoss (BCE with Logits trên 14 ngưỡng + valid_mask)", "Bảo toàn quan hệ thứ tự tự nhiên giữa 15 cụm và bỏ qua pause/padding [2]."],
            ["Huấn luyện & Checkpoint", "25 epochs trên CPU; lưu best checkpoint theo Validation Loss thấp nhất", "Trọng số 9,5 MB lưu tại checkpoints/prosody_predictor_best.pt."],
        ],
        col_widths=[3.8, 6.2, 6.0],
        font_size=10
    )

    add_h2(doc, "2.6. Động cơ giọng nền, bộ luật Praat TD-PSOLA và gợi ý hành vi tự động")
    add_body(
        doc,
        "Để đảm bảo độ tự nhiên và tính chuẩn xác về phương ngữ tiếng Việt, hệ thống tích hợp 9 giọng đọc nền từ ba động cơ TTS (Bảng 2.4), trong đó ưu tiên mặc định 6 giọng chuẩn miền Bắc chạy cục bộ từ VieNeu-TTS v3 Turbo (vieneu 3.8.7) nhằm khắc phục hạn chế thiên hướng miền Nam và phụ thuộc mạng của Edge-TTS hay gTTS."
    )

    add_grid_table(
        doc,
        "Bảng 2.4. Danh sách 9 giọng đọc tiếng Việt tích hợp trong động cơ TTS nền",
        ["Động cơ TTS nền", "Số lượng giọng", "Đặc điểm vùng miền và ánh xạ Speaker ID", "Cơ chế vận hành"],
        [
            ["VieNeu-TTS v3 Turbo (vieneu 3.8.7)", "6 giọng", "Chuẩn Bắc: 4 giọng nam (Hải Đăng, Phạm Tuyên, Quốc Tuấn, Minh Đức → el_nam); 2 giọng nữ (Ngọc Huyền, Trúc Ly → el_nu).", "Chạy cục bộ (offline), ưu tiên mặc định, độ tự nhiên cao."],
            ["Microsoft Edge-TTS", "2 giọng", "Miền Nam: Nam Minh (→ el_nam) và Hoài My (→ el_nu).", "Dịch vụ trực tuyến, phục vụ đối chiếu đa phương ngữ."],
            ["Google TTS (gTTS)", "1 giọng", "Giọng nữ phổ thông tiếng Việt (→ el_nu).", "Dịch vụ trực tuyến, dùng làm phương án đối chứng cơ sở."],
        ],
        col_widths=[4.0, 2.0, 6.2, 3.8],
        font_size=10
    )

    add_body(
        doc,
        "Trên nền dạng sóng trung tính ở tần số 22.050 Hz, hệ thống triển khai song song hai cơ chế điều biến Praat TD-PSOLA một lượt (thông qua praat-parselmouth 0.4.7) [6], [9]. Cơ chế thứ nhất là chế độ rule_based (hàm apply_prosody_transformation() trong app_demo.py), sử dụng các luật điều chỉnh tường minh cho ba hành vi (Bảng 2.5) kết hợp hàm chuyển tiếp mượt cosine easing và dò ranh giới cực tiểu năng lượng RMS. Cơ chế thứ hai là chế độ predictor_driven (hàm apply_predictor_driven_td_psola() trong app_demo.py), bám sát tư tưởng của Ellinas và cộng sự [2]: hệ thống gọi ProsodyPredictor dự đoán chuỗi nhãn 15 cụm F0 và Duration cho cả ba hành vi trên cùng câu đầu vào, ánh xạ nhãn F0 về tâm cụm Z-score (f0_centers), tách phần dư ngữ cảnh delta_z_i = z_i(act) − mean_act(z_i) để duy trì tương đối đường nét thanh điệu tự thân của giọng nền, sau đó quy đổi sang bán cung bằng độ lệch chuẩn sigma_log của người nói (el_nam/el_nu, giới hạn an toàn [−4,5; +4,5] bán cung) và ánh xạ phần dư cụm Duration theo hệ số heuristic 0,035 (giới hạn [0,84; 1,20]) nội suy đều theo chiều dài dạng sóng rồi đưa trực tiếp vào PitchTier và DurationTier của Praat TD-PSOLA. Hiện tại, chế độ predictor_driven được kích hoạt rõ ràng qua tham số prosody_mode của API và kịch bản thực nghiệm (kèm trường phản hồi effective_prosody_mode phòng trường hợp fallback), còn giao diện Web SPA giữ mặc định rule_based để tối ưu độ tương phản thính giác."
    )

    add_grid_table(
        doc,
        "Bảng 2.5. Cấu hình luật điều biến ngữ điệu Praat TD-PSOLA cho 3 hành vi lời nói",
        ["Hành vi lời nói", "Luật điều chỉnh F0 đầu câu", "Luật điều chỉnh F0 cuối câu", "Luật trường độ, ngắt nghỉ & Đặc trưng kỹ thuật"],
        [
            ["Trung tính (Neutral)", "Giữ nguyên (0,0 st)", "Giữ nguyên (0,0 st)", "Tốc độ 1,00×; dùng làm mốc đối chiếu gốc (baseline)."],
            ["Câu hỏi (Question)", "Duy trì ổn định quanh mức gốc", "Tăng mượt cao độ khoảng +2,6 st ở phần đuôi câu", "Dò ranh giới âm tiết cuối bằng RMS, dùng cosine easing và kéo giãn nhẹ phần cuối."],
            ["Xác nhận (Confirmation)", "Ổn định quanh mức gốc", "Hạ dốc cao độ khoảng −2,0 st ở phần đuôi câu", "Nén nhẹ trường độ cuối câu để tạo sắc thái khẳng định dứt khoát."],
            ["Nhắc lại (Repetition)", "Tăng mạnh cao độ đầu câu khoảng +2,6 st", "Nâng nhẹ phần sau khoảng +1,0 st", "Chèn khoảng nghỉ vi mô (micro-pause) tại ranh giới RMS giúp tách bạch từ khóa."],
        ],
        col_widths=[3.2, 3.4, 3.8, 5.6],
        font_size=10
    )

    add_body(
        doc,
        "Ngoài ra, nhằm hỗ trợ người dùng thử nghiệm nhanh trên giao diện Web khi chọn chế độ tự động (auto), hàm auto_detect_dialogue_act() cung cấp cơ chế gợi ý hành vi lời nói dựa trên bộ luật xử lý ngôn ngữ tự nhiên (rule-based NLP). Bộ luật này kiểm tra dấu hỏi cuối câu, các từ khóa nghi vấn (như à, hả, nhỉ, chưa, gì, ai), các từ khóa xác nhận (như rồi, đấy, nhé, đúng rồi) và các mẫu lặp/hỏi vặn (như á?, cơ à, sao cơ). Nhóm xác định rõ đây là bộ luật gợi ý nhanh cho từng câu đơn lẻ trong bản demo, chưa phải mô hình phân loại ngữ cảnh hội thoại đa lượt từ lịch sử hội thoại."
    )

    # ==========================================================================
    # CHUONG III: PHAN TICH, THIET KE HE THONG VA THU NGHIEM
    # ==========================================================================
    add_chapter_heading(doc, "CHƯƠNG III. PHÂN TÍCH, THIẾT KẾ HỆ THỐNG VÀ THỬ NGHIỆM", page_break=True)

    add_h2(doc, "3.1. Xác định tác nhân và đặc tả yêu cầu người dùng (User Stories)")
    add_body(
        doc,
        "Trên cơ sở kiến trúc giải pháp lai Neural-DSP đã xác định ở Chương II, quá trình phân tích thiết kế hệ thống bắt đầu bằng việc định danh bốn nhóm tác nhân (Actors) tương tác với VN-ConvTTS (Bảng 3.1) và đặc tả 9 yêu cầu người dùng theo cấu trúc User Story chuẩn “As a <actor>, I want to <action>, so that <constraints>” (Bảng 3.2). Song song với yêu cầu chức năng, hệ thống đáp ứng bốn yêu cầu phi chức năng: hiệu năng xử lý DSP đạt thời gian thực (RTF < 1) có bộ đệm tái sử dụng giọng nền; tính toàn vẹn khoa học với phân chia dữ liệu theo cấp độ Triplet không rò rỉ; tính sẵn sàng cao nhờ động cơ VieNeu-TTS cục bộ; và kiến trúc tách biệt Frontend – Backend qua REST API chuẩn CORS."
    )

    add_grid_table(
        doc,
        "Bảng 3.1. Danh sách các tác nhân (Actors) tương tác với hệ thống",
        ["Mã tác nhân", "Tên tác nhân", "Vai trò và phạm vi tương tác"],
        [
            ["ACT-01", "Người dùng cuối (End User)", "Sử dụng giao diện Web nhập văn bản tiếng Việt, chọn 9 giọng đọc, chọn hành vi (hoặc chế độ gợi ý auto), nghe phát lại WAV, xem F0 và nhãn dự đoán ProsodyPredictor."],
            ["ACT-02", "Người đánh giá (Evaluator)", "Tham gia khảo sát nghe mù (15 mẫu ẩn nhãn), phân loại hành vi lời nói và chấm điểm MOS độ tự nhiên, độ rõ ý định."],
            ["ACT-03", "Nhà nghiên cứu (Researcher)", "Vận hành pipeline tiền xử lý, gióng hàng CTC, huấn luyện ProsodyPredictor, chạy kiểm thử smoke test và đánh giá khách quan."],
            ["ACT-04", "Hệ thống TTS nền (External)", "Cung cấp dạng sóng giọng đọc tiếng Việt trung tính ban đầu (VieNeu-TTS v3 Turbo, Edge-TTS, gTTS)."],
        ],
        col_widths=[2.4, 4.2, 9.4],
        font_size=10.5
    )

    add_grid_table(
        doc,
        "Bảng 3.2. Danh sách 9 User Stories theo cấu trúc chuẩn",
        ["Mã US", "Tác nhân", "Nội dung User Story (As a ... I want to ... so that ...)"],
        [
            ["US-01", "End User", "As an End User, I want to input Vietnamese text and select a dialogue act (or auto rule-based suggestion), so that the system synthesizes speech with the appropriate conversational intonation within real-time latency."],
            ["US-02", "End User", "As an End User, I want to choose among 9 Northern and Southern Vietnamese voices (including VieNeu-TTS v3 Turbo), so that the output matches my regional preference and maps the right speaker gender to the predictor."],
            ["US-03", "End User", "As an End User, I want to compare Neutral, Question, Confirmation, and Repetition side-by-side via /api/v1/tts-triplet, so that I can directly hear and verify the prosodic contrast without regenerating the base audio repeatedly."],
            ["US-04", "End User", "As an End User, I want to view the extracted pYIN F0 contour and the 15-cluster ProsodyPredictor labels, so that I can visually inspect both the acoustic output and neural prosody predictions."],
            ["US-05", "Evaluator", "As an Evaluator, I want to listen to anonymized audio samples (SAMPLE_01 to SAMPLE_15) without seeing true labels, so that my classification and MOS ratings remain unbiased."],
            ["US-06", "Evaluator", "As an Evaluator, I want to submit my ratings in a standardized CSV sheet, so that evaluate.py automatically computes confusion matrices and mean MOS scores."],
            ["US-07", "Researcher", "As a Researcher, I want to preprocess raw audio and run Wav2Vec2-CTC forced alignment (align_vietnamese_ctc.py) into data/textgrids/, so that phoneme boundaries are extracted consistently."],
            ["US-08", "Researcher", "As a Researcher, I want to split the dataset strictly at the Triplet level and apply 13× pitch/tempo augmentation only to Train, so that Validation and Held-out Test metrics are free from data leakage."],
            ["US-09", "Researcher", "As a Researcher, I want to run objective evaluation (F0 RMSE, Contour RMSE, GPE, VDE, RTF) and automated smoke tests, so that I can verify system integrity and quantify DSP behavior."],
        ],
        col_widths=[1.8, 2.4, 11.8],
        font_size=10
    )

    add_h2(doc, "3.2. Biểu đồ Use Case và đặc tả chi tiết các ca sử dụng")
    add_body(
        doc,
        "Phạm vi chức năng của hệ thống được khái quát hóa thành 7 ca sử dụng (UC-01 đến UC-07) trong Biểu đồ Use Case tổng thể (Hình 3.1). Trong đó, UC-07 (Sinh giọng nền và Điều biến Praat TD-PSOLA) đóng vai trò thành phần xử lý dùng chung (<<include>>) cho cả tổng hợp đơn lẻ (UC-01) và so sánh bộ ba ngữ cảnh (UC-02), còn UC-03 mở rộng (<<extend>>) từ UC-01 để hiển thị phân tích trực quan đường cong F0 và nhãn ngữ điệu."
    )

    add_figure(doc, FIG_DIR / "diag1_usecase.png", "Hình 3.1. Biểu đồ Use Case tổng thể của hệ thống VN-ConvTTS", width_cm=15.5)

    add_grid_table(
        doc,
        "Bảng 3.3. Đặc tả ca sử dụng UC-01: Tổng hợp tiếng nói theo ngữ cảnh",
        ["Thuộc tính", "Nội dung đặc tả chi tiết"],
        [
            ["Mã và Tên Use Case", "UC-01: Tổng hợp tiếng nói theo ngữ cảnh (Auto / Neutral / Question / Confirmation / Repetition)."],
            ["Tác nhân chính", "Người dùng cuối (End User). Tác nhân hỗ trợ: Hệ thống TTS nền."],
            ["Tiền điều kiện", "Máy chủ FastAPI hoạt động bình thường (/health trả HTTP 200); checkpoint prosody_predictor_best.pt đã được nạp."],
            ["Luồng sự kiện chính", "1. Người dùng nhập câu tiếng Việt, chọn hành vi lời nói (hoặc auto) và giọng đọc (speaker_id 0..8) trên giao diện Web.\n2. Trình duyệt gửi yêu cầu POST /api/v1/tts tới máy chủ FastAPI.\n3. Hệ thống kiểm tra _BASE_TTS_CACHE; nếu chưa có thì gọi fetch_base_tts_audio() sinh bản WAV nền trung tính.\n4. Hàm apply_prosody_transformation() áp dụng luật điều biến Praat TD-PSOLA 1 lượt để tạo waveform đầu ra và trích xuất đường cong F0 bằng pYIN.\n5. Hàm predict_neural_prosody() ánh xạ giới tính giọng đọc (el_nam/el_nu) và dự đoán chuỗi nhãn 15 cụm F0/Duration.\n6. Máy chủ lưu tệp WAV, mã hóa Base64 và trả về JSON đầy đủ cho trình duyệt phát lại."],
            ["Luồng ngoại lệ", "Văn bản rỗng hoặc tham số vượt ngưỡng hợp lệ trả mã lỗi HTTP 422. Nếu dịch vụ TTS trực tuyến gián đoạn, trả HTTP 502 kèm thông báo để người dùng chuyển sang giọng cục bộ VieNeu-TTS."],
            ["Hậu điều kiện", "Người dùng nghe được âm thanh đã điều biến ngữ điệu, quan sát đường cong F0 và chuỗi nhãn dự đoán."],
        ],
        col_widths=[4.0, 12.0],
        font_size=10.5
    )

    add_grid_table(
        doc,
        "Bảng 3.4. Đặc tả ca sử dụng UC-02: So sánh đối chiếu bộ ba ngữ cảnh (Triplet)",
        ["Thuộc tính", "Nội dung đặc tả chi tiết"],
        [
            ["Mã và Tên Use Case", "UC-02: So sánh đối chiếu bộ ba ngữ cảnh (Triplet)."],
            ["Tác nhân chính", "Người dùng cuối (End User)."],
            ["Luồng sự kiện chính", "1. Người dùng chọn chế độ so sánh trên cùng một câu văn bản và một giọng đọc.\n2. Giao diện gửi yêu cầu POST /api/v1/tts-triplet tới Backend.\n3. Máy chủ gọi fetch_base_tts_audio() đúng 1 lần duy nhất tạo bản nền trung tính.\n4. Áp dụng apply_prosody_transformation() cho 4 chế độ (neutral, question, confirmation, repetition), trích xuất F0 pYIN, tính delta_head_hz và delta_tail_hz so với bản trung tính, đồng thời gọi predict_neural_prosody() cho 3 hành vi Q/C/R.\n5. Trả về đồng thời 4 luồng âm thanh Base64 và 4 đường cong F0 để hiển thị chồng lớp."],
            ["Ràng buộc hiệu năng", "Chỉ tổng hợp giọng nền 1 lần duy nhất cho cả 4 biến thể, giảm đáng kể độ trễ phản hồi."],
        ],
        col_widths=[4.0, 12.0],
        font_size=10.5
    )

    add_grid_table(
        doc,
        "Bảng 3.5. Đặc tả ca sử dụng UC-03, UC-04 và UC-06 của hệ thống",
        ["Mã Use Case", "Tác nhân chính", "Luồng xử lý tóm tắt và Đầu ra kỳ vọng"],
        [
            ["UC-03: Phân tích trực quan F0", "End User / Evaluator", "Trích xuất chuỗi F0 (Hz) bằng pYIN [7], tính độ lệch đầu câu (0–40%) và cuối câu (70–100%), kết hợp hiển thị chuỗi 15 cụm từ ProsodyPredictor trên giao diện Web."],
            ["UC-04: Nghe đánh giá mù", "Evaluator", "Nghe 15 tệp âm thanh ẩn nhãn (SAMPLE_01 đến SAMPLE_15) trong evaluation/blind_survey/, điền nhãn phán đoán và điểm MOS vào CSV để evaluate.py tính ma trận nhầm lẫn."],
            ["UC-06: Huấn luyện & Đánh giá khách quan", "Researcher", "Chạy prosody_predictor.py huấn luyện trên prosody_dataset.pt, chạy smoke_test.py kiểm tra toàn vẹn, và chạy evaluate.py cho triplet_acoustics cùng reference_compare (24/24 cặp Test)."],
        ],
        col_widths=[3.6, 3.0, 9.4],
        font_size=10.5
    )

    add_h2(doc, "3.3. Thiết kế dữ liệu, kiến trúc phần mềm 3 tầng và biểu đồ tương tác")
    add_body(
        doc,
        "Sơ đồ thực thể và luồng dữ liệu (Hình 3.2) phản ánh chính xác sáu thực thể dữ liệu cốt lõi trong mã nguồn thực tế: AUDIO_CORPUS_MANIFEST (162 WAV ElevenLabs trong data/wavs_clean/), TEXTGRID_ALIGNMENT (162 tệp trong data/textgrids/ tạo bởi align_vietnamese_ctc.py với F0 trung bình pYIN), PROSODY_DATASET_PT (1.530 mẫu tensor phân cụm 15 nhãn K-Means và Balanced Clustering), MODEL_CHECKPOINT (prosody_predictor_best.pt, OrdinalRegressionLoss, val_loss = 0,6566), TTS_API_SESSION (/api/v1/tts*) và EVALUATION_SURVEY (15 mẫu khảo sát mù kèm đối chiếu liên người nói trên 24 cặp Test)."
    )

    add_figure(doc, FIG_DIR / "diag2_entities_data.png", "Hình 3.2. Sơ đồ thực thể và luồng dữ liệu của hệ thống", width_cm=15.5)

    add_body(
        doc,
        "Kiến trúc phần mềm ba tầng (Hình 3.3) phân tách rõ Tầng Trình diễn (Web SPA và Gradio), Tầng Ứng dụng API (FastAPI với các điểm cuối /health, /api/v1/classify-sentence, /api/v1/tts, /api/v1/tts-triplet, /api/v1/audio/{filename}, bộ đệm _BASE_TTS_CACHE và hàm gợi ý rule-based auto_detect_dialogue_act()) và Tầng Xử lý lõi Neural-DSP. Trong Tầng 3, ở chế độ rule_based, ProsodyPredictor vận hành song song để phân tích và hiển thị nhãn 15 cụm; còn ở chế độ predictor_driven, chuỗi nhãn F0 và Duration do ProsodyPredictor dự đoán được ánh xạ trực tiếp vào PitchTier và DurationTier trước khi Praat TD-PSOLA tổng hợp dạng sóng đầu ra."
    )

    add_figure(doc, FIG_DIR / "diag3_architecture_3tier.png", "Hình 3.3. Kiến trúc hệ thống 3 tầng và luồng xử lý lai Neural-DSP", width_cm=15.5)

    add_body(
        doc,
        "Biểu đồ tuần tự cho ca sử dụng UC-01 (Hình 3.4) minh họa thứ tự xử lý trong api_server.py: nhận POST /api/v1/tts (kèm tham số prosody_mode), kiểm tra nhánh alt [_BASE_TTS_CACHE] để lấy hoặc sinh bản nền trung tính qua fetch_base_tts_audio(), gọi Praat TD-PSOLA theo chế độ đã chọn (apply_prosody_transformation() cho rule_based hoặc apply_predictor_driven_td_psola() cho predictor_driven sử dụng chuỗi 15 cụm từ ProsodyPredictor), trích F0 pYIN, mã hóa Base64 WAV và trả phản hồi JSON kèm trường effective_prosody_mode."
    )

    add_figure(doc, FIG_DIR / "diag4_sequence_tts.png", "Hình 3.4. Biểu đồ tuần tự (Sequence Diagram) cho luồng tổng hợp tiếng nói (UC-01)", width_cm=15.5)

    add_body(
        doc,
        "Biểu đồ hoạt động của quy trình dữ liệu và huấn luyện ngoại tuyến (Hình 3.5) thể hiện trình tự năm bước từ tiền xử lý (preprocess_audio.py), gióng hàng CTC (align_vietnamese_ctc.py vào data/textgrids/), trích xuất F0 trung bình pYIN và phân cụm 15 nhãn, chia tập theo cấp độ Triplet 19/4/4, phân nhánh tăng cường 12 phép (6 pitch shift + 6 tempo scaling) riêng cho nhánh Train, đến huấn luyện ProsodyPredictor bằng OrdinalRegressionLoss."
    )

    add_figure(doc, FIG_DIR / "diag5_activity_pipeline.png", "Hình 3.5. Biểu đồ hoạt động (Activity Diagram) quy trình tiền xử lý và huấn luyện không rò rỉ", width_cm=14.8)

    add_h2(doc, "3.4. Thiết kế giao diện API, cấu trúc mã nguồn và phân bố tập dữ liệu")
    add_body(
        doc,
        "Máy chủ FastAPI (api_server.py) triển khai năm điểm cuối RESTful API chính thức phục vụ giao diện Web Frontend (Bảng 3.6). Toàn bộ mã nguồn dự án được tổ chức thành các mô-đun độc lập tương ứng với từng tầng kiến trúc (Bảng 3.7), và phân bố cụ thể 27 mã Triplet trên ba phân tập được trình bày trong Bảng 3.8."
    )

    add_grid_table(
        doc,
        "Bảng 3.6. Danh sách các điểm cuối (API Endpoints) của Backend FastAPI",
        ["Phương thức & Đường dẫn", "Tham số đầu vào", "Dữ liệu trả về và Chức năng"],
        [
            ["GET /health", "Không có", "Trả về trạng thái máy chủ (status: ok), trạng thái nạp ProsodyPredictor và danh sách available_voices (9 giọng)."],
            ["POST /api/v1/classify-sentence", "text", "Gọi bộ luật NLP auto_detect_dialogue_act() gợi ý hành vi câu (question/confirmation/repetition/neutral) kèm giải thích."],
            ["POST /api/v1/tts", "text, sentence_type, speaker_id (0..8), prosody_mode (rule_based / predictor_driven), speed, pitch_shift, pitch_range, return_base64", "Tổng hợp 1 biến thể bằng Base TTS + Praat TD-PSOLA theo chế độ chọn, trả WAV Base64, effective_prosody_mode, f0_contour, acoustic_metrics, RTF và neural_prosody_prediction."],
            ["POST /api/v1/tts-triplet", "text, speaker_id (0..8), prosody_mode (rule_based / predictor_driven), speed, pitch_range, return_base64", "Tổng hợp đồng thời 4 chế độ (neutral, question, confirmation, repetition) từ 1 bản nền, tính delta_head_hz và delta_tail_hz."],
            ["GET /api/v1/audio/{filename}", "filename (path param)", "Trả về tệp WAV trực tiếp (FileResponse) từ thư mục demo_outputs/ phục vụ phát lại hoặc tải xuống."],
        ],
        col_widths=[4.4, 4.4, 7.2],
        font_size=10
    )

    add_grid_table(
        doc,
        "Bảng 3.7. Cấu trúc tổ chức mã nguồn và vai trò từng mô-đun trong dự án",
        ["Tệp / Thư mục mã nguồn", "Tầng kiến trúc", "Chức năng chính trong hệ thống"],
        [
            ["frontend/index.html, app.js, style.css", "Tầng 1 – Trình diễn", "Giao diện Web SPA gọi /health và /api/v1/*, phát WAV và vẽ biểu đồ F0."],
            ["app_demo.py", "Tầng 1 & Tầng 3", "Demo Gradio, lõi 9 giọng TTS, Praat TD-PSOLA 1 lượt, pYIN, auto_detect_dialogue_act() và ánh xạ speaker ID."],
            ["api_server.py", "Tầng 2 – API", "Máy chủ FastAPI cung cấp 5 endpoint chính thức, CORS và _BASE_TTS_CACHE."],
            ["preprocess_audio.py, create_data_manifest.py", "Pipeline dữ liệu", "Chuẩn hóa 162 WAV 22.05 kHz vào data/wavs_clean/ và chia tập theo Triplet."],
            ["align_vietnamese_ctc.py, vietnamese_g2p.py", "Gióng hàng & G2P", "Chuyển đổi văn bản sang 65 âm vị + 6 thanh điệu; gióng hàng Wav2Vec2-CTC vào data/textgrids/."],
            ["prosody_predictor.py", "Học sâu", "Định nghĩa ConversationalProsodyPredictor, OrdinalRegressionLoss và huấn luyện checkpoint."],
            ["evaluate.py, prepare_blind_survey.py, smoke_test.py", "Đánh giá & Kiểm thử", "Đánh giá khách quan, chuẩn bị 15 mẫu khảo sát mù và kiểm thử tự động toàn vẹn hệ thống."],
        ],
        col_widths=[4.8, 3.2, 8.0],
        font_size=10
    )

    add_grid_table(
        doc,
        "Bảng 3.8. Phân bố tập dữ liệu Train / Validation / Test theo cấp độ Triplet",
        ["Phân tập", "Số Triplet", "Danh sách mã Triplet", "Số WAV gốc", "Số mẫu sau xử lý"],
        [
            ["Train", "19", "TRIP_001, 004, 006–008, 010–013, 016–024, 027", "114", "1.482 (114 gốc + 1.368 tăng cường)"],
            ["Validation", "4", "TRIP_003, TRIP_005, TRIP_015, TRIP_026", "24", "24 (không tăng cường)"],
            ["Test (Held-out)", "4", "TRIP_002, TRIP_009, TRIP_014, TRIP_025", "24", "24 (không tăng cường)"],
            ["Tổng cộng", "27", "27 bộ ba × 3 hành vi × 2 người nói (ElevenLabs)", "162", "1.530 mẫu tensor"],
        ],
        col_widths=[2.8, 2.0, 5.8, 2.2, 3.2],
        font_size=10
    )

    add_h2(doc, "3.5. Kết quả kiểm thử chức năng và kiểm thử tự động (Smoke Test)")
    add_body(
        doc,
        "Nhằm kiểm chứng tính toàn vẹn giữa dữ liệu, trọng số mô hình, cơ chế ánh xạ giới tính giọng đọc và schema của các điểm cuối FastAPI, nhóm xây dựng kịch bản kiểm thử tự động smoke_test.py kết hợp các ca kiểm thử chức năng thủ công trên giao diện Web. Kết quả thực thi tổng hợp trong Bảng 3.9 xác nhận toàn bộ 7 ca kiểm thử đều đạt yêu cầu."
    )

    add_grid_table(
        doc,
        "Bảng 3.9. Kết quả kiểm thử tự động (Smoke Test) và kiểm thử thủ công hệ thống",
        ["Mã TC", "Loại & Nội dung kiểm thử", "Kết quả mong đợi", "Kết quả thực tế"],
        [
            ["TC-01", "[Tự động – smoke_test.py] Kiểm tra kho dữ liệu & tensor", "Đủ 162 WAV sạch, 162 TextGrid, 1.530 tensor, 65 âm vị.", "Đạt (PASS)"],
            ["TC-02", "[Tự động – smoke_test.py] Suy luận ProsodyPredictor, ánh xạ speaker ID & predictor_driven TD-PSOLA", "Hải Đăng → el_nam, Ngọc Huyền → el_nu; chế độ predictor_driven sinh waveform hợp lệ.", "Đạt (PASS)"],
            ["TC-03", "[Tự động – smoke_test.py] Kiểm tra GET /health, POST /api/v1/classify-sentence & biên speaker_id=9", "HTTP 200 (9 giọng), phân loại đúng câu hỏi, speaker_id=9 trả HTTP 422.", "Đạt (PASS)"],
            ["TC-04", "[Thủ công – Web/API] Tổng hợp đơn lẻ (POST /api/v1/tts)", "Âm thanh rõ, giảm rõ hiện tượng nhòe cuối câu, có f0_contour và neural_pred.", "Đạt (RTF ~0,08)"],
            ["TC-05", "[Thủ công – Web/API] So sánh 4 chế độ (POST /api/v1/tts-triplet)", "Chỉ sinh giọng nền 1 lần, 3 đường F0 Q/C/R tách biệt rõ.", "Đạt (Hit Cache)"],
            ["TC-06", "[Thủ công – Web/API] Chuyển đổi giữa 6 giọng chuẩn Bắc VieNeu-TTS", "Âm sắc chuẩn giọng Bắc, duy trì tương đối hình dạng thanh điệu theo quan sát nghe.", "Đạt (Nghe kiểm chứng)"],
        ],
        col_widths=[1.8, 5.2, 5.4, 3.6],
        font_size=10
    )

    add_h2(doc, "3.6. Kết quả huấn luyện và đánh giá khách quan (Glass-box Evaluation)")
    add_body(
        doc,
        "Quá trình huấn luyện mạng ConversationalProsodyPredictor (prosody_predictor.py) trên CPU hoàn tất 25 epochs trong khoảng 14,5 phút và tự động lưu lại bộ trọng số có Validation Loss thấp nhất vào checkpoints/prosody_predictor_best.pt (9,5 MB). Bảng 3.10 tổng hợp chính xác các chỉ số được ghi nhận trực tiếp trong tệp checkpoint trên cả tập Validation (24 mẫu) và tập Held-out Test độc lập (24 mẫu)."
    )

    add_grid_table(
        doc,
        "Bảng 3.10. Kết quả huấn luyện và đánh giá mô hình ConversationalProsodyPredictor",
        ["Chỉ số đánh giá (lưu trong checkpoint)", "Tập Validation (24 mẫu gốc)", "Tập Held-out Test (24 mẫu gốc)"],
        [
            ["Ordinal Regression Loss", "0,6566", "0,6860"],
            ["F0 MAE (sai số trung bình theo cụm)", "1,279", "1,265"],
            ["F0 Exact Accuracy (chính xác tuyệt đối)", "28,0%", "29,09%"],
            ["F0 Accuracy ±1 (dung sai ±1 cụm)", "68,13%", "66,36%"],
            ["Duration MAE (sai số trung bình theo cụm)", "2,82", "2,974"],
            ["Duration Accuracy ±1 (dung sai ±1 cụm)", "33,20%", "35,06%"],
        ],
        col_widths=[7.2, 4.4, 4.4],
        font_size=10.5
    )

    add_body(
        doc,
        "Hai nhận xét quan trọng được rút ra từ Bảng 3.10. Thứ nhất, các chỉ số giữa tập Validation và tập Held-out Test rất sát nhau (F0 Acc ±1 đạt 68,13% trên Validation và 66,36% trên Test; F0 MAE đạt 1,279 và 1,265), khẳng định chiến lược chia tập theo cấp độ Triplet đã ngăn ngừa hiệu quả hiện tượng quá khớp và rò rỉ dữ liệu. Thứ hai, độ chính xác dự đoán cao độ F0 (66,36%) vượt trội rõ rệt so với dự đoán trường độ âm vị (35,06%), phản ánh bản chất biến thiên phức tạp của tốc độ phát âm cục bộ trên từng âm vị đơn lẻ [1], [5]."
    )
    add_body(
        doc,
        "Tiếp theo, bộ điều biến tín hiệu Praat TD-PSOLA một lượt cùng bộ luật ngữ điệu Q/C/R được kiểm định khách quan bằng kịch bản evaluate.py theo hai phương thức đo lường. Ở phương thức thứ nhất (triplet_acoustics, lưu kết quả trong evaluation/triplet_metrics.csv và evaluation/objective_results.json), hệ thống tổng hợp 5 câu kiểm thử độc lập (EVAL_01 đến EVAL_05) qua 4 chế độ (Neutral, Question, Confirmation, Repetition), tạo thành 20 tệp âm thanh trên giọng Hải Đăng. Tốc độ xử lý trung bình của khối DSP đạt RTF = 0,0767 (nhanh gấp khoảng 13 lần thời lượng âm thanh). Bảng 3.11 và Hình 3.6 xác nhận bộ luật TD-PSOLA tạo ra sự phân tách ngữ điệu đúng theo thiết kế: Câu hỏi nâng mạnh vùng cuối (+16,81 Hz), Câu xác nhận hạ vùng cuối (−7,65 Hz), còn Câu nhắc lại đẩy cao mạnh vùng đầu (+26,74 Hz) và giữ cao nhẹ ở phần cuối (+9,71 Hz). Cần lưu ý rằng các số liệu phân tách F0 này minh chứng hiệu quả của bộ luật Praat TD-PSOLA, còn Hình 3.7 minh họa quỹ đạo nhãn 15 cụm rời rạc do mạng PyTorch ProsodyPredictor dự đoán độc lập."
    )

    add_grid_table(
        doc,
        "Bảng 3.11. Kết quả đánh giá độ lệch tần số cơ bản F0 theo 3 loại ngữ cảnh (5 câu thử nghiệm)",
        ["Loại hành vi lời nói", "Độ lệch F0 đầu câu (Δ Head)", "Độ lệch F0 cuối câu (Δ Tail)", "Nhận xét xu hướng ngữ điệu (TD-PSOLA)"],
        [
            ["Câu hỏi (Question)", "−2,62 Hz", "+16,81 Hz", "Tăng cao độ rõ rệt ở cuối câu biểu đạt sắc thái nghi vấn."],
            ["Xác nhận (Confirmation)", "−2,50 Hz", "−7,65 Hz", "Giảm cao độ ổn định ở cuối câu mang tính khẳng định."],
            ["Nhắc lại (Repetition)", "+26,74 Hz", "+9,71 Hz", "Tăng mạnh cao độ ở đầu câu và giữ rõ ràng ở phần cuối câu."],
        ],
        col_widths=[3.8, 3.4, 3.4, 5.4],
        font_size=10.5
    )

    fig1_path = EVAL_FIG_DIR / "fig1_triplet_f0_profiles.png"
    if fig1_path.exists():
        add_figure(doc, fig1_path, "Hình 3.6. Đường cong tần số cơ bản (F0) trung bình theo 3 loại ngữ cảnh trên 5 câu thử nghiệm", width_cm=15.0)

    fig2_path = EVAL_FIG_DIR / "fig2_predictor_cluster_comparison.png"
    if fig2_path.exists():
        add_figure(doc, fig2_path, "Hình 3.7. Kết quả dự đoán ngữ điệu và phân cụm F0 của mô hình ConversationalProsodyPredictor", width_cm=15.0)

    add_body(
        doc,
        "Nhằm đánh giá trực tiếp hiệu quả khi nối đầu ra của ProsodyPredictor vào Praat TD-PSOLA, kịch bản evaluate_modes_comparison.py thực hiện thí nghiệm so sánh có kiểm soát giữa ba chế độ (neutral, rule_based và predictor_driven) trên đúng 5 cặp văn bản và dạng sóng nền tương ứng (EVAL_01 đến EVAL_05 trong evaluation/audio_samples/, không dùng fallback sang tệp khác), lưu đầy đủ đường dẫn base_wav_path và nội dung câu tại evaluation/modes_comparison_results.json và evaluation/modes_comparison_table.csv (Bảng 3.12). Kết quả cho thấy chế độ predictor_driven thực thi nhanh hơn thời gian thực khoảng 10 lần (RTF từ 0,0851 đến 0,1002) và tạo đúng chiều dịch chuyển ngữ điệu trên cả ba hành vi (Câu hỏi nâng nhẹ cuối câu +0,60 Hz, Câu xác nhận hạ rõ −11,26 Hz ở đầu và −4,59 Hz ở cuối câu, Câu nhắc lại tăng mạnh +7,36 Hz ở đầu và +5,43 Hz ở cuối câu). Tuy nhiên, do tập huấn luyện chỉ gồm 19 Triplet (114 WAV gốc) và bước ánh xạ hiện nội suy đều theo thời gian waveform, biên độ nâng đuôi câu hỏi ở chế độ predictor_driven còn nhỏ hơn đáng kể so với chế độ rule_based (+16,77 Hz). Vì vậy, hệ thống giữ rule_based làm mặc định trên Web UI để đảm bảo độ tương phản thính giác mạnh, đồng thời cung cấp predictor_driven qua API và kịch bản đánh giá."
    )

    add_grid_table(
        doc,
        "Bảng 3.12. So sánh định lượng 3 chế độ (neutral / rule_based / predictor_driven) trên 5 cặp câu–waveform hợp lệ",
        ["Chế độ điều biến", "Hành vi lời nói", "Δ F0 đầu câu (Hz)", "Δ F0 cuối câu (Hz)", "RTF trung bình"],
        [
            ["neutral (Baseline)", "Trung tính (5 mẫu EVAL_01..05)", "0,00", "0,00", "—"],
            ["rule_based", "Câu hỏi (Question)", "−0,41", "+16,77", "0,0565"],
            ["rule_based", "Xác nhận (Confirmation)", "−0,82", "−7,66", "0,0583"],
            ["rule_based", "Nhắc lại (Repetition)", "+28,51", "+9,36", "0,0596"],
            ["predictor_driven", "Câu hỏi (Question)", "+0,96", "+0,60", "0,1002"],
            ["predictor_driven", "Xác nhận (Confirmation)", "−11,26", "−4,59", "0,0851"],
            ["predictor_driven", "Nhắc lại (Repetition)", "+7,36", "+5,43", "0,0893"],
        ],
        col_widths=[3.6, 4.0, 2.8, 2.8, 2.8],
        font_size=10
    )

    add_body(
        doc,
        "Ở phương thức đánh giá khách quan thứ hai (reference_compare, lưu tại evaluation/reference_compare_results.json), hệ thống đối chiếu 24/24 cặp câu trên tập Held-out Test giữa âm thanh tổng hợp từ VN-ConvTTS (VieNeu-TTS + TD-PSOLA) và các bản ghi tham chiếu từ ElevenLabs. Kết quả đo lường ghi nhận Raw F0 RMSE trung bình = 49,66 Hz, Contour RMSE chuẩn hóa âm vực = 3,31 semitones, Gross Pitch Error (GPE > 20%) = 37,77% và Voicing Decision Error (VDE) = 20,09%. Do bản tham chiếu là giọng ElevenLabs còn đầu ra là giọng VieNeu-TTS khác người nói, cần diễn giải đây là phép đối chiếu liên người nói (cross-speaker comparison) chứ không phải sai số tuyệt đối trên cùng một giọng đọc: giá trị Raw F0 RMSE chịu ảnh hưởng lớn bởi chênh lệch âm vực giữa hai người nói, còn chỉ số Contour RMSE (3,31 semitones) phản ánh mức độ tương đồng về hình dạng quỹ đạo ngữ điệu. Đồng thời, trong quá trình thử nghiệm nội bộ so với phiên bản Phase Vocoder trước đó (từng ghi nhận VDE khoảng 22,49%), việc chuyển sang Praat TD-PSOLA một lượt giúp cải thiện độ ổn định tín hiệu hữu thanh xuống còn 20,09%."
    )

    add_h2(doc, "3.7. Kết quả đánh giá chủ quan bằng khảo sát nghe mù (Black-box Evaluation)")
    add_body(
        doc,
        "Để kiểm chứng cảm nhận thực tế của người nghe [1], kịch bản prepare_blind_survey.py đã tạo ra bộ khảo sát nghe mù gồm 15 tệp âm thanh đại diện đều cho ba hành vi (5 Câu hỏi, 5 Câu xác nhận, 5 Câu nhắc lại), được xáo trộn ngẫu nhiên và ẩn danh thành SAMPLE_01.wav đến SAMPLE_15.wav trong thư mục evaluation/blind_survey/, đi kèm hướng dẫn tiêu chí và tệp khóa đáp án tách biệt (evaluation/blind_answer_key.csv)."
    )
    add_body(
        doc,
        "Kết quả đánh giá chủ quan sơ bộ từ một người nghe nội bộ (N = 1, tổng cộng 15 lượt đánh giá trong tệp evaluation/survey_listening_sheet.csv) được tổng hợp trong Bảng 3.13 và Hình 3.8. Người nghe nhận diện chính xác 15/15 mẫu (100,0%), chấm điểm tự nhiên trung bình MOS Naturalness đạt 4,00/5,00 và độ rõ ý định MOS Clarity đạt 4,67/5,00 (Câu hỏi và Xác nhận đạt 5,00; Nhắc lại đạt 4,00). Tuy nhiên, do cỡ mẫu đánh giá hiện mới là N = 1, kết quả này chỉ mang ý nghĩa kiểm chứng bước đầu về độ phân biệt thính giác, chưa đủ cơ sở thống kê để khái quát hóa cho tập người nghe rộng rãi."
    )

    add_grid_table(
        doc,
        "Bảng 3.13. Kết quả đánh giá chủ quan sơ bộ (N = 1, 15 lượt đánh giá)",
        ["Hành vi lời nói", "Số mẫu đúng / Tổng", "Độ chính xác (%)", "MOS Tự nhiên (1–5)", "MOS Rõ ý định (1–5)"],
        [
            ["Câu hỏi (Question)", "5 / 5", "100,0%", "4,00", "5,00"],
            ["Xác nhận (Confirmation)", "5 / 5", "100,0%", "4,00", "5,00"],
            ["Nhắc lại (Repetition)", "5 / 5", "100,0%", "4,00", "4,00"],
            ["Trung bình / Tổng", "15 / 15", "100,0%", "4,00", "4,67"],
        ],
        col_widths=[4.2, 3.0, 2.8, 3.0, 3.0],
        font_size=10.5
    )

    fig3_path = EVAL_FIG_DIR / "fig3_confusion_matrix_mos.png"
    if fig3_path.exists():
        add_figure(doc, fig3_path, "Hình 3.8. Ma trận nhầm lẫn phân loại hành vi lời nói và điểm MOS đánh giá chủ quan sơ bộ", width_cm=14.8)

    add_h3(doc, "Thảo luận về tính tin cậy của kết quả và giới hạn thực nghiệm")
    add_body(
        doc,
        "Nhìn nhận một cách thẳng thắn và khoa học, hệ thống hiện tại có bốn giới hạn cần được trình bày rõ ràng. Thứ nhất, bộ dữ liệu gồm 162 mẫu (7,87 phút) có quy mô nhỏ và sử dụng nguồn giọng tổng hợp ElevenLabs thay vì thu âm trực tiếp từ nhiều người nói thật. Thứ hai, chế độ predictor_driven hiện ánh xạ nhãn âm vị bằng nội suy đều theo chiều dài dạng sóng TTS (chưa có bước forced alignment trực tuyến giữa âm vị và dạng sóng TTS) cùng các hệ số heuristic (biên độ pitch [−4,5; +4,5] bán cung, hệ số duration 0,035), và biên độ phân tách F0 còn nhỏ hơn rule_based do giới hạn 19 Triplet huấn luyện. Thứ ba, giao diện Web SPA chưa có bộ chọn trực quan cho prosody_mode (mặc định dùng rule_based, còn hai chế độ được gọi rõ ràng qua API) và hàm auto_detect_dialogue_act() mới dựa trên bộ luật câu đơn. Thứ tư, khảo sát nghe mù mới thực hiện sơ bộ ở mức N = 1, chưa có phép đo định lượng riêng cho từng thanh điệu tiếng Việt và checkpoint hiện chưa lưu trường best_epoch cùng bảng ASR audit tái lập."
    )

    # ==========================================================================
    # KET LUAN
    # ==========================================================================
    add_chapter_heading(doc, "KẾT LUẬN", page_break=True)

    add_h2(doc, "1. Tổng kết các kết quả đạt được")
    add_body(
        doc,
        "Đồ án đã hoàn thiện một hệ thống tổng hợp tiếng nói hội thoại tiếng Việt lai giữa học sâu và xử lý tín hiệu số (VN-ConvTTS) có đầy đủ chuỗi xử lý từ dữ liệu, mô hình dự đoán ngữ điệu, bộ điều biến tín hiệu, máy chủ API đến giao diện người dùng và kiểm thử tự động. Trước hết, nhóm đã xây dựng bộ dữ liệu bộ ba ngữ cảnh cân bằng gồm 162 bản ghi WAV chuẩn hóa 22.050 Hz từ nguồn ElevenLabs (27 bộ ba × 3 hành vi × 2 người nói), thực hiện gióng hàng cưỡng bức Wav2Vec2-CTC thành 162 tệp .TextGrid (7.203 phân đoạn âm vị) trong data/textgrids/ [8], [10] và phân chia nghiêm ngặt theo cấp độ Triplet (19/4/4) kết hợp tăng cường 13 lần (6 pitch shift + 6 tempo scaling) riêng cho tập Train nhằm loại trừ rò rỉ dữ liệu."
    )
    add_body(
        doc,
        "Thứ hai, kế thừa phương pháp biểu diễn ngữ điệu rời rạc của bài báo tham khảo Ellinas và cộng sự [2], nhóm đã xây dựng và huấn luyện thành công mô hình ConversationalProsodyPredictor (PhonemeTextEncoder gồm Conv1D, BatchNorm và BiLSTM kết hợp hai nhánh BiLSTM 2 tầng với hàm mất mát OrdinalRegressionLoss). Trên tập Held-out Test độc lập (24 mẫu), mô hình đạt F0 MAE = 1,265, F0 Acc ±1 = 66,36% và Duration Acc ±1 = 35,06%. Đồng thời, việc tích hợp VieNeu-TTS v3 Turbo (6 giọng chuẩn Bắc) cùng bộ điều biến Praat TD-PSOLA một lượt [6], [9] hỗ trợ đồng thời hai chế độ rule_based và predictor_driven đã giúp giảm rõ rệt hiện tượng nhòe và nhiễu pha ở cuối câu theo quan sát nghe và so sánh nội bộ, duy trì tương đối hình dạng đường nét thanh điệu tiếng Việt theo đánh giá thính giác, và đạt tốc độ xử lý thời gian thực (RTF = 0,056–0,100)."
    )
    add_body(
        doc,
        "Thứ ba, toàn bộ hệ thống đã được đóng gói thành ứng dụng Web ba tầng hoàn chỉnh (Web SPA, FastAPI với 5 điểm cuối chính thức /health và /api/v1/*, cùng Gradio demo), đã ánh xạ giới tính giọng đọc sang speaker_id của ProsodyPredictor và vượt qua các kiểm thử tự động trong smoke_test.py (lưu log đầy đủ tại evaluation/smoke_test_log.txt). Bộ khảo sát nghe mù 15 mẫu cũng đã được đóng gói đầy đủ với kết quả đánh giá sơ bộ tích cực."
    )

    add_h2(doc, "2. Hạn chế tồn tại và hướng phát triển tương lai")
    add_body(
        doc,
        "Bên cạnh các kết quả đạt được, hệ thống còn tồn tại bốn hạn chế chính: quy mô dữ liệu huấn luyện còn nhỏ (162 mẫu từ nguồn tổng hợp ElevenLabs) khiến chế độ predictor_driven chưa đạt biên độ phân tách F0 mạnh bằng chế độ rule_based; chức năng nhận diện ngữ cảnh tự động mới dựa trên bộ luật câu đơn; chưa có phép đo định lượng riêng cho từng thanh điệu hay artifact ASR audit tái lập; và khảo sát chủ quan mới dừng ở quy mô sơ bộ N = 1."
    )
    add_body(
        doc,
        "Trên cơ sở đó, hướng phát triển trọng tâm trong các giai đoạn tiếp theo gồm năm nhiệm vụ chính. Trước hết là hiệu chỉnh quy tắc ánh xạ từ nhãn 15 cụm sang PitchTier/DurationTier kết hợp gióng hàng cưỡng bức chính xác hơn giữa chuỗi âm vị và dạng sóng TTS trực tuyến nhằm nâng cao độ rõ nét của chế độ predictor_driven, đồng thời bổ sung bộ chọn prosody_mode trực tiếp trên giao diện Web Frontend. Tiếp theo là mở rộng bộ dữ liệu bằng giọng thu âm người Việt thật đa vùng miền, lưu đầy đủ training log (kèm best_epoch) và bảng kiểm định ASR tái lập. Thứ ba là bổ sung phép đo định lượng riêng cho sáu thanh điệu tiếng Việt để kiểm chứng mức độ bảo toàn thanh điệu sau biến đổi F0. Thứ tư là nâng cấp thành phần phân loại hành vi lời nói bằng mô hình ngôn ngữ có khả năng đọc lịch sử nhiều lượt hội thoại. Cuối cùng là triển khai khảo sát nghe mù trên quy mô tối thiểu 10 đến 15 người nghe độc lập và nghiên cứu tích hợp trực tiếp biểu diễn ngữ điệu rời rạc vào acoustic model TTS đầu–cuối khi có đủ dữ liệu huấn luyện."
    )

    # ==========================================================================
    # TAI LIEU THAM KHAO
    # ==========================================================================
    add_chapter_heading(doc, "TÀI LIỆU THAM KHẢO", page_break=True)

    refs = [
        "[1] X. Huang, A. Acero, and H.-W. Hon, Spoken Language Processing: A Guide to Theory, Algorithm, and System Development. Upper Saddle River, NJ, USA: Prentice Hall PTR, 2001.",
        "[2] N. Ellinas, M. Christidou, A. Vioni, J. S. Sung, A. Chalamandaris, P. Tsiakoulis, and P. Mastorocostas, “Controllable speech synthesis by learning discrete phoneme-level prosodic representations,” Speech Communication, vol. 146, 2023 (Preprint Nov. 2022, arXiv:2211.16307, DOI: 10.1016/j.specom.2022.11.006).",
        "[3] H. Guo, S. Zhang, F. K. Soong, L. He, and L. Xie, “Conversational End-to-End TTS for Voice Agents,” in Proc. IEEE Spoken Language Technology Workshop (SLT), Shenzhen, China, 2021, pp. 403–409.",
        "[4] Y. Wang et al., “Context-Aware Prosody Modeling for Conversational Text-to-Speech,” IEEE/ACM Transactions on Audio, Speech, and Language Processing, 2024.",
        "[5] Y. Ren et al., “FastSpeech 2: Fast and High-Quality End-to-End Text to Speech,” in Proc. International Conference on Learning Representations (ICLR), 2021.",
        "[6] E. Moulines and F. Charpentier, “Pitch-Synchronous Waveform Processing Techniques for Text-to-Speech Synthesis Using Diphones,” Speech Communication, vol. 9, no. 5–6, pp. 453–467, Dec. 1990.",
        "[7] M. Mauch and S. Dixon, “pYIN: A Fundamental Frequency Estimator Using Probabilistic Threshold Distributions,” in Proc. IEEE ICASSP, Florence, Italy, 2014, pp. 659–663.",
        "[8] A. Baevski, Y. Zhou, A. Mohamed, and M. Auli, “wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations,” in Proc. NeurIPS, 2020; Vietnamese fine-tuned checkpoint: nguyenvulebinh/wav2vec2-base-vietnamese-250h.",
        "[9] P. Boersma and D. Weenink, “Praat: Doing Phonetics by Computer,” University of Amsterdam; Y. Jadoul, B. Thompson, and B. de Boer, “Introducing Parselmouth: A Python interface to Praat,” Journal of Phonetics, vol. 71, pp. 1–15, 2018.",
        "[10] A. Graves, S. Fernández, F. Gomez, and J. Schmidhuber, “Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks,” in Proc. ICML, 2006, pp. 369–376.",
        "[11] J. Kim, J. Kong, and J. Son, “Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech (VITS),” in Proc. ICML, 2021, pp. 5530–5540.",
    ]
    for ref in refs:
        pr = doc.add_paragraph()
        pr.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pr.paragraph_format.left_indent = Cm(0.8)
        pr.paragraph_format.first_line_indent = Cm(-0.8)
        pr.paragraph_format.line_spacing = 1.2
        pr.paragraph_format.space_after = Pt(6)
        _set_run_font(pr.add_run(ref), size=12.5)

    try:
        doc.save(str(OUTPUT_DOCX))
        return OUTPUT_DOCX
    except PermissionError:
        alt = PROJECT_DIR / "Bao_cao_Do_an_TTS_Hoi_thoai_Ban_cuoi.docx"
        doc.save(str(alt))
        print(f"[!] File dang mo trong Word -> da luu ban moi tai: {alt}")
        return alt


def main():
    print("[*] Dang xay dung Bao cao Do an cuoi ky ban chuan hoa 100% khop ma nguon...")
    out = build_docx_report()
    print(f"[DONE] Da luu bao cao tai: {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
