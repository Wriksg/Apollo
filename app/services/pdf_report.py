from datetime import datetime

from fpdf import FPDF

from app.config import BASE_DIR
from app.services.report_templates import TEMPLATES

FONT_DIR = BASE_DIR / "fonts"
FONTS = {
    "en": "NotoSans-Regular.ttf",
    "bn": "NotoSansBengali-Regular.ttf",
    "hi": "NotoSansDevanagari-Regular.ttf",
}


def build_pdf(lang, rows, threshold):
    t = TEMPLATES[lang]
    latin_font = FONT_DIR / FONTS["en"]
    main_font = FONT_DIR / FONTS[lang]
    for path in (latin_font, main_font):
        if not path.exists():
            raise FileNotFoundError(path.name)

    pdf = FPDF()
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_page()
    pdf.add_font("latin", "", str(latin_font))
    pdf.add_font("main", "", str(main_font))
    pdf.set_fallback_fonts(["latin"])  # for numbers and segment ids
    pdf.set_text_shaping(True)

    def line(text, size=11, gap=3):
        pdf.set_font("main", size=size)
        pdf.multi_cell(0, 7, text, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(gap)

    total_hh = sum(r["exposed_households"] for r in rows)
    total_cf = sum(r["critical_facilities"] for r in rows)

    line(t["title"], size=18, gap=4)
    line(t["date"].format(date=datetime.now().strftime("%d-%m-%Y")), size=10)
    line(t["intro"])
    line(t["summary"].format(n=len(rows), hh=total_hh, cf=total_cf))
    line(t["threshold"].format(t=threshold))
    line(t["heading"], size=14)

    for r in rows:
        line(
            t["row"].format(
                rank=r["rank"],
                id=r["segment_id"],
                river=r["river"],
                hours=r["time_to_breach_hours"],
                hh=r["exposed_households"],
                cf=r["critical_facilities"],
                conf=r["confidence"],
            ),
            size=10,
            gap=2,
        )

    pdf.ln(4)
    line(t["action"])
    line(t["footer"], size=9)
    return bytes(pdf.output())