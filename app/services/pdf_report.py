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

_PDF_CACHE: dict[tuple, bytes] = {}
_MAX_CACHE_ENTRIES = 32


def _cache_key(lang: str, rows: list[dict], threshold: float, date_str: str) -> tuple:
    row_sig = tuple(
        (
            r["segment_id"],
            r["river"],
            r["time_to_breach_hours"],
            r["exposed_households"],
            r["critical_facilities"],
            r["confidence"],
        )
        for r in rows
    )
    return (lang, round(float(threshold), 6), date_str, row_sig)


def build_pdf(lang, rows, threshold):
    t = TEMPLATES[lang]
    latin_font = FONT_DIR / FONTS["en"]
    main_font = FONT_DIR / FONTS[lang]
    for path in (latin_font, main_font):
        if not path.exists():
            raise FileNotFoundError(path.name)

    date_str = datetime.now().strftime("%d-%m-%Y")
    key = _cache_key(lang, rows, threshold, date_str)
    cached = _PDF_CACHE.get(key)
    if cached is not None:
        return cached

    pdf = FPDF()
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_page()
    pdf.add_font("latin", "", str(latin_font))
    pdf.add_font("main", "", str(main_font))
    pdf.set_fallback_fonts(["latin"])  # for numbers and segment ids
    pdf.set_text_shaping(True)

    def single_line(text, size=11, gap=3):
        pdf.set_font("main", size=size)
        pdf.cell(0, 7, text, new_x="LMARGIN", new_y="NEXT")
        if gap:
            pdf.ln(gap)

    def wrap_line(text, size=11, gap=3):
        pdf.set_font("main", size=size)
        pdf.multi_cell(0, 7, text, new_x="LMARGIN", new_y="NEXT")
        if gap:
            pdf.ln(gap)

    total_hh = sum(r["exposed_households"] for r in rows)
    total_cf = sum(r["critical_facilities"] for r in rows)

    single_line(t["title"], size=18, gap=4)
    single_line(t["date"].format(date=date_str), size=10)
    wrap_line(t["intro"])
    wrap_line(t["summary"].format(n=len(rows), hh=total_hh, cf=total_cf))
    single_line(t["threshold"].format(t=threshold))
    single_line(t["heading"], size=14)

    for r in rows:
        wrap_line(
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
    wrap_line(t["action"])
    single_line(t["footer"], size=9, gap=0)
    out = bytes(pdf.output())

    if len(_PDF_CACHE) >= _MAX_CACHE_ENTRIES:
        _PDF_CACHE.clear()
    _PDF_CACHE[key] = out
    return out
