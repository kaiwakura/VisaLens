"""Shared look and feel: theme CSS, navigation, icons, company search, grade cards,
formatters and chart styling."""

from __future__ import annotations

import hashlib
import html
import math
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from visalens.analytics.grades import RECENT_PERM_YEAR, Grade, StudentEvidence, format_share
from visalens.analytics.store import AppStore
from visalens.analytics.students import RECENT_YEAR, StudentEmployment, listed_years
from visalens.config import get_paths
from visalens.data.employer_names import readable_name

ASSETS = Path(__file__).resolve().parent / "assets"

# Palette: soft blue-gray page, white cards, navy brand, blue accent.
BG = "#F0F4FA"
SOFT = "#E4EDF9"
BORDER = "#D6E0EC"
NAVY = "#244E80"
ACCENT = "#2563EB"
TEXT = "#172B4D"
MUTED_TEXT = "#55657E"
# Chart series
APPROVED = NAVY
APPROVED_LIGHT = "#8FB0DE"
DENIED = "#E07A5F"
DENIED_LIGHT = "#F2B8A8"
MUTED = "#A7B4C6"
# Back-compat names used by the detail views
ACCENT_LIGHT = APPROVED_LIGHT

FONT = "Inter, 'Source Sans 3', -apple-system, 'Segoe UI', Roboto, Arial, sans-serif"
CHART_CONFIG = {"displayModeBar": False}  # cleaner charts, especially on phones
TYPEAHEAD_SIZE = 15_000  # most active employers offered while typing; others via full search
DISCLAIMER = (
    "VisaLens summarizes public U.S. government data and a statistical forecast of company "
    "filing activity. It is not legal or immigration advice, and it does not estimate anyone's "
    "chance of being hired, sponsored or approved for a visa."
)

# White text on each of these meets WCAG AA for large text (the letters are 3rem bold).
GRADE_COLORS = {
    "A": "#167445",
    "B": "#2F8558",
    "C": "#B25A07",
    "D": "#C2410C",
    "F": "#B42323",
    "N/A": "#64748B",
}
STATUS_COLORS = {  # background, text
    "Recent": ("#DCF2E5", "#14653B"),
    "Historical": ("#FBEFD9", "#7A4A06"),
    "No public information": ("#EDF1F6", "#4A5568"),
}
AVATAR_COLORS = [NAVY, "#1F6F8B", "#5B4BB7", "#167445", "#9A4A12", "#A3315C", "#3F5573"]

# The logo: an airplane (international mobility) inside a magnifying glass (research).
# The same artwork is assets/icon.svg (favicon) and assets/logo.svg (with wordmark).
LOGO_MARK = (
    (ASSETS / "icon.svg").read_text().replace('width="32" height="32"', 'width="30" height="30"')
)


CSS = f"""
<style>
/* Page */
.stApp {{background: {BG};}}
header[data-testid="stHeader"] {{display: none;}}
.block-container {{max-width: 1100px; padding-top: 1rem; padding-bottom: 2.5rem;}}
.stApp, .stMarkdown p, .stMarkdown li {{color: {TEXT};}}
h1, h2, h3, h4 {{letter-spacing: -0.02em; color: {TEXT};}}
div[data-testid="stCaptionContainer"], div[data-testid="stCaptionContainer"] p {{
  color: {MUTED_TEXT};}}

/* Navigation bar */
.st-key-vl_nav {{background: #fff; border: 1px solid {BORDER}; border-radius: 14px;
  padding: 6px 10px 6px 14px; margin-bottom: 0.6rem; box-shadow: 0 1px 2px rgba(23,43,77,.04);}}
.st-key-vl_nav [data-testid="stPageLink"] a {{border-radius: 10px; padding: 4px 10px;}}
.st-key-vl_nav [data-testid="stPageLink"] a:hover {{background: {SOFT};}}
.st-key-vl_nav [data-testid="stPageLink"] p {{font-weight: 600; color: {TEXT};}}
.vl-brand {{display: flex; align-items: center; gap: 9px; text-decoration: none !important;}}
.vl-brand span {{font-size: 1.3rem; font-weight: 800; color: {NAVY}; letter-spacing: -0.03em;}}
.vl-brand span b {{color: {ACCENT}; font-weight: 800;}}

/* White surfaces on the tinted page */
[class*="st-key-panel"] {{background: #fff; border: 1px solid {BORDER}; border-radius: 16px;
  padding: 16px 18px; box-shadow: 0 1px 3px rgba(23,43,77,.05);}}
div[data-testid="stExpander"] details {{background: #fff; border-radius: 14px;
  border-color: {BORDER};}}
div[data-testid="stExpander"] summary p {{font-weight: 650; color: {TEXT};}}
div[data-testid="stMetric"] {{background: #fff; border: 1px solid {BORDER}; border-radius: 14px;
  padding: 14px 16px;}}
div[data-testid="stMetricLabel"] p {{font-size: 0.86rem; color: {MUTED_TEXT};}}
div[data-testid="stMetricValue"] {{font-size: 1.7rem; font-weight: 750; color: {TEXT};}}
.stTabs [data-baseweb="tab-list"] {{gap: 4px; border-bottom: 1px solid {BORDER};
  overflow-x: auto;}}
.stTabs [data-baseweb="tab"] {{padding: 8px 12px; font-weight: 650; color: {MUTED_TEXT};}}
.stTabs [aria-selected="true"] {{color: {ACCENT};}}
div[data-testid="stDataFrame"] {{background: #fff; border-radius: 12px;}}
.stPlotlyChart {{background: #fff; border: 1px solid {BORDER}; border-radius: 14px;
  overflow: hidden;}}

/* Search */
.st-key-home_search [role="group"] {{min-height: 62px; border-radius: 16px; background: #fff;
  border: 1.5px solid {BORDER}; padding-left: 8px; box-shadow: 0 8px 24px rgba(36,78,128,.10);}}
.st-key-home_search [role="group"]:focus-within {{border-color: {ACCENT};}}
.st-key-home_search input {{font-size: 1.12rem;}}
.st-key-switch_search [role="group"] {{border-radius: 12px; background: #fff;
  border: 1px solid {BORDER};}}
.stPills button {{background: #fff; border-color: {BORDER};}}

/* Homepage */
.vl-hero {{text-align: center; padding: 3rem 0 1.4rem 0;}}
.vl-hero h1 {{font-size: 3rem; line-height: 1.08; margin: 0 0 0.8rem 0; padding: 0;
  font-weight: 800;}}
.vl-hero p {{font-size: 1.1rem; color: {MUTED_TEXT}; max-width: 660px; margin: 0 auto;}}
/* Search results */
.vl-result {{display: flex; align-items: center; gap: 12px;}}
.vl-result-name {{font-weight: 700; font-size: 1.04rem; color: {TEXT};}}
.vl-result-meta {{font-size: 0.88rem; color: {MUTED_TEXT};}}
.vl-avatar {{flex: 0 0 auto; border-radius: 12px; color: #fff; font-weight: 750;
  display: flex; align-items: center; justify-content: center;}}

/* Company header */
.vl-company {{display: flex; align-items: center; gap: 16px;}}
.vl-company h1 {{font-size: 2.2rem; margin: 0; padding: 0; line-height: 1.12; font-weight: 800;}}
.vl-chip {{display: inline-block; padding: 3px 10px; margin: 6px 6px 0 0; border-radius: 999px;
  background: #fff; border: 1px solid {BORDER}; color: {MUTED_TEXT}; font-size: 0.82rem;}}
.vl-section {{font-size: 1.45rem; font-weight: 800; margin: 2.2rem 0 0.1rem 0; color: {TEXT};
  letter-spacing: -0.02em;}}
.vl-sub {{color: {MUTED_TEXT}; font-size: 0.95rem; margin-bottom: 0.6rem;}}

/* International student employment: the first and largest section */
.vl-students {{background: #fff; border: 1px solid {BORDER}; border-radius: 18px;
  padding: 18px 24px 14px 24px; margin: 1rem 0 0.4rem 0; box-shadow: 0 2px 8px rgba(23,43,77,.06);}}
.vl-students-head {{display: flex; align-items: center; justify-content: space-between;
  gap: 10px; flex-wrap: wrap;}}
.vl-stu-grid {{display: grid; grid-template-columns: 1fr 1fr; gap: 0; margin-top: 10px;}}
.vl-stu {{padding: 6px 0 4px 0;}}
.vl-stu + .vl-stu {{border-left: 1px solid {SOFT}; padding-left: 28px;}}
.vl-stu-label {{font-size: 1rem; font-weight: 700; color: {TEXT};}}
.vl-stu-num {{font-size: 3.6rem; font-weight: 850; color: {NAVY}; line-height: 1.05;
  letter-spacing: -0.03em; margin-top: 4px;}}
.vl-stu-unit {{font-size: 1rem; font-weight: 600; color: {TEXT}; margin-bottom: 6px;}}
.vl-stu-none {{font-size: 1.8rem; font-weight: 800; color: #8A97AB; margin: 10px 0 4px 0;}}
.vl-stu-meta {{font-size: 0.86rem; color: {MUTED_TEXT}; line-height: 1.5;}}

/* Grade cards: grade first, numbers second, explanation (Learn more) third */
.vl-cards {{display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px;
  margin: 1rem 0 0.4rem 0; align-items: stretch;}}
.vl-card {{display: flex; flex-direction: column; background: #fff; border: 1px solid {BORDER};
  border-radius: 18px; padding: 18px 22px 14px 22px; box-shadow: 0 2px 8px rgba(23,43,77,.06);}}
.vl-card-title {{font-size: 0.95rem; font-weight: 700; color: {NAVY};}}
.vl-hero-slot {{min-height: 112px; display: flex; flex-direction: column;
  justify-content: center;}}
.vl-grade {{font-size: 4.4rem; font-weight: 850; line-height: 0.95; letter-spacing: -0.04em;}}
.vl-grade.na {{font-size: 2.8rem; color: #8A97AB;}}
.vl-grade.num {{font-size: 3rem; color: {NAVY}; letter-spacing: -0.03em;}}
.vl-glabel {{font-size: 1.2rem; font-weight: 700; color: {TEXT}; margin-top: 4px;}}
.vl-numbers {{margin-top: 12px; padding-top: 12px; border-top: 1px solid #EDF1F6;}}
.vl-big {{font-size: 1.7rem; font-weight: 800; color: {TEXT}; line-height: 1.1;}}
.vl-small {{font-size: 0.9rem; color: {MUTED_TEXT}; line-height: 1.4; margin-top: 2px;}}
.vl-limit {{font-size: 0.78rem; color: {MUTED_TEXT}; margin-top: 12px;}}
.vl-more {{margin-top: auto; padding-top: 10px;}}
.vl-more summary {{cursor: pointer; color: {ACCENT}; font-weight: 650; font-size: 0.9rem;
  list-style: none;}}
.vl-more summary::-webkit-details-marker {{display: none;}}
.vl-more summary::after {{content: " ▾";}}
.vl-more[open] summary::after {{content: " ▴";}}
.vl-more div {{font-size: 0.88rem; color: {TEXT}; line-height: 1.5; margin-top: 8px;}}
.vl-more p {{margin: 0 0 8px 0;}}
.vl-pill {{display: inline-block; white-space: nowrap; font-size: 0.72rem; font-weight: 700;
  padding: 2px 8px; border-radius: 999px;}}
.vl-factor {{display: flex; justify-content: space-between; gap: 10px; padding: 8px 0;
  border-top: 1px solid #EDF1F6; font-size: 0.93rem;}}
.vl-factor:first-child {{border-top: none;}}
.vl-up {{color: #14653B; font-weight: 700; white-space: nowrap;}}
.vl-down {{color: #B42323; font-weight: 700; white-space: nowrap;}}
.vl-footer {{color: {MUTED_TEXT}; font-size: 0.8rem; border-top: 1px solid {BORDER};
  margin-top: 2.4rem; padding-top: 1rem;}}

/* Phones: one column, tighter spacing, less scrolling */
@media (max-width: 760px) {{
  .block-container {{padding: 0.6rem 0.8rem 2rem 0.8rem;}}
  .vl-hero {{padding: 1.4rem 0 0.8rem 0;}}
  .vl-hero h1 {{font-size: 2rem;}}
  .vl-cards {{grid-template-columns: 1fr; gap: 10px;}}
  .vl-students {{padding: 14px 18px 10px 18px;}}
  .vl-stu-grid {{grid-template-columns: 1fr;}}
  .vl-stu + .vl-stu {{border-left: none; padding-left: 0; border-top: 1px solid {SOFT};
    margin-top: 8px; padding-top: 10px;}}
  .vl-stu-num {{font-size: 2.8rem;}}
  .vl-hero p {{font-size: 0.98rem;}}
  .vl-company h1 {{font-size: 1.55rem;}}
  .vl-card {{padding: 14px 18px 10px 18px;}}
  .vl-hero-slot {{min-height: 0;}}
  .vl-grade {{font-size: 3.8rem;}}
  .vl-big {{font-size: 1.45rem;}}
  .vl-section {{font-size: 1.25rem; margin-top: 1.6rem;}}
  .st-key-vl_nav {{padding: 4px 6px; flex-wrap: nowrap !important;}}
  .st-key-vl_nav [data-testid="stPageLink"] a {{padding: 4px 6px;}}
  .st-key-vl_nav [data-testid="stPageLink"] p {{font-size: 0.88rem;}}
  .st-key-key_numbers [data-testid="stHorizontalBlock"] {{flex-wrap: nowrap !important;
    gap: 6px;}}
  .st-key-key_numbers [data-testid="stColumn"] {{min-width: 0 !important;}}
  .st-key-key_numbers div[data-testid="stMetric"] {{padding: 8px 8px;}}
  .st-key-key_numbers div[data-testid="stMetricValue"] {{font-size: 1.15rem;}}
  .st-key-key_numbers div[data-testid="stMetricLabel"] p {{font-size: 0.72rem;}}
  .vl-brand span {{font-size: 1.15rem;}}
}}
</style>
"""


def apply_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def nav_bar(pages: list) -> None:
    """Brand and page links in one row that also fits on a phone."""
    with st.container(horizontal=True, key="vl_nav", vertical_alignment="center", gap="small"):
        st.markdown(
            f'<a class="vl-brand" href="/" target="_self">{LOGO_MARK}'
            "<span>Visa<b>Lens</b></span></a>",
            unsafe_allow_html=True,
            width="content",
        )
        st.space("stretch")
        st.page_link(pages[0], label="Search", width="content")
        st.page_link(pages[1], label="How it works", width="content")


@st.cache_resource
def get_store() -> AppStore:
    return AppStore(get_paths().app_data)


def footer() -> None:
    st.markdown(f'<div class="vl-footer">{DISCLAIMER}</div>', unsafe_allow_html=True)


# --- formatters ----------------------------------------------------------------------------
def esc(text: object) -> str:
    return html.escape(str(text))


def is_missing(x: object) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def fmt_int(x: float | None) -> str:
    return "—" if is_missing(x) else f"{x:,.0f}"


def fmt_pct(x: float | None) -> str:
    return "—" if is_missing(x) else f"{x:.1%}"


def fmt_prob(p: float) -> str:
    # A model score is never certain; avoid rendering 0.998 as "100%".
    return "<1%" if p < 0.01 else format_share(p)


def fmt_place(city: object, state: object) -> str:
    """'Seattle, WA' from possibly missing city and state values."""
    parts = [
        str(city).title() if pd.notna(city) and city else "",
        str(state) if pd.notna(state) and state else "",
    ]
    return ", ".join(p for p in parts if p) or "Location not reported"


def info(text: str) -> str:
    """Small (i) icon with a hover tooltip, for terms students may not know."""
    return f'<span class="vl-info" title="{esc(text)}">i</span>'


def avatar(name: str, size: int = 44) -> str:
    """Initials on a stable color: a dependable stand-in for company logos."""
    words = [w for w in name.replace("&", " ").split() if w[:1].isalnum()]
    initials = "".join(w[0] for w in words[:2]).upper() or "?"
    color = AVATAR_COLORS[int(hashlib.md5(name.encode()).hexdigest(), 16) % len(AVATAR_COLORS)]
    return (
        f'<div class="vl-avatar" style="width:{size}px;height:{size}px;background:{color};'
        f'font-size:{size * 0.4:.0f}px">{esc(initials)}</div>'
    )


# --- company search ------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def typeahead_options() -> dict[str, str]:
    """entity_id -> "Microsoft Corporation · Redmond, WA" for the most active employers."""
    top = get_store().top_entities(TYPEAHEAD_SIZE)
    return {
        r.entity_id: f"{readable_name(r.display_name)} · {fmt_place(r.hq_city, r.hq_state)}"
        for r in top.itertuples()
    }


def company_search(key: str, placeholder: str, on_pick: Callable[[str], None]) -> None:
    """Type-ahead over active employers. A name that is not listed, entered as free text,
    reaches ``on_pick`` prefixed with "?" so the caller can run a full search."""
    options = typeahead_options()

    def changed() -> None:
        value = st.session_state.get(key)
        if value:
            on_pick(value if value in options else f"?{value}")
            st.session_state[key] = None

    st.selectbox(
        "Search for a company",
        list(options),
        index=None,
        key=key,
        placeholder=placeholder,
        format_func=lambda v: options.get(v, v),
        accept_new_options=True,
        label_visibility="collapsed",
        on_change=changed,
    )


# --- grade cards ---------------------------------------------------------------------------
# Short card labels; the full grade labels stay in "Learn more" and on the methodology page.
OUTLOOK_SHORT = {
    "A": "Very strong",
    "B": "Strong",
    "C": "Moderate",
    "D": "Weak",
    "F": "Very weak",
    "N/A": "Not scored",
}
STATUS_TEXT = {  # student record status -> (pill text, pill colors key)
    "Recent": ("Recent · on the 2024 lists", "Recent"),
    "Historical": ("Older records only", "Historical"),
    "Not listed": ("Not on ICE's top-200 lists", "No public information"),
}


def status_pill(status: str, years: str = "") -> str:
    bg, fg = STATUS_COLORS[status]
    text = f"{status} · {years}" if years else status
    return f'<span class="vl-pill" style="background:{bg};color:{fg}">{esc(text)}</span>'


def _learn_more(html_body: str) -> str:
    return f'<details class="vl-more"><summary>Learn more</summary><div>{html_body}</div></details>'


def _card(title: str, slot: str, numbers: str, limit: str, more: str) -> str:
    return (
        f'<div class="vl-card"><div class="vl-card-title">{esc(title)}</div>'
        f'<div class="vl-hero-slot">{slot}</div><div class="vl-numbers">{numbers}</div>'
        f'<div class="vl-limit">{esc(limit)}</div>{_learn_more(more)}</div>'
    )


def _grade_slot(letter: str, label: str) -> str:
    if letter == "N/A":
        return f'<div class="vl-grade na">N/A</div><div class="vl-glabel">{esc(label)}</div>'
    return (
        f'<div class="vl-grade" style="color:{GRADE_COLORS[letter]}">{esc(letter)}</div>'
        f'<div class="vl-glabel">{esc(label)}</div>'
    )


def _numbers(grade: Grade) -> str:
    big = f'<div class="vl-big">{esc(grade.stat)}</div>' if grade.stat not in ("", "—") else ""
    extra = f'<div class="vl-small">{esc(grade.extra)}</div>' if grade.extra else ""
    return f'{big}<div class="vl-small">{esc(grade.note)}</div>{extra}'


# --- international student employment (the first and largest section) -----------------
def _program_block(label: str, se: StudentEmployment, program: str) -> str:
    latest = se.latest(program)
    head = f'<div class="vl-stu-label">{esc(label)}</div>'
    if latest is None:
        extra = ""
        if program == "opt" and se.opt_cumulative:
            c = se.opt_cumulative
            extra = (
                f'<div class="vl-stu-meta">On the 2003–2019 total list: '
                f"{c.students:,} students (#{c.rank})</div>"
            )
        return (
            f'<div class="vl-stu">{head}<div class="vl-stu-none">Not listed</div>'
            f'<div class="vl-stu-meta">Not on ICE\'s yearly top-200 lists</div>{extra}</div>'
        )
    lines = [f"#{latest.rank} of ICE's top 200 in {latest.year}"]
    if program == "opt" and latest.opt is not None and latest.stem_opt is not None:
        lines.insert(0, f"{latest.opt:,} OPT · {latest.stem_opt:,} STEM OPT")
    lines.append(f"Listed {listed_years(se, program)}")
    if latest.year < RECENT_YEAR:
        lines.append(f"Not in the {RECENT_YEAR} top 200")
    if program == "opt" and se.opt_cumulative:
        lines.append(f"2003–2019 total: {se.opt_cumulative.students:,} students")
    meta = "".join(f'<div class="vl-stu-meta">{esc(t)}</div>' for t in lines)
    return (
        f'<div class="vl-stu">{head}<div class="vl-stu-num">{latest.students:,}</div>'
        f'<div class="vl-stu-unit">students in {latest.year}</div>{meta}</div>'
    )


def student_section(se: StudentEmployment, more: str) -> None:
    """CPT and OPT/STEM OPT counts from ICE's lists, shown before every grade."""
    text, key = STATUS_TEXT[se.status]
    bg, fg = STATUS_COLORS[key]
    if se.listed:
        body = (
            '<div class="vl-stu-grid">'
            + _program_block("Internships (CPT)", se, "cpt")
            + _program_block("OPT and STEM OPT", se, "opt")
            + "</div>"
        )
    else:
        body = (
            '<div class="vl-stu"><div class="vl-stu-none">No CPT or OPT counts</div>'
            '<div class="vl-stu-meta">ICE names only its 200 largest CPT and OPT employers '
            "each year. Most companies never appear, so this doesn't mean the company "
            "doesn't employ international students.</div></div>"
        )
    st.markdown(
        '<div class="vl-students"><div class="vl-students-head">'
        '<div class="vl-card-title">International Student Employment</div>'
        f'<span class="vl-pill" style="background:{bg};color:{fg}">{esc(text)}</span></div>'
        + body
        + '<div class="vl-limit">Past employment from ICE records · not a current hiring '
        "policy or a promise to hire</div>" + _learn_more(more) + "</div>",
        unsafe_allow_html=True,
    )


def _green_card_slot(ev: StudentEvidence) -> tuple[str, str]:
    if ev.f1_perm_cases > 0 and ev.f1_perm_last is not None:
        first = ev.f1_perm_first or ev.f1_perm_last
        years = f"FY{first}" if first == ev.f1_perm_last else f"FY{first}–FY{ev.f1_perm_last}"
        status = "Recent" if ev.f1_perm_last >= RECENT_PERM_YEAR else "Historical"
        slot = (
            f'<div class="vl-grade num">{ev.f1_perm_cases:,}</div>'
            '<div class="vl-glabel">for F-1 graduates</div>'
        )
        numbers = (
            f"<div>{status_pill(status, years)}</div>"
            '<div class="vl-small">green card applications (PERM) filed for workers who were '
            "on an F-1 student visa</div>"
        )
        return slot, numbers
    slot = '<div class="vl-grade na">None</div><div class="vl-glabel">found for F-1 graduates</div>'
    numbers = (
        f"<div>{status_pill('No public information', 'FY2015–FY2024')}</div>"
        '<div class="vl-small">no PERM applications for workers on an F-1 visa</div>'
    )
    return slot, numbers


def grade_cards(career: Grade, outlook: Grade, ev: StudentEvidence, more: dict[str, str]) -> None:
    """Career fit, H-1B outlook and green card records, after the student section."""
    green_slot, green_numbers = _green_card_slot(ev)
    st.markdown(
        '<div class="vl-cards">'
        + _card(
            "Career Compatibility",
            _grade_slot(career.letter, career.label),
            _numbers(career),
            "Based on H-1B job filings, not internship data",
            more["career"],
        )
        + _card(
            "H-1B Sponsorship Outlook",
            _grade_slot(outlook.letter, OUTLOOK_SHORT[outlook.letter]),
            _numbers(outlook),
            "Company forecast · not your hiring odds",
            more["outlook"],
        )
        + _card(
            "Green Card Sponsorship",
            green_slot,
            green_numbers,
            "Long-term sponsorship · not completed green cards",
            more["green"],
        )
        + "</div>",
        unsafe_allow_html=True,
    )


# --- charts --------------------------------------------------------------------------------
def style_fig(fig: go.Figure, title: str = "", height: int = 320) -> go.Figure:
    """One consistent chart style: light grid, left-aligned title, legend on top."""
    fig.update_layout(
        title=dict(text=title, x=0.01, xanchor="left", font=dict(size=15, color=TEXT)),
        height=height,
        font=dict(family=FONT, size=12, color="#3B4A63"),
        margin=dict(l=10, r=10, t=58 if title else 16, b=10),
        legend=dict(
            orientation="h", x=0, y=1.02, yanchor="bottom", title=None, traceorder="normal"
        ),
        plot_bgcolor="white",
        paper_bgcolor="white",
        hovermode="x unified",
        bargap=0.25,
    )
    fig.update_xaxes(showgrid=False, linecolor=BORDER, ticks="")
    fig.update_yaxes(gridcolor="#EDF1F6", zeroline=False, tickformat=",")
    return fig


def stacked_bars(
    df: pd.DataFrame, bars: list[tuple[str, str, str]], title: str, y_title: str
) -> go.Figure:
    fig = go.Figure()
    for col, name, color in bars:
        fig.add_bar(x=df["fiscal_year"], y=df[col], name=name, marker_color=color)
    fig.update_layout(barmode="stack", yaxis_title=y_title, xaxis=dict(dtick=2, tickangle=0))
    return style_fig(fig, title)
