"""Company search (homepage) and the company page.

Company page order: name and search, international student employment (CPT, OPT), the
personal filters, then Career Compatibility, H-1B Sponsorship Outlook and Green Card
Sponsorship, collapsed explanations, and detailed records (Student Employment first).
"""

from __future__ import annotations

from dataclasses import replace

import details
import pandas as pd
import streamlit as st
import ui
from ui import esc, fmt_int, fmt_place, fmt_prob, get_store

from visalens.analytics.company import uscis_yearly
from visalens.analytics.grades import (
    Grade,
    StudentEvidence,
    career_grade,
    outlook_grade,
    student_evidence,
)
from visalens.analytics.occupations import (
    is_stem_major,
    major_options,
    match_job_title,
    occupations_for_major,
    title_lookup,
)
from visalens.analytics.plain_language import GLOSSARY, plain_factor
from visalens.analytics.store import AppStore
from visalens.analytics.students import student_employment
from visalens.data.employer_names import readable_name

# Label -> entity id, one click straight to a company page.
EXAMPLES = {
    "Microsoft": "MICROSOFT",
    "Google": "GOOGLE",
    "Deloitte": "DELOITTE CONSULTING",
    "Mayo Clinic": "MAYO CLINIC",
    "Zillow": "ZILLOW",
}


@st.cache_data(show_spinner=False)
def reference_tables() -> dict[str, pd.DataFrame]:
    store = get_store()
    titles = title_lookup(
        store.table("onet_titles"),
        store.table("title_soc") if store.has("title_soc") else None,
        store.table("lca_soc_titles") if store.has("lca_soc_titles") else None,
    )
    return {
        "cip_soc": store.table("cip_soc"),
        "stem": store.table("stem_cip"),
        "titles": titles,
        "national": store.table("sevp_national"),
    }


# --- navigation ----------------------------------------------------------------------------
def go_to(pick: str | None) -> None:
    """Open a company (entity id), run a name search ("?text"), or return home (None)."""
    st.session_state.pop("query", None)
    if pick and pick.startswith("?"):
        st.query_params.pop("company", None)
        st.session_state["query"] = pick[1:]
    elif pick:
        st.query_params["company"] = pick
    else:
        st.query_params.pop("company", None)


def _use_example() -> None:
    label = st.session_state.get("example")
    st.session_state["example"] = None
    if label:
        go_to(EXAMPLES[label])


# --- homepage ------------------------------------------------------------------------------
def render_home(store: AppStore) -> None:
    st.markdown(
        '<div class="vl-hero"><h1>Find companies that<br>hire international students</h1>'
        "<p>See where students have worked on CPT internships and OPT, how well a company "
        "fits your field, and its H-1B and green card sponsorship record.</p></div>",
        unsafe_allow_html=True,
    )
    _, mid, _ = st.columns([1, 5, 1])
    with mid:
        ui.company_search("home_search", "Search a company, e.g. Amazon", go_to)
        st.pills("Popular", list(EXAMPLES), key="example", on_change=_use_example)
        query = st.session_state.get("query")
        if query:
            render_results(store, query)
        else:
            with st.expander("What does VisaLens show?"):
                st.markdown(
                    "- **International Student Employment:** how many students worked there "
                    "on CPT internships and OPT / STEM OPT, from ICE records.\n"
                    "- **Career Compatibility (A–F):** how much of its H-1B hiring is in "
                    "your major or job's field.\n"
                    "- **H-1B Sponsorship Outlook (A–F):** a machine learning forecast of "
                    "whether it will file new H-1B petitions next year.\n"
                    "- **Green Card Sponsorship:** green card applications filed for former "
                    "F-1 students.\n\n"
                    "Built on official U.S. government data. Free, no sign-up."
                )


def render_results(store: AppStore, query: str) -> None:
    results = store.search(query, limit=10)
    head, clear = st.columns([5, 1], vertical_alignment="center")
    head.markdown(f"**Results for “{esc(query)}”**", unsafe_allow_html=True)
    clear.button("Clear", on_click=go_to, args=(None,), type="tertiary", key="clear_search")
    if results.empty:
        st.info("No company matched that name. Try a shorter name, like “Amazon” or “Mayo”.")
        return
    for r in results.itertuples():
        name = readable_name(r.display_name)
        activity = (
            f"{fmt_int(r.activity)} H-1B workers approved since 2014"
            if r.activity > 0
            else "No approved H-1B workers on record"
        )
        with st.container(key=f"panel_res_{r.Index}"):
            left, right = st.columns([5, 1], vertical_alignment="center")
            left.markdown(
                f'<div class="vl-result">{ui.avatar(name, 40)}<div>'
                f'<div class="vl-result-name">{esc(name)}</div>'
                f'<div class="vl-result-meta">{esc(fmt_place(r.hq_city, r.hq_state))} · '
                f"{activity}</div></div></div>",
                unsafe_allow_html=True,
            )
            right.button(
                "View",
                key=f"open_{r.entity_id}",
                on_click=go_to,
                args=(r.entity_id,),
                width="stretch",
            )
    st.caption(
        "Big companies often file under several legal names (like Amazon.com Services and "
        "Amazon Web Services), so each one is listed separately."
    )


# --- company page: header and filters ------------------------------------------------------
def render_header(ent: dict) -> None:
    name = readable_name(ent["display_name"])
    chips = [
        fmt_place(ent.get("hq_city"), ent.get("hq_state")),
        ent.get("sector") if isinstance(ent.get("sector"), str) else None,
    ]
    left, right = st.columns([3, 2], vertical_alignment="center")
    left.markdown(
        f'<div class="vl-company">{ui.avatar(name, 52)}<div><h1>{esc(name)}</h1>'
        + "".join(f'<span class="vl-chip">{esc(c)}</span>' for c in chips if c)
        + "</div></div>",
        unsafe_allow_html=True,
    )
    with right:
        ui.company_search("switch_search", "Search another company", go_to)


def render_filters(refs: dict[str, pd.DataFrame]) -> dict:
    majors = major_options(refs["cip_soc"])
    major_labels = dict(zip(majors["cip_code"], majors["cip_title"], strict=True))
    with st.container(key="panel_filters"):
        c1, c2, c3 = st.columns([1.2, 1, 1.2])
        major = c1.selectbox(
            "Your major",
            list(majors["cip_code"]),
            index=None,
            key="major",
            placeholder="Choose your major",
            format_func=lambda c: major_labels[c],
            help="Sets the Career Compatibility grade for the career fields linked to your "
            "major (NCES CIP-SOC crosswalk).",
        )
        title = c2.text_input(
            "Job you want",
            key="job_title",
            placeholder="e.g. Data Scientist",
            help="Matched to standard occupations (O*NET) for the Career Compatibility grade.",
        )
        socs: dict[str, str] = {}
        if major:
            occ = occupations_for_major(refs["cip_soc"], major)
            socs.update(dict(zip(occ["soc_code"], occ["soc_title"], strict=True)))
            stem = is_stem_major(refs["stem"], major)
            with c1.popover(f"{len(occ)} related career fields"):
                st.markdown("\n".join(f"- {t}" for t in occ["soc_title"]))
                st.caption(
                    "STEM major: eligible for 24 extra months of OPT."
                    if stem
                    else "Not a STEM major: 12 months of OPT."
                )
        picked: dict[str, str] = {}
        options: dict[str, str] = {}
        if title:
            hits = match_job_title(title, refs["titles"], limit=5)
            options = dict(zip(hits["soc_code"], hits["soc_title"], strict=True))
        chosen = c3.multiselect(
            "Related career fields",
            list(options),
            default=list(options)[:1],
            format_func=lambda s: options[s],
            placeholder="Type a job to see matches" if not title else "Pick a field",
            disabled=not options,
            key=f"fields_{title}",
        )
        picked = {s: options[s] for s in chosen}
        if title and not options:
            c3.caption("No match. Try a shorter job title.")
    return {
        "major": major,
        "major_title": major_labels.get(major),
        "title": title,
        "socs": {**picked, **socs},
    }


# --- company page: the three results -------------------------------------------------------
def career_for(store: AppStore, eid: str, socs: dict[str, str]) -> tuple[Grade, tuple[int, ...]]:
    years = store.recent_lca_years()
    if not socs:
        return Grade("N/A", "Choose your field", "", "", "Pick your major or a job above."), years
    if not years:
        return Grade("N/A", "No job filing data", "", "", "DOL data is not loaded."), years
    filings = store.occupation_filings(list(socs), years)
    volume = filings.groupby("entity_id")["cases"].sum()
    percentile = float(volume.rank(pct=True).get(eid, 0.0))
    mine = filings.loc[filings["entity_id"] == eid]
    by_year = {int(y): int(c) for y, c in zip(mine["fiscal_year"], mine["cases"], strict=True)}
    occ = store.by_entity("lca_occupations", eid)
    total = int(occ.loc[occ["fiscal_year"].between(years[0], years[-1]), "cases"].sum())
    return career_grade(by_year, total, years, percentile), years


STUDENTS_MORE = (
    "<p><b>CPT</b> lets students work during their degree, usually in internships. "
    "<b>OPT</b> lets graduates work for up to 12 months, and <b>STEM OPT</b> adds 24 "
    "months for STEM degrees.</p>"
    "<p>Counts are students ICE recorded working for this company in that calendar year. "
    "ICE names only its top 200 employers per list, for 2017, 2018, 2019 and 2024 (none "
    "for 2020–2023). A year without a listing is unknown, not zero.</p>"
    "<p>This is past employment, not a current policy. Check the job posting or ask the "
    "recruiter whether a role accepts CPT or OPT. There is no grade here: public records "
    "cover too few companies, and not being listed never counts against one.</p>"
)


def _learn_more(career: Grade, outlook: Grade, years: tuple[int, ...]) -> dict[str, str]:
    """Short explanations for each section's collapsed "Learn more"."""
    period = f"FY{years[0]}–FY{years[-1]}" if years else "recent years"
    career_html = (
        (f"<p>{esc(career.detail)}</p>" if career.detail else "")
        + f"<p>Compares the company's H-1B job filings (certified LCAs) in {period} with "
        "the career fields linked to your major or job. It weighs the share in your field "
        "(adjusted for small numbers), how many it files compared with other companies, "
        "and whether it filed every year. Needs at least 10 filings.</p>"
        "<p>No public data reports internships by field, so this grade uses full-time H-1B "
        "filings. LCAs are filings, not hires or job openings.</p>"
    )
    outlook_html = (
        f"<p><b>{esc(outlook.label)}.</b> {esc(outlook.detail)}</p>"
        "<p>A machine learning model (XGBoost) trained on past USCIS and Department of Labor "
        "filings. Grades: A 85%+, B 65–85%, C 40–65%, D 15–40%, F under 15%.</p>"
        "<p>It forecasts the company's filings, not your chance of being hired. See "
        "“What's driving the H-1B forecast?” below.</p>"
    )
    green_html = (
        "<p>PERM labor certification is the first step of most employer-sponsored green "
        "cards. These are applications for workers who were on an F-1 student visa when "
        "filed, so they show sponsorship of former international students.</p>"
        "<p>The F-1 field exists only in FY2015–FY2024 filings. FY2022 and later count as "
        "recent. Applications are not completed green cards, and many graduates move to "
        "H-1B first.</p>"
    )
    return {
        "career": career_html,
        "outlook": outlook_html,
        "green": green_html,
    }


def _outlook(pred: dict | None) -> Grade:
    outlook = outlook_grade(pred["probability"] if pred else None)
    if not pred:
        return outlook
    basis = pred["confidence"].replace("history", "filing history")
    return replace(
        outlook,
        note=f"forecast chance of new H-1B filings in FY{pred['target_year']}",
        extra=f"Based on {'an' if basis[0] in 'aeiou' else 'a'} {basis}",
    )


def render_factors(pred: dict | None, name: str) -> None:
    if not pred:
        st.markdown(
            "No forecast: the company had no new H-1B workers in the last three years, so it "
            "is outside the group the model was trained and tested on."
        )
        return
    st.markdown(
        f"**{fmt_prob(pred['probability'])}** forecast chance that {esc(name)} files for at "
        f"least one new H-1B worker in FY{pred['target_year']}. What moved it most:"
    )
    rows = ""
    for f in pred["factors"]:
        label, value = plain_factor(f)
        up = f["direction"] == "raises"
        rows += (
            f'<div class="vl-factor"><span>{esc(label)}: <b>{esc(value)}</b></span>'
            f'<span class="{"vl-up" if up else "vl-down"}">{"▲ raises" if up else "▼ lowers"}'
            "</span></div>"
        )
    st.markdown(f"<div>{rows}</div>", unsafe_allow_html=True)
    st.caption(
        "SHAP values from the XGBoost model for this company: learned patterns, not causes. "
        "Accuracy and training details are on the How it works page."
    )


# --- company page --------------------------------------------------------------------------
def render_company(store: AppStore, eid: str) -> None:
    ent = store.entity(eid)
    if ent is None:
        st.warning("We couldn't find that company. Try searching for it below.")
        render_home(store)
        return
    refs = reference_tables()
    meta = store.meta
    name = readable_name(ent["display_name"])
    pred = store.prediction(eid)
    sevp = store.sevp(eid)
    se = student_employment(sevp["cpt"], sevp["opt"])
    ev: StudentEvidence = student_evidence(sevp["cpt"], sevp["opt"], store.perm_f1(eid))

    render_header(ent)
    ui.student_section(se, STUDENTS_MORE)
    filters = render_filters(refs)
    career, years = career_for(store, eid, filters["socs"])
    outlook = _outlook(pred)
    ui.grade_cards(career, outlook, ev, _learn_more(career, outlook, years))

    c1, c2 = st.columns(2)
    with c1.expander("What's driving the H-1B forecast?"):
        render_factors(pred, name)
    with c2.expander("What do these terms mean?"):
        st.markdown("\n".join(f"- **{k}:** {v}" for k, v in GLOSSARY.items()))

    st.markdown('<div class="vl-section">Detailed records</div>', unsafe_allow_html=True)
    tabs = st.tabs(
        ["Student Employment", "H-1B Sponsorship", "Jobs & Salaries", "Green Cards", "Sources"]
    )
    with tabs[0]:
        details.render_students(se, refs)
    with tabs[1]:
        first, last = (int(x) for x in meta["uscis_years"].replace("FY", "").split("-"))
        rows = store.by_entity("uscis_yearly", eid)
        yearly = uscis_yearly(rows.drop(columns="entity_id"), range(first, last + 1))
        details.render_key_numbers(
            yearly, store.by_entity("perm_employees", eid, order="entity_id")
        )
        details.render_uscis(yearly, store.by_entity("uscis_states", eid))
    with tabs[2]:
        details.render_lca(store, eid, filters)
    with tabs[3]:
        details.render_perm(store, eid, filters)
    with tabs[4]:
        details.render_sources(meta)
    aliases = store.aliases(eid)
    if len(aliases) > 1:
        with st.expander(f"Other registered company names ({len(aliases)})"):
            st.write(", ".join(aliases))
            st.caption(
                "USCIS spells the same employer differently across years. Names are merged "
                "only when they share a tax-ID suffix and a nearly identical spelling."
            )


store = get_store()
company = st.query_params.get("company")
if company:
    render_company(store, company)
else:
    render_home(store)
ui.footer()
