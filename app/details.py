"""Detailed company records: sponsorship history, jobs and salaries, green cards,
student work authorizations and sources (the second level of the company page)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import ui
from ui import (
    ACCENT,
    ACCENT_LIGHT,
    APPROVED,
    DENIED,
    DENIED_LIGHT,
    MUTED,
    fmt_int,
    fmt_pct,
    stacked_bars,
    style_fig,
)

from visalens.analytics.company import distribution, sponsorship_metrics
from visalens.analytics.store import AppStore
from visalens.analytics.students import (
    RECENT_YEAR,
    UNPUBLISHED_YEARS,
    StudentEmployment,
    annual_series,
)
from visalens.data.employer_names import readable_name


def render_key_numbers(yearly: pd.DataFrame, perm_emp: pd.DataFrame) -> None:
    """Three headline H-1B counts at the top of the H-1B Sponsorship tab."""
    last = yearly.iloc[-1]
    year = int(last.fiscal_year)
    employees = None if perm_emp.empty else float(perm_emp["employer_num_employees"].iloc[0])
    metrics = {m.name: m for m in sponsorship_metrics(yearly, employee_count=employees)}
    c1, c2, c3 = st.container(key="key_numbers").columns(3)
    c1.metric(
        f"New H-1B workers approved, {year}",
        fmt_int(last.initial_approval),
        None
        if pd.isna(last.initial_approval_yoy)
        else f"{last.initial_approval_yoy:+.0%} vs {year - 1}",
        help="Approved petitions for people joining the company: new H-1B workers and "
        "transfers from other employers. Counts workers on approved petitions, not hires.",
    )
    rate = metrics["Initial petition approval rate"]
    c2.metric("Approval rate, last 3 years", rate.display, help=rate.definition + " " + rate.note)
    c3.metric(
        f"Extensions approved, {year}",
        fmt_int(last.continuing_approval),
        help="Approved petitions to keep or change the job of H-1B workers already there.",
    )


def render_uscis(yearly: pd.DataFrame, states: pd.DataFrame) -> None:
    st.caption(
        "Source: USCIS H-1B Employer Data Hub, by fiscal year (October to September), for the "
        "whole company. USCIS does not report by job."
    )
    c1, c2 = st.columns(2)
    c1.plotly_chart(
        stacked_bars(
            yearly,
            [("initial_approval", "Approved", APPROVED), ("initial_denial", "Denied", DENIED)],
            "New hires and transfers",
            "Workers",
        ),
        width="stretch",
        config=ui.CHART_CONFIG,
    )
    c2.plotly_chart(
        stacked_bars(
            yearly,
            [
                ("continuing_approval", "Approved", ACCENT_LIGHT),
                ("continuing_denial", "Denied", DENIED_LIGHT),
            ],
            "Extensions and amendments",
            "Workers",
        ),
        width="stretch",
        config=ui.CHART_CONFIG,
    )
    table = yearly[
        [
            "fiscal_year",
            "new_employment_approval",
            "change_of_employer_approval",
            "new_concurrent_approval",
            "initial_denial",
            "initial_approval_rate",
            "continuing_approval",
            "continuing_denial",
            "continuing_approval_rate",
        ]
    ].sort_values("fiscal_year", ascending=False)
    for col in ("initial_approval_rate", "continuing_approval_rate"):
        table[col] = table[col] * 100
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "fiscal_year": st.column_config.NumberColumn("FY", format="%d", width="small"),
            "new_employment_approval": st.column_config.NumberColumn(
                "New jobs", format="localized"
            ),
            "change_of_employer_approval": st.column_config.NumberColumn(
                "Transfers in", format="localized"
            ),
            "new_concurrent_approval": st.column_config.NumberColumn(
                "Concurrent", format="localized"
            ),
            "initial_denial": st.column_config.NumberColumn("Denied (new)", format="localized"),
            "initial_approval_rate": st.column_config.NumberColumn(
                "Approval rate (new)", format="%.1f%%"
            ),
            "continuing_approval": st.column_config.NumberColumn("Extensions", format="localized"),
            "continuing_denial": st.column_config.NumberColumn("Denied (ext.)", format="localized"),
            "continuing_approval_rate": st.column_config.NumberColumn(
                "Approval rate (ext.)", format="%.1f%%"
            ),
        },
    )
    if not states.empty:
        recent = states.loc[states["fiscal_year"] >= states["fiscal_year"].max() - 2]
        dist = distribution(recent, "state", "workers", top=8)
        st.caption(
            "Filing address states (last 3 years): "
            + ", ".join(f"{r.state} {r.share:.0%}" for r in dist.itertuples())
            + ". This is where the employer files from, not necessarily where people work."
        )


def _wage_k(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Wages in thousands of dollars, so tables stay narrow and readable."""
    out = df.copy()
    for c in cols:
        out[c] = (out[c] / 1000).round()
    return out


WAGE_K = "$%dk"


def render_lca(store: AppStore, eid: str, filters: dict) -> None:
    if not store.has("lca_occupations"):
        st.info("DOL job filing data is not loaded in this build.")
        return
    occ = store.by_entity("lca_occupations", eid)
    yearly = store.by_entity("lca_yearly", eid)
    if occ.empty:
        st.info("No H-1B job filings (LCAs) could be linked to this employer.")
        return
    st.caption(
        "A Labor Condition Application (LCA) is the Department of Labor filing that comes "
        "before an H-1B petition. A certified LCA is not an approved petition, and one LCA "
        "can cover several positions. Wages are offered yearly wages."
    )
    socs = filters["socs"]
    soc_titles = store.table("lca_soc_titles").set_index("soc_code")["soc_title"]
    occ["soc_title"] = occ["soc_code"].map(soc_titles)
    years = sorted(int(y) for y in occ["fiscal_year"].unique())
    if len(years) > 1:
        lo, hi = st.select_slider(
            "Fiscal years", options=years, value=(years[0], years[-1]), key=f"lca_years_{eid}"
        )
    else:
        lo = hi = years[0]
    window = occ.loc[occ["fiscal_year"].between(lo, hi)]
    total_cases = window["cases"].sum()
    yw = yearly.loc[yearly["fiscal_year"].between(lo, hi)]
    c1, c2, c3 = st.columns(3)
    c1.metric("H-1B job filings (LCAs)", fmt_int(yw["lca_cases"].sum()))
    c2.metric(
        "Certified",
        fmt_pct(
            yw["lca_certified"].sum() / yw["lca_cases"].sum() if yw["lca_cases"].sum() else None
        ),
        help="Includes LCAs that were certified and later withdrawn by the employer.",
    )
    c3.metric(
        "Positions for new hires or transfers",
        fmt_int(yw["lca_new_hire_workers"].sum()),
        help="DOL files report this breakdown from FY2017 only.",
    )

    if socs:
        relevant = window.loc[window["soc_code"].isin(socs)]
        share = relevant["cases"].sum() / total_cases if total_cases else 0
        label = " / ".join(x for x in (filters["major_title"], filters["title"]) if x)
        st.markdown(
            f"**Your related career fields ({label}):** {relevant['cases'].sum():,} of "
            f"{total_cases:,} "
            f"certified LCAs ({share:.1%}) in FY{lo}–FY{hi}."
        )
        if not relevant.empty:
            trend = relevant.groupby("fiscal_year")["cases"].sum().reindex(years, fill_value=0)
            trend = trend.loc[lo:hi]
            fig = go.Figure(go.Bar(x=trend.index, y=trend.to_numpy(), marker_color=APPROVED))
            fig.update_xaxes(dtick=1)
            st.plotly_chart(
                style_fig(fig, "Certified H-1B job filings (LCAs) in your fields, by year", 260),
                width="stretch",
                config=ui.CHART_CONFIG,
            )
    top = (
        window.groupby(["soc_code", "soc_title"], dropna=False)
        .agg(
            cases=("cases", "sum"),
            wage_p25=("wage_p25", "median"),
            wage_p50=("wage_p50", "median"),
            wage_p75=("wage_p75", "median"),
        )
        .reset_index()
        .sort_values("cases", ascending=False)
        .head(12)
    )
    top["share"] = top["cases"] / total_cases * 100
    top["soc_title"] = top["soc_title"].fillna(top["soc_code"])
    if socs:
        top["soc_title"] = [
            f"★ {t}" if s in socs else t
            for s, t in zip(top["soc_code"], top["soc_title"], strict=True)
        ]
    st.markdown("**Top occupations**" + (" (★ = your related career fields)" if socs else ""))
    st.dataframe(
        _wage_k(top, ["wage_p25", "wage_p50", "wage_p75"])[
            ["soc_title", "cases", "share", "wage_p25", "wage_p50", "wage_p75"]
        ],
        hide_index=True,
        width="stretch",
        column_config={
            "soc_title": st.column_config.TextColumn("Occupation", width="large"),
            "cases": st.column_config.NumberColumn("Certified LCAs", format="localized"),
            "share": st.column_config.ProgressColumn(
                "Share", format="%.1f%%", min_value=0, max_value=100, width="small"
            ),
            "wage_p25": st.column_config.NumberColumn("Low (25th)", format=WAGE_K),
            "wage_p50": st.column_config.NumberColumn("Median wage", format=WAGE_K),
            "wage_p75": st.column_config.NumberColumn("High (75th)", format=WAGE_K),
        },
    )
    st.caption("Wages are medians of yearly percentiles across the selected years.")
    titles = store.by_entity("lca_titles", eid)
    titles = titles.loc[titles["fiscal_year"].between(lo, hi)]
    if socs:
        titles = titles.loc[titles["soc_code"].isin(socs)]
    if not titles.empty:
        t = (
            titles.groupby("job_title")
            .agg(cases=("cases", "sum"), wage=("wage_p50", "median"))
            .sort_values("cases", ascending=False)
            .head(10)
            .reset_index()
        )
        t["job_title"] = t["job_title"].map(readable_name)
        st.markdown(
            "**Most common job titles**" + (" in your related career fields" if socs else "")
        )
        st.dataframe(
            _wage_k(t, ["wage"]),
            hide_index=True,
            width="stretch",
            column_config={
                "job_title": st.column_config.TextColumn("Job title", width="large"),
                "cases": st.column_config.NumberColumn("Certified LCAs", format="localized"),
                "wage": st.column_config.NumberColumn("Median wage", format=WAGE_K),
            },
        )
    states = store.by_entity("lca_states", eid)
    states = states.loc[states["fiscal_year"].between(lo, hi)]
    if not states.empty:
        dist = distribution(states, "worksite_state", "cases", top=8)
        st.caption(
            "Worksite states: "
            + ", ".join(f"{r.worksite_state} {r.share:.0%}" for r in dist.itertuples())
        )


def render_perm(store: AppStore, eid: str, filters: dict) -> None:
    if not store.has("perm_yearly"):
        st.info("DOL PERM data is not loaded in this build.")
        return
    yearly = store.by_entity("perm_yearly", eid)
    if yearly.empty:
        st.info("No green card sponsorship records (PERM) could be linked to this employer.")
        return
    st.caption(
        "PERM labor certification is the first step of most employer-sponsored green "
        "cards. A certified PERM is not a green card: USCIS must still approve the next "
        "steps."
    )
    c1, c2 = st.columns([3, 1])
    c1.plotly_chart(
        stacked_bars(
            yearly,
            [
                ("perm_certified", "Certified", APPROVED),
                ("perm_denied", "Denied", DENIED),
                ("perm_withdrawn", "Withdrawn", MUTED),
            ],
            "Green card sponsorship records (PERM) by year",
            "Cases",
        ),
        width="stretch",
        config=ui.CHART_CONFIG,
    )
    tot_c, tot_d = yearly["perm_certified"].sum(), yearly["perm_denied"].sum()
    c2.metric(
        "Certification rate",
        fmt_pct(tot_c / (tot_c + tot_d) if tot_c + tot_d else None),
        help="Certified / (certified + denied), all years. Withdrawn cases are excluded.",
    )
    c2.metric("PERM cases, all years", fmt_int(yearly["perm_cases"].sum()))
    f1 = store.perm_f1(eid)
    if f1 is not None:
        c2.metric(
            "For F-1 graduates",
            fmt_int(f1["f1_perm_cases"]),
            help="Cases for workers with a degree who were on an F-1 student visa when the "
            "case was filed (FY2015–FY2024; the newest form no longer records it).",
        )
    occ = store.by_entity("perm_occupations", eid)
    if not occ.empty:
        soc_titles = store.table("lca_soc_titles")
        if not soc_titles.empty:
            occ = occ.merge(soc_titles, on="soc_code", how="left")
        else:
            occ["soc_title"] = None
        top = (
            occ.groupby(["soc_code", "soc_title"], dropna=False)
            .agg(cases=("cases", "sum"), wage=("wage_p50", "median"))
            .reset_index()
            .sort_values("cases", ascending=False)
            .head(8)
        )
        top["soc_title"] = top["soc_title"].fillna(top["soc_code"])
        if filters["socs"]:
            top["soc_title"] = [
                f"★ {t}" if s in filters["socs"] else t
                for s, t in zip(top["soc_code"], top["soc_title"], strict=True)
            ]
        st.markdown("**Top occupations sponsored**")
        st.dataframe(
            _wage_k(top, ["wage"])[["soc_title", "cases", "wage"]],
            hide_index=True,
            width="stretch",
            column_config={
                "soc_title": st.column_config.TextColumn("Occupation", width="large"),
                "cases": st.column_config.NumberColumn("PERM cases", format="localized"),
                "wage": st.column_config.NumberColumn("Median offered wage", format=WAGE_K),
            },
        )
    majors = store.by_entity("perm_majors", eid)
    if not majors.empty:
        m = majors.groupby("worker_major")["cases"].sum().sort_values(ascending=False).head(8)
        yrs = f"FY{majors['fiscal_year'].min()}–FY{majors['fiscal_year'].max()}"
        st.caption(
            f"Most common fields of study of sponsored workers ({yrs}, older PERM form "
            "only; as entered): " + ", ".join(f"{k.title()} ({v})" for k, v in m.items())
        )


def _list_chart(series: pd.DataFrame, bars: list[tuple[str, str, str]], title: str) -> go.Figure:
    """Bars for the published ICE list years only, with the 2020-2023 gap marked.

    A year the employer is not listed has no bar and a "Not in top 200" note; it is never
    drawn as zero.
    """
    labels = [str(y) for y in series["year"]]
    gap_at = labels.index(str(RECENT_YEAR))
    x = [*labels[:gap_at], UNPUBLISHED_YEARS, *labels[gap_at:]]
    fig = go.Figure()
    for col, name, color in bars:
        values = [None if pd.isna(v) else int(v) for v in series[col]]
        fig.add_bar(
            x=x,
            y=[*values[:gap_at], None, *values[gap_at:]],
            name=name,
            marker_color=color,
            hovertemplate="%{x}: %{y:,} students<extra>" + name + "</extra>",
        )
    notes = [(UNPUBLISHED_YEARS, "Not published")] + [
        (str(r.year), "Not in top 200") for r in series.itertuples() if not r.listed
    ]
    for xv, text in notes:
        fig.add_annotation(
            x=xv,
            y=0,
            yref="paper",
            yanchor="bottom",
            text=text,
            showarrow=False,
            font=dict(size=11, color="#8A97AB"),
            textangle=-90 if len(x) > 6 else 0,
        )
    fig.update_layout(
        barmode="group",
        yaxis_title="Students",
        xaxis=dict(type="category", categoryorder="array", categoryarray=x),
        showlegend=len(bars) > 1,
    )
    return style_fig(fig, title, height=300)


def render_students(se: StudentEmployment, refs: dict[str, pd.DataFrame]) -> None:
    st.caption(
        "Source: ICE SEVP top-200 employer lists, by calendar year. CPT and OPT are work "
        "permissions students hold themselves, not employer sponsorship. ICE names only its "
        "200 largest employers per list and published none for 2020–2023."
    )
    if not se.listed:
        st.markdown(
            "This company is **not on any of ICE's top-200 CPT or OPT lists**, so there are "
            "no company-level student counts. Most companies are never listed, so this does "
            "not mean it doesn't employ international students."
        )
    else:
        cpt = annual_series(se, "cpt")
        opt = annual_series(se, "opt")
        c1, c2 = st.columns(2)
        if cpt["listed"].any():
            c1.plotly_chart(
                _list_chart(cpt, [("students", "CPT", APPROVED)], "Internships (CPT)"),
                width="stretch",
                config=ui.CHART_CONFIG,
            )
        else:
            c1.markdown("**Internships (CPT)**")
            c1.caption("Not on any yearly CPT list.")
        if opt["listed"].any():
            split = opt.loc[opt["listed"], ["opt", "stem_opt"]].notna().all().all()
            bars = (
                [("opt", "OPT", APPROVED), ("stem_opt", "STEM OPT", ACCENT)]
                if split
                else [("students", "OPT and STEM OPT", APPROVED)]
            )
            c2.plotly_chart(
                _list_chart(opt, bars, "OPT and STEM OPT"), width="stretch", config=ui.CHART_CONFIG
            )
            if split:
                c2.caption(
                    "A student can be on OPT and then STEM OPT in the same year, so the two "
                    "bars can overlap and are not added together."
                )
        else:
            c2.markdown("**OPT and STEM OPT**")
            c2.caption("Not on any yearly OPT list.")

        rows = []
        for program, series in (("CPT", cpt), ("OPT and STEM OPT", opt)):
            for r in series.loc[series["listed"]].itertuples():
                rows.append(
                    {
                        "List": program,
                        "Year": str(r.year),
                        "Rank in top 200": f"#{int(r.rank)}",
                        "Students": int(r.students),
                        "OPT": None if pd.isna(r.opt) else int(r.opt),
                        "STEM OPT": None if pd.isna(r.stem_opt) else int(r.stem_opt),
                    }
                )
        if se.opt_cumulative:
            c = se.opt_cumulative
            rows.append(
                {
                    "List": "OPT, all years",
                    "Year": "2003–2019 total",
                    "Rank in top 200": f"#{c.rank}",
                    "Students": c.students,
                    "OPT": None,
                    "STEM OPT": None,
                }
            )
        table = pd.DataFrame(rows)
        for col in ("Students", "OPT", "STEM OPT"):  # dashes where ICE gives no count
            table[col] = [f"{v:,.0f}" if pd.notna(v) else "–" for v in table[col]]
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption(
            "Matched from ICE's name"
            + ("s" if len(se.ice_names) > 1 else "")
            + f": {', '.join(se.ice_names)}. ICE uses brand names that can cover several "
            "legal entities. The 2003–2019 total is a separate list and is never mixed with "
            "the yearly counts."
        )
    nat = refs["national"]
    if not nat.empty:
        with st.expander("Nationwide CPT and OPT trends"):
            fig = go.Figure()
            for col, name, color in (
                ("cpt", "CPT", APPROVED),
                ("opt", "OPT", ACCENT),
                ("stem_opt", "STEM OPT", MUTED),
            ):
                fig.add_scatter(
                    x=nat["calendar_year"],
                    y=nat[col],
                    name=name,
                    mode="lines+markers",
                    line=dict(color=color, width=2.5),
                )
            fig.update_layout(yaxis_title="Authorizations", xaxis=dict(dtick=2))
            st.plotly_chart(
                style_fig(fig, "All employers, by calendar year", height=300),
                width="stretch",
                config=ui.CHART_CONFIG,
            )
            st.caption(
                "ICE SEVIS by the Numbers: work authorizations for all students nationwide. "
                "For context only; not comparable to one company's counts."
            )


def render_sources(meta: dict) -> None:
    st.markdown(
        f"- **USCIS H-1B Employer Data Hub**, {meta['uscis_years']}, data as of "
        f"{meta['data_as_of']['uscis']}.\n"
        "- **DOL OFLC LCA and PERM disclosure data**, FY2014 onward"
        + ("" if "lca" in meta.get("sources_available", []) else " (not loaded in this build)")
        + ".\n"
        "- **NCES CIP 2020 to SOC 2018 crosswalk**; **BLS SOC 2010 to 2018 crosswalk**; "
        "**O*NET 31.0** titles (CC BY 4.0).\n"
        "- **ICE SEVP** top-200 CPT and OPT/STEM OPT employer lists (2017, 2018, 2019, 2024 and "
        "cumulative 2003–2019) and SEVIS by the Numbers national totals; **DHS STEM "
        "Designated Degree Program List** (2024).\n"
        f"\nDatabase built {meta['built_at'][:10]}. See Methodology for processing details."
    )
