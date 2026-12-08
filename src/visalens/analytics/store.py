"""Read-only data access layer over the app's parquet tables."""

from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd


class AppStore:
    """In-memory DuckDB with one view per parquet table in ``data_dir``.

    Streamlit serves sessions from several threads, so every query runs on its own
    cursor (a DuckDB connection is not safe to share across threads).
    """

    def __init__(self, data_dir: Path):
        files = sorted(data_dir.glob("*.parquet"))
        if not files:
            raise FileNotFoundError(
                f"No app data in {data_dir}. Build it with `make app-data` (see README)."
            )
        self.con = duckdb.connect(":memory:")
        for path in files:
            self.con.execute(
                f"CREATE VIEW {path.stem} AS SELECT * FROM read_parquet('{path.as_posix()}')"
            )

    def _df(self, sql: str, params: list[Any] | None = None) -> pd.DataFrame:
        with self.con.cursor() as cur:
            return cur.execute(sql, params or []).df()

    @cached_property
    def tables(self) -> set[str]:
        return set(self._df("SELECT view_name FROM duckdb_views() WHERE NOT internal")["view_name"])

    def has(self, table: str) -> bool:
        return table in self.tables

    @cached_property
    def meta(self) -> dict[str, Any]:
        df = self._df("SELECT key, value FROM meta")
        return {k: json.loads(v) for k, v in zip(df["key"], df["value"], strict=True)}

    # --- search -----------------------------------------------------------------------
    def search(self, query: str, limit: int = 10) -> pd.DataFrame:
        """Rank by prefix match on the canonical name, then by H-1B activity."""
        q = " ".join(query.upper().split())
        if len(q) < 2:
            return pd.DataFrame()
        return self._df(
            """
            SELECT entity_id, display_name, hq_city, hq_state, sector, activity,
                   (entity_id LIKE ? || '%') AS prefix_hit
            FROM entities
            WHERE search_text LIKE '%' || ? || '%'
            ORDER BY prefix_hit DESC, activity DESC NULLS LAST
            LIMIT ?
            """,
            [q, q, limit],
        )

    def top_entities(self, limit: int) -> pd.DataFrame:
        """Most active H-1B employers, for the search box's type-ahead list."""
        return self._df(
            """SELECT entity_id, display_name, hq_city, hq_state FROM entities
               WHERE activity > 0 ORDER BY activity DESC LIMIT ?""",
            [limit],
        )

    def entity(self, entity_id: str) -> dict[str, Any] | None:
        df = self._df("SELECT * FROM entities WHERE entity_id = ?", [entity_id])
        return None if df.empty else df.iloc[0].to_dict()

    def aliases(self, entity_id: str) -> list[str]:
        row = self.entity(entity_id)
        if not row:
            return []
        names = [n.strip() for n in str(row.get("search_text", "")).split("|")[2:]]
        return sorted({n for n in names if n})

    # --- per-entity tables --------------------------------------------------------------
    def by_entity(self, table: str, entity_id: str, order: str = "fiscal_year") -> pd.DataFrame:
        if not self.has(table):
            return pd.DataFrame()
        return self._df(f"SELECT * FROM {table} WHERE entity_id = ? ORDER BY {order}", [entity_id])

    def prediction(self, entity_id: str) -> dict[str, Any] | None:
        if not self.has("predictions"):
            return None
        df = self._df("SELECT * FROM predictions WHERE entity_id = ?", [entity_id])
        if df.empty:
            return None
        row = df.iloc[0].to_dict()
        row["factors"] = json.loads(row.pop("factors_json"))
        return row

    def sevp(self, entity_id: str) -> dict[str, pd.DataFrame]:
        out = {}
        for program in ("opt", "cpt"):
            out[program] = self._df(
                f"""SELECT t.*, m.match_method FROM sevp_top_{program} t
                    JOIN sevp_entity_map m USING (sevp_name)
                    WHERE m.entity_id = ?
                    ORDER BY t.scope = 'cumulative', t.calendar_year DESC""",
                [entity_id],
            )
        return out

    def perm_f1(self, entity_id: str) -> pd.Series | None:
        if not self.has("perm_f1"):
            return None
        df = self._df("SELECT * FROM perm_f1 WHERE entity_id = ?", [entity_id])
        return None if df.empty else df.iloc[0]

    def row_count(self, table: str) -> int:
        return (
            int(self._df(f"SELECT count(*) AS n FROM {table}")["n"].iloc[0])
            if self.has(table)
            else 0
        )

    def lca_total(self) -> int:
        """All H-1B LCAs in the build, for the homepage."""
        if not self.has("lca_yearly"):
            return 0
        return int(self._df("SELECT sum(lca_cases) AS n FROM lca_yearly")["n"].iloc[0])

    def recent_lca_years(self, n: int = 3) -> tuple[int, ...]:
        """The last ``n`` fiscal years with LCA occupation data."""
        if not self.has("lca_occupations"):
            return ()
        last = int(self._df("SELECT max(fiscal_year) AS y FROM lca_occupations")["y"].iloc[0])
        return tuple(range(last - n + 1, last + 1))

    def occupation_filings(self, soc_codes: list[str], years: tuple[int, ...]) -> pd.DataFrame:
        """Certified LCAs per employer and year in the given occupations."""
        if not soc_codes or not years or not self.has("lca_occupations"):
            return pd.DataFrame(columns=["entity_id", "fiscal_year", "cases"])
        marks = ", ".join("?" for _ in soc_codes)
        return self._df(
            f"""SELECT entity_id, fiscal_year, sum(cases) AS cases FROM lca_occupations
                WHERE fiscal_year BETWEEN ? AND ? AND soc_code IN ({marks})
                GROUP BY entity_id, fiscal_year""",
            [min(years), max(years), *soc_codes],
        )

    def table(self, name: str) -> pd.DataFrame:
        return self._df(f"SELECT * FROM {name}") if self.has(name) else pd.DataFrame()

    def prediction_distribution(self) -> pd.DataFrame:
        if not self.has("predictions"):
            return pd.DataFrame()
        return self._df("SELECT probability, confidence FROM predictions")
