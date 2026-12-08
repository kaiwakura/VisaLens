import importlib.util
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "import_dol_downloads.py"
spec = importlib.util.spec_from_file_location("import_dol", SCRIPT)
import_dol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(import_dol)


def _xlsx(path: Path) -> int:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/workbook.xml", "<workbook/>")
    return path.stat().st_size


def _setup(tmp_path, monkeypatch, names):
    downloads, raw = tmp_path / "Downloads", tmp_path / "raw"
    downloads.mkdir()
    sizes = {n: _xlsx(downloads / n) for n in names}
    manifest = tmp_path / "manifest.csv"
    rows = [f"{n},lca,{s},https://example.test/{n}" for n, s in sizes.items()]
    lines = ["file,dest,bytes,url", *rows]
    manifest.write_text("\n".join(lines) + "\n")
    monkeypatch.setattr(import_dol, "MANIFEST", manifest)
    monkeypatch.setattr(import_dol, "RAW", raw)
    return downloads, raw


def test_valid_files_are_moved_and_rerun_is_idempotent(tmp_path, monkeypatch):
    downloads, raw = _setup(tmp_path, monkeypatch, ["LCA_Disclosure_Data_FY2020_Q1.xlsx"])
    assert import_dol.main(downloads) == 0
    assert (raw / "lca" / "LCA_Disclosure_Data_FY2020_Q1.xlsx").exists()
    assert import_dol.main(downloads) == 0


def test_truncated_file_is_left_and_reported(tmp_path, monkeypatch, capsys):
    downloads, raw = _setup(tmp_path, monkeypatch, ["LCA_Disclosure_Data_FY2020_Q1.xlsx"])
    path = downloads / "LCA_Disclosure_Data_FY2020_Q1.xlsx"
    path.write_bytes(path.read_bytes()[:-10])
    assert import_dol.main(downloads) == 1
    assert path.exists()
    assert not (raw / "lca" / path.name).exists()
    assert "incomplete" in capsys.readouterr().out


def test_browser_renamed_duplicate_is_accepted(tmp_path, monkeypatch):
    downloads, raw = _setup(tmp_path, monkeypatch, ["LCA_Disclosure_Data_FY2020_Q1.xlsx"])
    (downloads / "LCA_Disclosure_Data_FY2020_Q1.xlsx").rename(
        downloads / "LCA_Disclosure_Data_FY2020_Q1 (1).xlsx"
    )
    assert import_dol.main(downloads) == 0
    assert (raw / "lca" / "LCA_Disclosure_Data_FY2020_Q1.xlsx").exists()
