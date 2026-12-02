"""Excel and standalone HTML report generation."""
from __future__ import annotations

import base64
import html
import io
from datetime import datetime
from pathlib import Path
from typing import List

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from config.settings import APP_NAME, APP_VERSION
from core.issue_manager import CSV_HEADER, issue_row
from core.statistics import build_figures, compute_statistics, stats_summary_rows
from models.dataset import Dataset
from models.issue import Severity


def _issue_df(issues) -> pd.DataFrame:
    rows = [issue_row(i)[1:] for i in sorted(issues, key=lambda x: (x.severity.rank, x.image_name))]
    return pd.DataFrame(rows, columns=CSV_HEADER[1:])


def _dup_df(dataset: Dataset) -> pd.DataFrame:
    rows = []
    for gi, g in enumerate(dataset.duplicates, 1):
        for p in g.paths:
            rows.append([gi, g.kind, g.distance if g.kind == "near" else "", p,
                         "excluded" if p in dataset.duplicate_excluded else ""])
    return pd.DataFrame(rows, columns=["Group", "Type", "Hamming distance", "Image path", "Marked"])


def _summary_rows(dataset: Dataset, stats: dict) -> List[tuple]:
    c = dataset.counts()
    rows = [
        ("Report generated", datetime.now().strftime("%Y-%m-%d %H:%M")),
        ("Dataset path", str(dataset.root)),
        ("Total images", stats["total_images"]),
        ("Total annotations", stats["total_annotations"]),
        ("Total errors", c[Severity.ERROR]),
        ("Total warnings", c[Severity.WARNING]),
        ("Info items", c[Severity.INFO]),
        ("Dataset format", dataset.fmt + (" (mixed)" if dataset.fmt_mixed else "")),
        ("Classes", stats["num_classes"]),
    ]
    rows += [(f"Images in '{s}'", n) for s, n in stats["per_split"].items()]
    return rows


def generate_excel(dataset: Dataset, path: str | Path, stats: dict | None = None) -> None:
    stats = stats or compute_statistics(dataset)
    file_issues = [i for i in dataset.issues if i.category == "file"]
    ann_issues = [i for i in dataset.issues if i.category == "annotation"]
    sheets = {
        "Summary": pd.DataFrame(_summary_rows(dataset, stats), columns=["Metric", "Value"]),
        "File Issues": _issue_df(file_issues),
        "Annotation Issues": _issue_df(ann_issues),
        "Duplicate Images": _dup_df(dataset),
        "Class Statistics": stats["class_df"],
        "Dataset Statistics": pd.DataFrame(
            stats_summary_rows(stats) + [(f"Resolution {k}", v) for k, v in list(stats["resolutions"].items())[:50]],
            columns=["Metric", "Value"]),
    }
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="2F5D8A")
                cell.alignment = Alignment(vertical="center")
            ws.freeze_panes = "A2"
            for ci, col in enumerate(df.columns, 1):
                width = max([len(str(col))] + [len(str(v)) for v in df[col].head(500)]) + 3
                ws.column_dimensions[get_column_letter(ci)].width = min(max(width, 10), 80)
            if len(df) and len(df.columns) > 1:
                ws.auto_filter.ref = ws.dimensions
            if name.endswith("Issues") and "Severity" in df.columns:
                sc = list(df.columns).index("Severity") + 1
                for row in ws.iter_rows(min_row=2, min_col=sc, max_col=sc):
                    cell = row[0]
                    color = {"ERROR": "F8D7DA", "WARNING": "FFF3CD", "INFO": "D9EAF7"}.get(str(cell.value))
                    if color:
                        cell.fill = PatternFill("solid", fgColor=color)


def _fig_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    return base64.b64encode(buf.getvalue()).decode()


def generate_html(dataset: Dataset, path: str | Path, stats: dict | None = None,
                  max_issues: int = 5000) -> None:
    stats = stats or compute_statistics(dataset)
    esc = html.escape
    c = dataset.counts()
    figs = build_figures(stats, dark=False)

    def table(headers, rows) -> str:
        h = "".join(f"<th>{esc(str(x))}</th>" for x in headers)
        b = "".join("<tr>" + "".join(f"<td>{esc(str(x))}</td>" for x in r) + "</tr>" for r in rows)
        return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"

    issues = sorted(dataset.issues, key=lambda x: (x.severity.rank, x.image_name))
    type_counts = {}
    for i in issues:
        type_counts[(i.severity.value, i.issue_type)] = type_counts.get((i.severity.value, i.issue_type), 0) + 1
    rows = [(i.severity.value, i.image_name, i.split, i.issue_type, i.description,
             i.line_number or "", "" if i.class_id is None else i.class_id) for i in issues[:max_issues]]
    cls_rows = [(r.class_id, r.class_name, r.annotations, r.images) for r in stats["class_df"].itertuples()]
    dup_rows = [(gi, g.kind, p) for gi, g in enumerate(dataset.duplicates, 1) for p in g.paths]
    charts = "".join(f"<figure><img alt='{esc(t)}' src='data:image/png;base64,{_fig_b64(f)}'/></figure>"
                     for t, f in figs.items())
    css = """body{font-family:Segoe UI,Arial,sans-serif;margin:0;background:#f4f6f9;color:#222}
    header{background:#23272e;color:#fff;padding:22px 36px}main{padding:24px 36px;max-width:1300px;margin:auto}
    .cards{display:flex;gap:14px;flex-wrap:wrap}.card{background:#fff;border-radius:10px;padding:14px 20px;
    min-width:150px;box-shadow:0 1px 3px #0002}.card b{display:block;font-size:26px}
    .err b{color:#c0392b}.warn b{color:#b9770e}table{border-collapse:collapse;width:100%;background:#fff;
    font-size:13px;margin:10px 0 24px}th{background:#2f5d8a;color:#fff;text-align:left}th,td{padding:6px 10px;
    border-bottom:1px solid #e3e6ea;word-break:break-all}h2{margin-top:32px}figure{display:inline-block;margin:6px}
    img{max-width:560px;border-radius:8px;background:#fff}"""
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Dataset report - {esc(dataset.name)}</title>
<style>{css}</style></head><body>
<header><h1 style="margin:0">{esc(APP_NAME)} - Validation report</h1>
<div>{esc(dataset.name)} &middot; {esc(str(dataset.root))} &middot; {datetime.now():%Y-%m-%d %H:%M} &middot; v{APP_VERSION}</div></header><main>
<h2>Dataset summary</h2><div class="cards">
<div class="card">Images<b>{stats['total_images']}</b></div><div class="card">Annotations<b>{stats['total_annotations']}</b></div>
<div class="card">Classes<b>{stats['num_classes']}</b></div><div class="card">Format<b style="font-size:18px">{esc(dataset.fmt)}{' (mixed)' if dataset.fmt_mixed else ''}</b></div>
<div class="card err">Errors<b>{c[Severity.ERROR]}</b></div><div class="card warn">Warnings<b>{c[Severity.WARNING]}</b></div>
<div class="card">Info<b>{c[Severity.INFO]}</b></div></div>
<h2>Dataset split distribution</h2>{table(['Split','Images'], list(stats['per_split'].items()))}
<h2>Validation results</h2>{table(['Severity','Issue type','Count'], [(s, t, n) for (s, t), n in sorted(type_counts.items())]) if type_counts else '<p>No issues found.</p>'}
<h2>Class distribution</h2>{table(['ID','Class','Annotations','Images'], cls_rows)}
<h2>Charts</h2>{charts or '<p>No chart data available.</p>'}
<h2>Duplicate images</h2>{table(['Group','Type','Image'], dup_rows) if dup_rows else '<p>No duplicates detected (or duplicate detection was not run).</p>'}
<h2>Detected issues</h2>{table(['Severity','Image','Split','Type','Description','Line','Class'], rows) if rows else '<p>No issues.</p>'}
{f'<p>Showing the first {max_issues} of {len(issues)} issues. Export the CSV for the full list.</p>' if len(issues) > max_issues else ''}
</main></body></html>"""
    Path(path).write_text(doc, encoding="utf-8")
