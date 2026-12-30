"""THE SUITE'S DASHBOARD: one run's timing sessions, memory rows and diff verdicts as one standalone page.

    python -m fsla_devtools.results dashboard --out suite.html [--reference LABEL] [--run RUN] [--session S]

Each row shows the median of worker medians, the IQR over individual calls and the memory peak.
Compare like levels within the same session and cell. Failed members show only their error.
"""
from __future__ import annotations

import html
from pathlib import Path

from . import index

_RUNS = "SELECT run, max(utc) FROM timing_members GROUP BY run ORDER BY max(utc) DESC"
_MEMBERS = """SELECT target, run, key, utc, session, member, label, arm, canonical_cell AS cell, level, status, error,
                     git_sha, device, pooled_ms, iqr_ms
              FROM timing_members WHERE run = ? ORDER BY session, cell, label"""
_MEMORY = """SELECT label, arm, canonical_cell AS cell, peak_bytes, peak_reserved_total_bytes
             FROM memory_rows WHERE run = ? AND status = 'ok'"""
_DIFFS = """SELECT target, run, strategy, held, compared, quantities, minimum, canonical_cell AS cell,
                   cell_status, why, quantity,
                   same, quantity_why, ratio, bound_by FROM diff_cells WHERE run = ? ORDER BY target, cell, quantity"""

_STYLE = """
:root { --ink:#1d2330; --muted:#5d6678; --rule:#d9dde5; --ground:#fbfbfc; --band:#eef1f6; --accent:#2f5d9a; }
@media (prefers-color-scheme: dark) { :root { --ink:#e3e7ee; --muted:#9aa3b2; --rule:#343b48; --ground:#161a21;
  --band:#1f2530; --accent:#8fb4e8; } }
body { margin:0; padding:24px 16px; background:var(--ground); color:var(--ink);
       font:14px/1.45 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width:1100px; margin:0 auto; }
h1 { font-size:22px; margin:0 0 4px; } h2 { font-size:17px; margin:28px 0 4px; } h3 { font-size:14px; margin:16px 0 6px; }
p.meta { color:var(--muted); margin:0 0 8px; }
.scroll { overflow-x:auto; }
table { border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums; }
th, td { text-align:left; padding:4px 10px; border-bottom:1px solid var(--rule); white-space:nowrap; }
th { color:var(--muted); font-weight:600; }
td.num { text-align:right; } tr.reference td { background:var(--band); }
code { font:12px ui-monospace, SFMono-Regular, Menlo, monospace; color:var(--accent); }
"""


def _mb(value) -> str:
    return "" if value is None else f"{value / 1e6:.1f}"


def _ms(value) -> str:
    return "" if value is None else f"{value:.4f}"


def render(root: Path | str | None = None, *, reference: str | None = None, run: str | None = None,
           session: str | None = None) -> str:
    runs = index.query(_RUNS, root=root)[1]
    run = run or (runs[0][0] if runs else None)
    columns, rows = index.query(_MEMBERS, (run,), root=root)
    members = [dict(zip(columns, row, strict=True)) for row in rows if session is None or row[4] == session]
    _, memory = index.query(_MEMORY, (run,), root=root)
    peaks = {(label, arm, cell): (peak, reserved) for label, arm, cell, peak, reserved in memory}
    sessions: dict[tuple, list[dict]] = {}
    for m in members:
        sessions.setdefault((m["session"], m["target"], m["key"], m["run"]), []).append(m)

    out = ["<title>FSLA suite</title>", f"<style>{_STYLE}</style>", "<main>", "<h1>FSLA measurement suite</h1>",
           f"<p class='meta'>run <code>{html.escape(run or 'none')}</code> &middot; {len(sessions)} session(s); "
           f"ratios to <code>{html.escape(reference or 'no reference')}</code>. Latency is comparable only within one "
           "session.</p>"]
    for (name, _target, key, _srun), ms in sorted(sessions.items()):
        out.append(f"<h2>{html.escape(name or '')}</h2><p class='meta'>{html.escape(ms[0]['utc'])} &middot; "
                   f"{html.escape(ms[0]['device'] or '')} &middot; <code>{html.escape(key[:12])}</code></p>")
        out.append("<div class='scroll'><table><tr><th>label</th><th>arm</th><th>level</th><th>cell</th><th>median ms</th>"
                   "<th>call IQR ms</th><th>ratio to reference</th><th>peak MB</th><th>reserved MB</th><th>commit</th></tr>")
        refs = {(m["arm"], m["cell"]): m for m in ms if m["label"] == reference and m["status"] == "ok"}
        for m in ms:
            base = refs.get((m["arm"], m["cell"]))
            measured = m["status"] == "ok" and m["pooled_ms"] is not None
            ratio = None
            if (base is not None and base is not m and measured and m["level"] == base["level"]
                    and base["pooled_ms"]):
                ratio = m["pooled_ms"] / base["pooled_ms"]
            allocated, reserved = peaks.get((m["label"], m["arm"], m["cell"]), (None, None))
            median = _ms(m["pooled_ms"]) if measured else html.escape(m["status"] or "")
            spread = _ms(m["iqr_ms"]) if measured else html.escape((m["error"] or "")[:60])
            out.append(f"<tr class='{'reference' if base is m else ''}'><td>{html.escape(m['label'])}</td>"
                       f"<td>{html.escape(m['arm'])}</td><td>{html.escape(m['level'] or '')}</td>"
                       f"<td>{html.escape(m['cell'] or '')}</td>"
                       f"<td class='num'>{median}</td><td class='num'>{spread}</td>"
                       f"<td class='num'>{'' if ratio is None else f'{ratio:.3f}'}</td>"
                       f"<td class='num'>{_mb(allocated)}</td><td class='num'>{_mb(reserved)}</td>"
                       f"<td><code>{html.escape((m['git_sha'] or '')[:8])}</code></td></tr>")
        out.append("</table></div>")
    out += _diff_sections(root, run)
    out.append("</main>")
    return "\n".join(out) + "\n"


def _fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4g}"
    return html.escape(str(value))


def _diff_sections(root, run: str | None) -> list[str]:
    """One table per stored diff: the claim and whether it held, then every cell that was refused, unusable or
    differed, with the worst slot -- a diff stores verdicts, and this shows exactly those."""
    if run is None:
        return []
    columns, rows = index.query(_DIFFS, (run,), root=root)
    verdicts = [dict(zip(columns, r, strict=True)) for r in rows]
    out = []
    for target in sorted({v["target"] for v in verdicts}):
        mine = [v for v in verdicts if v["target"] == target]
        head = mine[0]
        held = "HELD" if head["held"] else "DID NOT HOLD"
        out.append(f"<h2>diff <code>{html.escape(target)}</code></h2><p class='meta'>{html.escape(head['strategy'])}, "
                   f"<b>{held}</b> &middot; {head['compared']} cell(s) compared, "
                   f"{head['quantities']} quantities (minimum {head['minimum']})</p>")
        shown = [v for v in mine if v["cell_status"] != "ok" or not v["same"]]
        if not shown:
            out.append("<p class='meta'>every cell and quantity the same</p>")
            continue
        out.append("<div class='scroll'><table><tr><th>cell</th><th>status</th><th>quantity</th><th>same</th>"
                   "<th>error / allowance</th><th>bound by</th><th>why</th></tr>")
        for v in shown:
            why = v["why"] or v["quantity_why"] or ""
            out.append(f"<tr><td>{html.escape(v['cell'])}</td><td>{html.escape(v['cell_status'])}</td>"
                       f"<td>{html.escape(v['quantity'] or '')}</td><td>{'' if v['same'] is None else int(v['same'])}</td>"
                       f"<td class='num'>{_fmt(v['ratio'])}</td><td>{html.escape(v['bound_by'] or '')}</td>"
                       f"<td>{html.escape(str(why)[:90])}</td></tr>")
        out.append("</table></div>")
    return out


def write(out: Path | str, root: Path | str | None = None, **reading) -> dict:
    page = render(root, **reading)
    Path(out).write_text(page)
    return {"out": str(out), "bytes": len(page)}


__all__ = ["render", "write"]
