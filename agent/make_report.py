"""Write reports/<experiment-id>.html from a small JSON spec, the compare.py output and diagnose.py outputs.

usage: python -I agent/make_report.py reports/specs/<id>.json
Run it twice per experiment: when planned (spec has no "compare"), and again when results are in.
The page is self-contained (inline SVG and CSS, no scripts, no external files), so it opens anywhere.

Spec fields (all text is yours, in plain words):
  id, title, date, status (planned | running | done), parent (previous revision: commit and report id)
  changes: [{what, where}]            what was added, removed or modified, and in which files/configs
  why: str                            the failure it targets, with numbers
  targets: [{category, count_before, examples: [item ids]}]
  expected: str                       predicted effect and how it could fail
  pipeline_before / pipeline_after: [str]   one box per stage; boxes that differ are highlighted
  compare: path to compare.py --json output     (after the run)
  extra: [paths to paired.py --json outputs]    (EVS, failure counts, hallucinated words per minute, ...)
  failures_before / failures_after: paths to {category: count} JSON from your failure tagger (DS-04);
                                      without them the diagnose.py issue counts are drawn
  diag_before / diag_after: paths to diagnose.py --json output (after the run)
  tables: [{title, header: [str], rows: [[cell]]}]   extra tables (audit counts and the like)
  curves: [{title, x_label, x: [..], series: [{name, y: [..], lo?: [..], hi?: [..]}], note}]   sweep plots;
          without a top-level x, each series carries its own numeric x (and optional labels): a scatter, for
          quality-latency curves
  cases: [{id, time, heard, asr, mt, should, after}]   failure cases read by hand, before and after
  result: str, decision: kept | reverted | inconclusive, next: str
"""
import html
import json
import sys
from pathlib import Path

LOWER_IS_BETTER = {"wer", "cer", "laal_ms", "laal_ca_ms", "yaal_ms", "yaal_ca_ms", "longyaal_ms",
                   "longyaal_ca_ms", "avg_fsl_sec", "token_emission_ms", "token_emission_ca_ms"}
CSS = """body{font:15px/1.5 system-ui,sans-serif;max-width:980px;margin:2rem auto;padding:0 1rem;color:#1d1d1f}
h1{font-size:1.5rem;margin-bottom:.2rem}h2{font-size:1.15rem;margin-top:2rem;border-bottom:1px solid #ddd}
.meta{color:#666}table{border-collapse:collapse;width:100%;margin:.5rem 0}td,th{border:1px solid #ddd;
padding:.3rem .5rem;text-align:left;vertical-align:top}th{background:#f5f5f7}.better{color:#0a7d32}
.worse{color:#b3261e}.case{border:1px solid #ddd;border-radius:6px;padding:.6rem .8rem;margin:.6rem 0}
.case b{display:inline-block;min-width:5.5rem}.tag{display:inline-block;padding:0 .5rem;border-radius:4px;
background:#eef;font-size:.85rem}code{background:#f5f5f7;padding:0 .25rem}"""


def esc(x) -> str:
    return html.escape("" if x is None else str(x))


def load(path):
    return json.loads(Path(path).read_text()) if path and Path(path).exists() else None


def pipeline_svg(before: list[str], after: list[str]) -> str:
    rows = [("before", before or []), ("after", after or before or [])]
    n = max(len(r) for _, r in rows) or 1
    w, bw, bh, gap = 960, (960 - 90) / n - 14, 46, 14
    parts = [f'<svg viewBox="0 0 {w} 150" width="100%" role="img" aria-label="pipeline before and after">',
             '<defs><marker id="a" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">'
             '<path d="M0,0 L8,4 L0,8 z" fill="#888"/></marker></defs>']
    for r, (label, boxes) in enumerate(rows):
        y = 12 + r * 70
        parts.append(f'<text x="0" y="{y + 28}" font-size="13" fill="#666">{label}</text>')
        other = rows[1 - r][1]
        for i, box in enumerate(boxes):
            x = 80 + i * (bw + gap)
            changed = box not in other
            fill, stroke = ("#fff4d6", "#d08a00") if changed else ("#f5f5f7", "#bbb")
            parts.append(f'<rect x="{x:.0f}" y="{y}" width="{bw:.0f}" height="{bh}" rx="6" fill="{fill}" '
                         f'stroke="{stroke}" stroke-width="{2 if changed else 1}"/>')
            parts.append(f'<foreignObject x="{x + 4:.0f}" y="{y + 3}" width="{bw - 8:.0f}" height="{bh - 6}">'
                         f'<div xmlns="http://www.w3.org/1999/xhtml" style="font-size:11px;line-height:1.2;'
                         f'text-align:center">{esc(box)}</div></foreignObject>')
            if i:
                parts.append(f'<line x1="{x - gap:.0f}" y1="{y + bh / 2}" x2="{x - 2:.0f}" y2="{y + bh / 2}" '
                             f'stroke="#888" marker-end="url(#a)"/>')
    parts.append("</svg>")
    return "".join(parts)


def forest_svg(metrics: dict) -> str:
    rows = [(m, v) for m, v in metrics.items() if v.get("ci95")]
    if not rows:
        return ""
    h = 34 * len(rows) + 30
    parts = [f'<svg viewBox="0 0 960 {h}" width="100%" role="img" aria-label="change with 95% interval">',
             '<line x1="620" y1="10" x2="620" y2="%d" stroke="#999" stroke-dasharray="3,3"/>' % (h - 18),
             f'<text x="620" y="{h - 4}" font-size="11" text-anchor="middle" fill="#666">no change</text>']
    for i, (m, v) in enumerate(rows):
        y = 26 + i * 34
        lo, hi = v["ci95"]
        sign = -1 if (m in LOWER_IS_BETTER or v.get("direction") == "lower is better") else 1   # draw "better" to the right for every metric
        a, b, d = sign * lo, sign * hi, sign * v["delta"]
        scale = 300 / max(abs(a), abs(b), abs(d), 1e-9)
        color = {"better": "#0a7d32", "worse": "#b3261e"}.get(v["verdict"], "#666")
        x1, x2, xd = 620 + min(a, b) * scale * 0.95, 620 + max(a, b) * scale * 0.95, 620 + d * scale * 0.95
        parts.append(f'<text x="0" y="{y + 4}" font-size="13">{esc(m)}</text>')
        parts.append(f'<text x="200" y="{y + 4}" font-size="12" fill="#666">{v["delta"]:+.4g} '
                     f'[{lo:+.3g}, {hi:+.3g}] n={v["n"]}</text>')
        parts.append(f'<line x1="{x1:.0f}" y1="{y}" x2="{x2:.0f}" y2="{y}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<circle cx="{xd:.0f}" cy="{y}" r="5" fill="{color}"/>')
    parts.append(f'<text x="940" y="12" font-size="11" text-anchor="end" fill="#666">better →</text></svg>')
    return "".join(parts)


def issues_svg(before: dict | None, after: dict | None, tagged: bool = False) -> str:
    if not before:
        return ""
    if tagged:
        b, a = dict(before), dict(after or {})
    else:
        b = {k: v["count"] for k, v in (before.get("issues") or {}).items()}
        a = {k: v["count"] for k, v in ((after or {}).get("issues") or {}).items()}
    keys = sorted(set(b) | set(a), key=lambda k: -b.get(k, 0))
    if not keys:
        return ""
    top = max([*b.values(), *a.values(), 1])
    h = 30 * len(keys) + 20
    parts = [f'<svg viewBox="0 0 960 {h}" width="100%" role="img" aria-label="failure counts before and after">']
    for i, k in enumerate(keys):
        y = 10 + i * 30
        parts.append(f'<text x="0" y="{y + 12}" font-size="12">{esc(k)}</text>')
        for j, (val, col) in enumerate(((b.get(k, 0), "#bbb"), (a.get(k, 0) if after else None, "#4a6fd6"))):
            if val is None:
                continue
            wbar = 600 * val / top
            parts.append(f'<rect x="300" y="{y + j * 11}" width="{wbar:.0f}" height="10" fill="{col}"/>')
            parts.append(f'<text x="{306 + wbar:.0f}" y="{y + j * 11 + 9}" font-size="10">{val}</text>')
    parts.append("</svg><p class='meta'>grey: before, blue: after</p>")
    return "".join(parts)


def scatter_svg(c: dict) -> str:
    series = c["series"]
    xv = [x for se in series for x in se["x"]]
    yv = [v for se in series for k in ("y", "lo", "hi") for v in (se.get(k) or []) if v is not None]
    x0, x1 = min(xv), max(xv)
    y0, y1 = min(yv), max(yv)
    xp, yp = (x1 - x0) * 0.08 or 1, (y1 - y0) * 0.1 or 1
    x0, x1, y0, y1 = x0 - xp, x1 + xp, y0 - yp, y1 + yp
    w, h, l, r, t, b = 460, 240, 60, 20, 20, 40
    px = lambda x: l + (w - l - r) * (x - x0) / (x1 - x0)
    py = lambda v: t + (h - t - b) * (1 - (v - y0) / (y1 - y0))
    colors = ["#2a6fdb", "#d9822b", "#0a7d32", "#b3261e"]
    parts = [f'<svg viewBox="0 0 {w} {h}" width="48%" role="img" aria-label="{esc(c.get("title"))}">',
             f'<line x1="{l}" y1="{h - b}" x2="{w - r}" y2="{h - b}" stroke="#999"/>',
             f'<line x1="{l}" y1="{t}" x2="{l}" y2="{h - b}" stroke="#999"/>']
    for v in (x0 + xp, (x0 + x1) / 2, x1 - xp):
        parts.append(f'<text x="{px(v):.0f}" y="{h - b + 16}" font-size="10" text-anchor="middle">{v:.4g}</text>')
    for v in (y0 + yp, (y0 + y1) / 2, y1 - yp):
        parts.append(f'<text x="{l - 6}" y="{py(v) + 4:.0f}" font-size="10" text-anchor="end">{v:.3g}</text>')
    parts.append(f'<text x="{(l + w - r) / 2:.0f}" y="{h - 6}" font-size="11" text-anchor="middle">{esc(c.get("x_label"))}</text>')
    parts.append(f'<text x="12" y="{(t + h - b) / 2:.0f}" font-size="11" text-anchor="middle" transform="rotate(-90 12 {(t + h - b) / 2:.0f})">{esc(c.get("y_label", ""))}</text>')
    for k, se in enumerate(series):
        col = colors[k % len(colors)]
        pts = [(px(x), py(v)) for x, v in zip(se["x"], se["y"]) if v is not None]
        parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" points="{" ".join(f"{a:.0f},{b_:.0f}" for a, b_ in pts)}"/>')
        for i, (x, v) in enumerate(zip(se["x"], se["y"])):
            if v is None:
                continue
            if se.get("lo") and se["lo"][i] is not None:
                parts.append(f'<line x1="{px(x):.0f}" y1="{py(se["lo"][i]):.0f}" x2="{px(x):.0f}" y2="{py(se["hi"][i]):.0f}" stroke="{col}" opacity=".5"/>')
            parts.append(f'<circle cx="{px(x):.0f}" cy="{py(v):.0f}" r="3.5" fill="{col}"/>')
            if se.get("labels"):
                parts.append(f'<text x="{px(x) + 5:.0f}" y="{py(v) - 5:.0f}" font-size="9" fill="{col}">{esc(se["labels"][i])}</text>')
        parts.append(f'<text x="{w - r}" y="{t + 12 * (k + 1)}" font-size="11" text-anchor="end" fill="{col}">{esc(se["name"])}</text>')
    parts.append("</svg>")
    return "".join(parts)


def curve_svg(c: dict) -> str:
    if "x" not in c:
        return scatter_svg(c)
    xs, series = c["x"], c["series"]
    vals = [v for se in series for k in ("y", "lo", "hi") for v in (se.get(k) or []) if v is not None]
    lo_v, hi_v = min(vals), max(vals)
    pad = (hi_v - lo_v) * 0.1 or 1
    lo_v, hi_v = lo_v - pad, hi_v + pad
    w, h, l, r, t, b = 460, 220, 60, 20, 20, 40
    px = lambda i: l + (w - l - r) * (i / max(1, len(xs) - 1))
    py = lambda v: t + (h - t - b) * (1 - (v - lo_v) / (hi_v - lo_v))
    colors = ["#2a6fdb", "#d9822b", "#0a7d32", "#b3261e"]
    parts = [f'<svg viewBox="0 0 {w} {h}" width="48%" role="img" aria-label="{esc(c.get("title"))}">',
             f'<line x1="{l}" y1="{h - b}" x2="{w - r}" y2="{h - b}" stroke="#999"/>',
             f'<line x1="{l}" y1="{t}" x2="{l}" y2="{h - b}" stroke="#999"/>']
    for i, x in enumerate(xs):
        parts.append(f'<text x="{px(i):.0f}" y="{h - b + 16}" font-size="11" text-anchor="middle">{esc(x)}</text>')
    for v in (lo_v + pad, (lo_v + hi_v) / 2, hi_v - pad):
        parts.append(f'<text x="{l - 6}" y="{py(v) + 4:.0f}" font-size="10" text-anchor="end">{v:.3g}</text>')
    parts.append(f'<text x="{(l + w - r) / 2:.0f}" y="{h - 6}" font-size="11" text-anchor="middle">{esc(c.get("x_label"))}</text>')
    for k, se in enumerate(series):
        col = colors[k % len(colors)]
        pts = [(px(i), py(v)) for i, v in enumerate(se["y"]) if v is not None]
        parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" points="{" ".join(f"{a:.0f},{b_:.0f}" for a, b_ in pts)}"/>')
        for i, v in enumerate(se["y"]):
            if v is None:
                continue
            if se.get("lo") and se["lo"][i] is not None:
                parts.append(f'<line x1="{px(i):.0f}" y1="{py(se["lo"][i]):.0f}" x2="{px(i):.0f}" y2="{py(se["hi"][i]):.0f}" stroke="{col}" opacity=".5"/>')
            parts.append(f'<circle cx="{px(i):.0f}" cy="{py(v):.0f}" r="3.5" fill="{col}"/>')
        parts.append(f'<text x="{w - r}" y="{t + 12 * (k + 1)}" font-size="11" text-anchor="end" fill="{col}">{esc(se["name"])}</text>')
    parts.append("</svg>")
    return "".join(parts)


def main() -> None:
    spec_path = Path(sys.argv[1])
    s = json.loads(spec_path.read_text())
    cmp_, db, da = load(s.get("compare")), load(s.get("diag_before")), load(s.get("diag_after"))
    fb, fa = load(s.get("failures_before")), load(s.get("failures_after"))
    if cmp_:
        for path in s.get("extra", []):
            e = load(path)
            if e:
                cmp_["metrics"][e["metric"]] = {"delta": e["delta"], "ci95": e["ci95"], "verdict": e["verdict"],
                                                "n": e["units"], "direction": e["direction"]}
    out = [f"<!doctype html><html lang='en'><meta charset='utf-8'><title>{esc(s['id'])}: {esc(s['title'])}</title>",
           f"<style>{CSS}</style><h1>{esc(s['id'])}: {esc(s['title'])}</h1>",
           f"<p class='meta'>{esc(s.get('date'))} · status: <span class='tag'>{esc(s.get('status'))}</span> · "
           f"previous revision: {esc(s.get('parent'))}"
           + (f" · decision: <span class='tag'>{esc(s['decision'])}</span>" if s.get("decision") else "") + "</p>",
           "<h2>What changed since the previous revision</h2><table><tr><th>Change</th><th>Where</th></tr>"]
    out += [f"<tr><td>{esc(c.get('what'))}</td><td><code>{esc(c.get('where'))}</code></td></tr>"
            for c in s.get("changes", [])]
    out.append("</table>" + pipeline_svg(s.get("pipeline_before"), s.get("pipeline_after")))
    out.append(f"<h2>Why</h2><p>{esc(s.get('why'))}</p>")
    if s.get("targets"):
        out.append("<table><tr><th>Failure targeted</th><th>Cases before</th><th>Examples</th></tr>")
        out += [f"<tr><td>{esc(t['category'])}</td><td>{esc(t.get('count_before'))}</td>"
                f"<td>{esc(', '.join(t.get('examples', [])))}</td></tr>" for t in s["targets"]]
        out.append("</table>")
    out.append(f"<h2>Expected result</h2><p>{esc(s.get('expected'))}</p>")
    out.append("<h2>Results</h2>")
    if not cmp_:
        out.append("<p class='meta'>Not run yet.</p>")
    else:
        out.append(f"<p class='meta'>base: <code>{esc(cmp_['base'])}</code><br>candidate: "
                   f"<code>{esc(cmp_['cand'])}</code></p>" + forest_svg(cmp_["metrics"]))
        out.append("<table><tr><th>Metric</th><th>Change</th><th>95% interval</th><th>Verdict</th></tr>")
        for m, v in cmp_["metrics"].items():
            out.append(f"<tr><td>{esc(m)}</td><td>{v['delta']:+.4g}</td><td>[{v['ci95'][0]:+.4g}, "
                       f"{v['ci95'][1]:+.4g}]</td><td class='{esc(v['verdict'])}'>{esc(v['verdict'])}</td></tr>")
        out.append("</table><table><tr><th>Guard</th><th>Base</th><th>Candidate</th></tr>")
        out += [f"<tr><td>{esc(k)}</td><td>{esc(json.dumps(v[0], ensure_ascii=False))}</td>"
                f"<td>{esc(json.dumps(v[1], ensure_ascii=False))}</td></tr>" for k, v in cmp_["guards"].items()]
        out.append("</table>")
    if fb:
        out.append("<h2>Failure cases by category</h2>" + issues_svg(fb, fa, tagged=True))
    elif db:
        out.append("<h2>Failure cases by category</h2>" + issues_svg(db, da))
    if s.get("curves"):
        out.append("<h2>Sweep curves</h2><div>" + "".join(curve_svg(c) for c in s["curves"]) + "</div>"
                   + "".join(f"<p class='meta'>{esc(c.get('title'))}: {esc(c.get('note', ''))}</p>" for c in s["curves"]))
    for t in s.get("tables", []):
        out.append(f"<h2>{esc(t.get('title'))}</h2><table><tr>"
                   + "".join(f"<th>{esc(h)}</th>" for h in t.get("header", [])) + "</tr>")
        out += ["<tr>" + "".join(f"<td>{esc(c)}</td>" for c in row) + "</tr>" for row in t.get("rows", [])]
        out.append("</table>")
    for c in s.get("cases", []):
        out.append("<div class='case'>" + "".join(
            f"<div><b>{label}</b> {esc(c.get(key))}</div>" for label, key in
            (("Item", "id"), ("Time", "time"), ("Heard", "heard"), ("ASR", "asr"), ("Translation", "mt"),
             ("Should be", "should"), ("After", "after")) if c.get(key)) + "</div>")
    for label, key in (("Conclusion", "result"), ("Next", "next")):
        if s.get(key):
            out.append(f"<h2>{label}</h2><p>{esc(s[key])}</p>")
    dest = Path("reports") / f"{s['id']}.html"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text("\n".join(out), encoding="utf-8")
    print(dest)


if __name__ == "__main__":
    main()
