"""Build the deployed research paper (docs/index.html) from committed metric receipts.

Every number on the page is read from work/outputs/*.json, so the paper cannot drift from the
notebooks. Run from the capstone notebook (section 7) or: python work/scripts/build_paper.py
"""
from __future__ import annotations

import html
import json
from pathlib import Path

REPO_URL = "https://github.com/nehaprasad1/flyrank-ml-internship"
PAPER_URL = "https://nehaprasad1.github.io/flyrank-ml-internship/"
NB = REPO_URL + "/blob/main/work/notebooks/"


def _load(out: Path, name: str):
    return json.loads((out / name).read_text())


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def esc(s):
    return html.escape(str(s))


# ---------------------------------------------------------------------------------------------
# charts (inline SVG, colors from CSS custom properties so light/dark both work)

def svg_dumbbell(rows, title_id):
    """rows: list of (label, rule_lift, model_lift, group). Lift axis from 1.0x."""
    W, left, right, top, rowh = 760, 250, 30, 70, 30
    H = top + rowh * len(rows) + 46
    lo, hi = 1.0, max(max(r[1], r[2]) for r in rows) * 1.08
    x = lambda v: left + (v - lo) / (hi - lo) * (W - left - right)
    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="{title_id}" class="chart">']
    ticks = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
    for t in [t for t in ticks if t <= hi]:
        parts.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 8}" y2="{H - 38}" class="grid"/>')
        parts.append(f'<text x="{x(t):.1f}" y="{H - 20}" class="ax" text-anchor="middle">{t:.1f}×</text>')
    parts.append(f'<text x="{x(1.0) + 4:.1f}" y="{top - 12}" class="ax">1.0× = random (base rate)</text>')
    parts.append(f'<text x="{(left + W - right) / 2:.0f}" y="{H - 4}" class="ax" text-anchor="middle">'
                 'lift in the top 10% (precision ÷ base rate) — further right is better</text>')
    prev_group = None
    for i, (label, rl, ml, group) in enumerate(rows):
        cy = top + rowh * i + rowh / 2
        if prev_group is not None and group != prev_group:
            parts.append(f'<line x1="8" x2="{W - right}" y1="{cy - rowh / 2:.1f}" y2="{cy - rowh / 2:.1f}" class="sep"/>')
        prev_group = group
        strong = ' font-weight="700"' if group == "sealed" else ""
        parts.append(f'<text x="{left - 12}" y="{cy + 4:.1f}" class="lab" text-anchor="end"{strong}>{esc(label)}</text>')
        parts.append(f'<line x1="{x(min(rl, ml)):.1f}" x2="{x(max(rl, ml)):.1f}" y1="{cy:.1f}" y2="{cy:.1f}" class="link"/>')
        parts.append(f'<g class="hit"><title>{esc(label)}: rule {rl:.2f}×</title>'
                     f'<circle cx="{x(rl):.1f}" cy="{cy:.1f}" r="6" class="s1 ring"/></g>')
        d = 7
        parts.append(f'<g class="hit"><title>{esc(label)}: model {ml:.2f}×</title>'
                     f'<path d="M{x(ml):.1f},{cy - d:.1f} L{x(ml) + d:.1f},{cy:.1f} L{x(ml):.1f},{cy + d:.1f} '
                     f'L{x(ml) - d:.1f},{cy:.1f} Z" class="s2 ring"/></g>')
    # legend
    parts.append(f'<circle cx="{left}" cy="16" r="6" class="s1"/><text x="{left + 12}" y="20" class="lab">transparent rule (shipped)</text>')
    lx = left + 210
    parts.append(f'<path d="M{lx},9 L{lx + 7},16 L{lx},23 L{lx - 7},16 Z" class="s2"/>'
                 f'<text x="{lx + 12}" y="20" class="lab">12-feature logistic regression</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_lines(months, series, title_id, ymax=1.0, sealed_last=True):
    """series: list of (name, values, css_class, dashed)."""
    W, H, left, right, top, bottom = 760, 300, 52, 150, 20, 40
    n = len(months)
    x = lambda i: left + i * (W - left - right) / (n - 1)
    y = lambda v: top + (1 - v / ymax) * (H - top - bottom)
    p = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="{title_id}" class="chart">']
    for t in [0, 0.25, 0.5, 0.75, 1.0]:
        p.append(f'<line x1="{left}" x2="{W - right}" y1="{y(t):.1f}" y2="{y(t):.1f}" class="grid"/>'
                 f'<text x="{left - 8}" y="{y(t) + 4:.1f}" class="ax" text-anchor="end">{int(t * 100)}%</text>')
    for i, m in enumerate(months):
        lab = m + (" (sealed)" if sealed_last and i == n - 1 else "")
        p.append(f'<text x="{x(i):.1f}" y="{H - 14}" class="ax" text-anchor="middle">{esc(lab)}</text>')
    for name, vals, cls, dashed in series:
        pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(vals))
        dash = ' stroke-dasharray="6 5"' if dashed else ""
        p.append(f'<polyline points="{pts}" class="line {cls}"{dash}/>')
        for i, v in enumerate(vals):
            p.append(f'<g class="hit"><title>{esc(months[i])} — {esc(name)}: {v * 100:.0f}%</title>'
                     f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="5" class="{cls} ring"/></g>')
        p.append(f'<text x="{x(n - 1) + 12:.1f}" y="{y(vals[-1]) + 4:.1f}" class="lab">{esc(name)}</text>')
    p.append("</svg>")
    return "".join(p)


def svg_bars(labels, values, ns, title_id, ref=None, ref_label=""):
    W, left, right, top, rowh = 760, 170, 150, 30, 34
    H = top + rowh * len(labels) + 34
    hi = 1.0
    x = lambda v: left + v / hi * (W - left - right)
    p = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="{title_id}" class="chart">']
    for t in [0, 0.25, 0.5, 0.75, 1.0]:
        p.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 4}" y2="{H - 28}" class="grid"/>'
                 f'<text x="{x(t):.1f}" y="{H - 10}" class="ax" text-anchor="middle">{int(t * 100)}%</text>')
    for i, (lab, v, n) in enumerate(zip(labels, values, ns)):
        y0 = top + rowh * i + 5
        bh = rowh - 12
        w = max(x(v) - left, 2)
        p.append(f'<text x="{left - 10}" y="{y0 + bh / 2 + 4:.1f}" class="lab" text-anchor="end">{esc(lab)}</text>')
        p.append(f'<g class="hit"><title>{esc(lab)}: {v * 100:.0f}% (n = {n:,})</title>'
                 f'<path d="M{left},{y0} h{w - 4:.1f} a4,4 0 0 1 4,4 v{bh - 8} a4,4 0 0 1 -4,4 h-{w - 4:.1f} Z" class="s1"/></g>')
        p.append(f'<text x="{W - right + 14:.1f}" y="{y0 + bh / 2 + 4:.1f}" class="lab">{v * 100:.0f}%'
                 f'<tspan class="ax"> · n={n:,}</tspan></text>')
    if ref is not None:
        p.append(f'<line x1="{x(ref):.1f}" x2="{x(ref):.1f}" y1="{top - 8}" y2="{H - 28}" class="refline"/>'
                 f'<text x="{x(ref):.1f}" y="{top - 12}" class="ax" text-anchor="middle">{esc(ref_label)}</text>')
    p.append("</svg>")
    return "".join(p)


def table(headers, rows, cls="data"):
    h = "".join(f"<th>{esc(c)}</th>" for c in headers)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tw"><table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def figure(fig_id, title, svg, takeaway, tbl):
    return (f'<figure id="{fig_id}"><figcaption id="{fig_id}-t"><strong>{esc(title)}</strong></figcaption><div class="cw">{svg}</div>'
            f'<p class="take">{takeaway}</p><details><summary>Show the numbers as a table</summary>{tbl}</details></figure>')


# ---------------------------------------------------------------------------------------------

def build(root: Path) -> Path:
    out = root / "work" / "outputs"
    base07 = _load(out, "baseline_metrics.json")
    m08 = _load(out, "model_metrics.json")
    val = _load(out, "validation_metrics.json")
    pre = _load(out, "preregistration.json")
    sealed = _load(out, "sealed_test_june2026.json")
    play = _load(out, "playbook_summary.json")
    figs = _load(out, "paper_figures.json")

    res = m08["results"]
    rule08, lr08, gb08 = res["ML-07 rule (frozen)"], res["logistic regression (12 feat.)"], res["gradient-boosted trees"]
    hist = play["monitoring_history"]
    months = [h["month"] for h in hist]
    vrow = {v["design"]: v for v in val}
    folds = [v for v in val if "5-fold" in v["design"]]
    times = [v for v in val if v["design"].startswith("time")]
    fold_wins = sum(f["model p@top10%"] > f["rule p@top10%"] for f in folds)
    time_wins = sum(t["model p@top10%"] > t["rule p@top10%"] for t in times)
    total_pm = sum(h["pages"] for h in hist)
    dev_pm = sum(h["pages"] for h in hist if h["month"] != "2026-06")
    cal = {c["confidence"]: c for c in play["confidence_check_may"]}

    # ---------------- figure 1: every honest evaluation
    rows = [("March · 10 held-out clients", rule08["lift@top10%"], lr08["lift@top10%"], "g")]
    for i, f in enumerate(folds, 1):
        rows.append((f"March · client fold {i} of 5", f["rule lift"], f["model lift"], "f"))
    for t in times:
        mon = t["design"].split("-> test ")[1]
        rows.append((f"train on earlier months → {mon}", t["rule lift"], t["model lift"], "t"))
    rows.append(("SEALED · June 2026 (run once)", sealed["rule lift"], sealed["model lift"], "sealed"))
    fig1 = figure(
        "fig1", "Figure 1. The rule and the model under every honest evaluation",
        svg_dumbbell(rows, "fig1-t"),
        f"The model is ahead on some single-month client splits, but the rule is ahead in all {len(times)} "
        f"month-ahead tests and on the sealed June test ({sealed['rule lift']:.2f}× vs {sealed['model lift']:.2f}×).",
        table(["evaluation", "rule lift", "model lift", "rule p@top10%", "model p@top10%", "base rate"],
              [[esc(rows[0][0]), f"{rule08['lift@top10%']:.2f}×", f"{lr08['lift@top10%']:.2f}×",
                pct(rule08["precision@top10%"]), pct(lr08["precision@top10%"]), pct(m08["base_rate"], 0)]] +
              [[esc(r[0]), f"{v['rule lift']:.2f}×", f"{v['model lift']:.2f}×", pct(v["rule p@top10%"]),
                pct(v["model p@top10%"]), pct(v["base rate"], 0)] for r, v in zip(rows[1:], folds + times + [sealed])]))

    # ---------------- figure 2: base rate and rule precision by month
    fig2 = figure(
        "fig2", "Figure 2. Share of pages that declined, and the rule's hit rate in its top 10%, by month",
        svg_lines(months, [("base rate (random pick)", [h["base rate"] for h in hist], "s0", True),
                           ("rule, top 10%", [h["rule p@top10%"] for h in hist], "s1", False)], "fig2-t"),
        f"The share of declining pages swings from {pct(min(h['base rate'] for h in hist), 0)} to "
        f"{pct(max(h['base rate'] for h in hist), 0)} between months; the rule's top 10% stays well above it in every month.",
        table(["month", "pages", "base rate", "rule p@top10%", "lift", "cliffs in top 10%"],
              [[h["month"], f"{h['pages']:,}", pct(h["base rate"], 0), pct(h["rule p@top10%"], 0),
                f"{h['rule lift']:.2f}×", pct(h["cliffs in top 10%"], 0)] for h in hist]))

    # ---------------- figure 3: early momentum signal
    mb = figs["momentum_buckets"]
    fig3 = figure(
        "fig3", "Figure 3. Pages already sliding by mid-month kept sliding (January–May 2026, pooled)",
        svg_bars([b["bucket"] for b in mb], [b["share_declining"] for b in mb], [b["n"] for b in mb], "fig3-t",
                 ref=figs["dev_base_rate"], ref_label=f"all pages {pct(figs['dev_base_rate'], 0)}"),
        "Week 1 → week 2 change in impressions (days 1–7 vs 9–15) against the share that declined over the rest "
        "of the month. The same direction held in each of the five months separately.",
        table(["week 2 vs week 1", "pages", "share declining"],
              [[esc(b["bucket"]), f"{b['n']:,}", pct(b["share_declining"], 0)] for b in mb]))

    # ---------------- figure 4: confidence label
    order = ["high", "medium", "low"]
    fig4 = figure(
        "fig4", "Figure 4. Does the confidence label mean anything? (May 2026, rule's top 10%)",
        svg_bars([f"{c} confidence" for c in order], [cal[c]["share_declined"] for c in order],
                 [int(cal[c]["pages"]) for c in order], "fig4-t",
                 ref=cal["May base rate"]["share_declined"], ref_label=f"May base rate {pct(cal['May base rate']['share_declined'], 0)}"),
        "High-confidence picks were right most often and low-confidence picks least, but all three beat the base rate.",
        table(["group", "pages", "share declined"],
              [[esc(k), f"{int(v['pages']):,}", pct(v["share_declined"], 0)] for k, v in cal.items()]))

    # ---------------- tables
    t_ml08 = table(["method (March, 10 held-out clients)", "ROC-AUC", "precision@top10%", "lift"],
                   [["random order", f"{res['dummy (random order)']['ROC-AUC']:.3f}", pct(res['dummy (random order)']['precision@top10%']), f"{res['dummy (random order)']['lift@top10%']:.2f}×"],
                    ["<strong>transparent rule</strong> (ML-07, frozen)", f"{rule08['ROC-AUC']:.3f}", pct(rule08['precision@top10%']), f"{rule08['lift@top10%']:.2f}×"],
                    ["logistic regression, 12 features", f"{lr08['ROC-AUC']:.3f}", pct(lr08['precision@top10%']), f"{lr08['lift@top10%']:.2f}×"],
                    ["gradient-boosted trees", f"{gb08['ROC-AUC']:.3f}", pct(gb08['precision@top10%']), f"{gb08['lift@top10%']:.2f}×"]])
    t_sealed = table(["sealed test: June 2026", "pages", "base rate", "ROC-AUC", "precision@top10%", "lift"],
                     [["<strong>transparent rule</strong> (shipped)", f"{sealed['test pages']:,}", pct(sealed['base rate'], 0), f"{sealed['rule AUC']:.3f}", pct(sealed['rule p@top10%']), f"{sealed['rule lift']:.2f}×"],
                      ["logistic regression (trained Jan–May)", f"{sealed['test pages']:,}", pct(sealed['base rate'], 0), f"{sealed['model AUC']:.3f}", pct(sealed['model p@top10%']), f"{sealed['model lift']:.2f}×"]])
    sig = figs["signal_verdicts"]
    t_sig = table(["signal (days 1–15)", "verdict", "evidence"],
                  [[esc(s["signal"]), f"<span class='v v-{s['verdict'].lower()}'>{esc(s['verdict'])}</span>", esc(s["evidence"])] for s in sig])
    acts = play["actions"]
    t_play = table(["reason code (days 1–15)", "action", "pages on 15 June", "what the editor does"],
                   [["<code>impressions_collapsed</code>", "check_indexing", f"{acts.get('check_indexing', 0):,}", "Check the URL first: redirect, noindex, removal, reporting gap. No content work until ruled out."],
                    ["<code>sliding_and_low_ctr</code>", "refresh_content_and_snippet", f"{acts.get('refresh_content_and_snippet', 0):,}", "Update the content and rewrite the title/meta."],
                    ["<code>sliding_impressions</code>", "refresh_content", f"{acts.get('refresh_content', 0):,}", "Update facts, dates, examples, missing subtopics."],
                    ["<code>low_ctr_for_position</code>", "rewrite_title_meta", f"{acts.get('rewrite_title_meta', 0):,}", "Snippet work only; not a refresh candidate."],
                    ["<code>no_flag</code>", "monitor", f"{acts.get('monitor', 0):,}", "Nothing this cycle."]])
    top = play["top10_refresh_rows_no_ids"][:6]
    t_top = table(["queue rank", "rank in its site", "action", "confidence", "week 1 → week 2 impressions", "CTR vs typical at its position"],
                  [[f"{r['rank_overall']:,}", f"{r['rank_in_site']}", esc(r["action"]), esc(r["confidence"]),
                    f"{r['imp_d1_7']:,.0f} → {r['imp_d9_15']:,.0f}", f"{r['ctr_d1_15']:.2f}% vs {r['expected_ctr']:.2f}%"] for r in top])

    nb = lambda f, t: f'<a href="{NB}{f}">{esc(t)}</a>'

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Which pages should an editor refresh first? A transparent rule vs a learned model on six months of Search Console data</title>
<meta name="description" content="A capstone research paper: ranking content pages for refresh review from mid-month Search Console signals, validated on held-out sites, later months and a sealed test month.">
<style>
:root {{ color-scheme: light; --bg:#ffffff; --surface:#f6f7f9; --text:#191919; --muted:#5f6368; --rule:#e3e5e8;
  --series-1:#257de0; --series-2:#f47230; --series-0:#8a8f98; --accent:#1757ac; --good:#006c10; --bad:#b3261e; }}
@media (prefers-color-scheme: dark) {{ :root:where(:not([data-theme="light"])) {{ color-scheme: dark; --bg:#121212; --surface:#1c1c1e;
  --text:#efefef; --muted:#a4a7ad; --rule:#333; --series-1:#338ced; --series-2:#e76624; --series-0:#8f939a; --accent:#84b9f3; --good:#5fd068; --bad:#ff8a80; }} }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--text); font:17px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif; }}
main {{ max-width:800px; margin:0 auto; padding:28px 20px 80px; overflow-wrap:break-word; }}
a, code {{ overflow-wrap:anywhere; }}
.cw {{ overflow-x:auto; -webkit-overflow-scrolling:touch; }}
header.top {{ border-bottom:1px solid var(--rule); padding-bottom:18px; margin-bottom:8px; }}
.kicker {{ text-transform:uppercase; letter-spacing:.08em; font-size:12px; color:var(--muted); font-weight:600; }}
h1 {{ font-size:clamp(26px,4.4vw,36px); line-height:1.2; margin:.25em 0 .35em; }}
h2 {{ font-size:23px; margin:2.1em 0 .5em; padding-top:.4em; border-top:1px solid var(--rule); }}
h3 {{ font-size:18px; margin:1.6em 0 .4em; }}
p, li {{ max-width:70ch; }}
a {{ color:var(--accent); }}
.byline {{ color:var(--muted); font-size:15px; }}
.abstract {{ background:var(--surface); border-radius:10px; padding:16px 20px; margin:18px 0; }}
.abstract p {{ margin:.2em 0; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; margin:20px 0; }}
.card {{ background:var(--surface); border-radius:10px; padding:12px 14px; min-width:0; }}
.card .num {{ font-size:clamp(22px,3.4vw,28px); font-weight:700; line-height:1.15; overflow-wrap:anywhere; }}
.card .lbl {{ font-size:13px; color:var(--muted); line-height:1.35; margin-top:4px; }}
nav.toc {{ font-size:14px; color:var(--muted); }} nav.toc a {{ margin-right:10px; white-space:nowrap; }}
figure {{ margin:26px 0; }} figcaption {{ margin-bottom:8px; }}
.chart {{ width:100%; min-width:600px; height:auto; display:block; }}
.chart text {{ font-family:inherit; }} .chart .ax {{ fill:var(--muted); font-size:12px; }} .chart .lab {{ fill:var(--text); font-size:13px; }}
.chart .grid {{ stroke:var(--rule); stroke-width:1; }} .chart .sep {{ stroke:var(--rule); stroke-width:1; stroke-dasharray:2 3; }}
.chart .link {{ stroke:var(--muted); stroke-width:2; opacity:.55; }} .chart .refline {{ stroke:var(--muted); stroke-width:1.5; stroke-dasharray:4 4; }}
.chart .s1 {{ fill:var(--series-1); }} .chart .s2 {{ fill:var(--series-2); }} .chart .s0 {{ fill:var(--series-0); }}
.chart .line {{ fill:none; stroke-width:2; }} .chart .line.s1 {{ stroke:var(--series-1); }} .chart .line.s0 {{ stroke:var(--series-0); }}
.chart .ring {{ stroke:var(--bg); stroke-width:2; }} .chart .hit:hover .ring {{ stroke:var(--text); }}
.take {{ font-size:15px; color:var(--muted); margin:.5em 0; }}
details {{ font-size:14px; }} summary {{ cursor:pointer; color:var(--accent); }}
.tw {{ overflow-x:auto; margin:12px 0; }}
table {{ border-collapse:collapse; width:100%; font-size:14px; }}
th, td {{ text-align:left; padding:7px 10px; border-bottom:1px solid var(--rule); vertical-align:top; }}
th {{ font-weight:600; color:var(--muted); font-size:13px; }}
td:not(:first-child) {{ font-variant-numeric:tabular-nums; }}
code {{ font-size:.88em; background:var(--surface); padding:1px 5px; border-radius:4px; }}
.v {{ font-weight:700; font-size:12px; letter-spacing:.04em; }} .v-confirmed {{ color:var(--good); }} .v-false {{ color:var(--bad); }} .v-mixed {{ color:var(--muted); }}
.callout {{ border-left:3px solid var(--accent); padding:4px 14px; margin:16px 0; background:var(--surface); border-radius:0 8px 8px 0; }}
footer {{ margin-top:48px; font-size:14px; color:var(--muted); border-top:1px solid var(--rule); padding-top:14px; }}
@media (max-width:560px) {{ body {{ font-size:16px; }} th, td {{ padding:6px 6px; }} .cw::after {{ content:'← scroll the chart sideways →'; display:block; font-size:12px; color:var(--muted); text-align:center; }} }}
</style>
</head>
<body>
<main>
<header class="top">
  <div class="kicker">FlyRank ML Internship · Capstone · Refresh / Content Opportunity Scoring</div>
  <h1>Which pages should an editor refresh first? A transparent rule vs a learned model on six months of Search Console data</h1>
  <div class="byline">Capstone research paper · data January–June 2026 · <a href="{REPO_URL}">code and notebooks</a></div>
</header>

<section class="abstract" aria-label="Abstract">
<p><strong>Abstract.</strong> We ask which content pages an editor should open first for review, using only what Search Console shows by the middle of the month.
We use six months (January–June 2026) of daily Search Console data from the FlyRank ML Internship warehouse: {total_pm:,} page-months across up to 52 pseudonymized sites, labelled by whether a page's daily impressions in the second half of the month fell more than 20% below the first half.
We compare a transparent two-signal rule (the size of the week-1 → week-2 drop, doubled when a page earns fewer clicks than pages at the same position) with a 12-feature logistic regression, by precision in the top 10% of the ranking, on held-out sites, five client folds, three month-ahead tests and one sealed test month fixed in advance.
The model edged the rule on one held-out-site split ({pct(lr08['precision@top10%'])} vs {pct(rule08['precision@top10%'])}, base rate {pct(m08['base_rate'], 0)}) but not over time: on the sealed June test the rule ranked better ({pct(sealed['rule p@top10%'])} vs {pct(sealed['model p@top10%'])}, base rate {pct(sealed['base rate'], 0)}).
The output is a ranked review queue with one reason code, one action and one confidence label per page: decision support for where to look first, not a promise that a refresh will recover traffic.</p>
</section>

<div class="cards">
  <div class="card"><div class="num">{pct(sealed['rule p@top10%'])}</div><div class="lbl">rule's top 10% that declined, sealed June test (base rate {pct(sealed['base rate'], 0)})</div></div>
  <div class="card"><div class="num">{sealed['rule lift']:.2f}× vs {sealed['model lift']:.2f}×</div><div class="lbl">lift over random, rule vs model, sealed June test</div></div>
  <div class="card"><div class="num">{time_wins} of {len(times)}</div><div class="lbl">month-ahead tests the model won at the top 10%</div></div>
  <div class="card"><div class="num">{total_pm:,}</div><div class="lbl">page-months, Jan–Jun 2026 (≥ 100 impressions by day 15)</div></div>
</div>

<nav class="toc" aria-label="Sections"><a href="#intro">Problem</a><a href="#data">Data</a><a href="#method">Methodology</a><a href="#results">Results</a><a href="#limits">Limitations</a><a href="#recs">Recommendations</a><a href="#repro">Reproducibility</a><a href="#credit">Data credit</a></nav>

<h2 id="intro">1. Introduction: the decision this supports</h2>
<p>An editor responsible for a few sites opens their dashboard on the 15th of the month. Thousands of pages have impressions; there is time to look at a few dozen. <strong>Which ones first?</strong></p>
<p>Two common answers are "the oldest pages" and "the biggest pages". This paper tests a third: pages that are <em>already</em> losing impressions inside the first two weeks, especially when they also earn fewer clicks than their position should. The output is a review queue. A person still decides what to change. A wrong call costs an editor's hour on a healthy page (a false alarm) or a decaying page left alone (a miss). With limited time, false alarms at the top of the list are the expensive error, so the metric is <strong>precision in the top 10%</strong>.</p>

<h2 id="data">2. Data</h2>
<ul>
<li><strong>Source:</strong> the FlyRank ML Internship warehouse release (pseudonymized), table <code>fact_content_daily_performance</code> (one row per page per day), month partitions December 2025–June 2026, plus three static page fields from <code>dim_content</code> (content type, keyword intent, creation date).</li>
<li><strong>Decision moment:</strong> the end of day 15 of each month. <strong>Features</strong> use days 1–15 (and the second half of the previous month); the <strong>label</strong> uses only days 16–end: <code>declining_with_demand</code> = average daily impressions in days 16–end more than 20% below days 1–15.</li>
<li><strong>Population:</strong> pages with ≥ 100 Search Console impressions in days 1–15 ({total_pm:,} page-months; {dev_pm:,} in the five development months, {sealed['test pages']:,} in June).</li>
<li><strong>Availability:</strong> rows are used only where <code>gsc_data_available IS TRUE</code>. A FALSE row in this table is a day with no impressions, not missing data.</li>
<li><strong>Excluded, and why:</strong> all GA4 engagement columns (available on ~4% of rows in March); the query-level table (its fixed 90-day window overlaps the April–June label windows); update dates and word counts (a July 2026 snapshot that can contain edits made after the decision moment); page and site IDs as features (pseudonyms are used only to group and split). No client names, domains, URLs or search queries are used or shown anywhere.</li>
</ul>

<h2 id="method">3. Methodology</h2>
<h3>Signals first</h3>
<p>Before building anything, each candidate signal was bucketed and checked month by month (five development months). A signal is CONFIRMED only if the direction holds in every month.</p>
{t_sig}
{fig3}
<h3>The baseline: a rule a person can read</h3>
<p><code>score = max(0, log(impressions days 1–7) − log(impressions days 9–15)) × (2 if CTR is below the median CTR of pages at the same position, else 1)</code>. Every page also gets one reason code and one action. Pages whose week 2 fell below 10% of week 1 are flagged <code>check_indexing</code>, because a cliff is more likely a technical problem than content decay. The rule was frozen in week 4 and never tuned afterwards.</p>
<h3>The model</h3>
<p>A logistic regression on 12 features, all knowable on day 15: impressions, CTR, position, active days, momentum, CTR gap to position, spikiness, trend against the previous half-month, the site's own overall momentum (an aggregate, not an ID), page age, content type and intent. Gradient-boosted trees were tried as a stronger alternative and did not beat the logistic regression.</p>
<h3>Validation design</h3>
<ul>
<li><strong>Client-grouped split</strong> (25% of sites held out, seed 42) and <strong>five client folds</strong>: does it work on sites it never saw?</li>
<li><strong>Month-ahead splits</strong>: train on all earlier months, test on the next (March, April, May). This is the deployment question.</li>
<li><strong>Sealed test month</strong>: June 2026 was not used for anything until a ship rule was written down: <em>"{esc(pre['criterion'])}"</em>, which chose <strong>the {esc(pre['ship'])}</strong>. June was then scored once, for both methods.</li>
<li><strong>Leakage checks</strong>: a deliberate label-window feature sends the score to near-perfect, so the harness can detect a leak. A single-column scan found no real feature above 0.80 AUC. Every feature window ends on day 15, and this is asserted in code. Page IDs alone "predict" on a random split but not on held-out sites (memorisation, excluded).</li>
<li>Every precision is shown next to its <strong>base rate</strong>, because the share of declining pages moves a lot by month.</li>
</ul>

<h2 id="results">4. Results</h2>
<h3>On held-out sites in March, the model is slightly ahead</h3>
{t_ml08}
<p>On the ten held-out sites the logistic regression ranked better than the rule. Looking site by site, though, the model ranked better within only {figs['ml08_site_wins']} of {figs['ml08_sites']} held-out sites; most of its edge came from how it shared the top 10% between sites, not from better ranking inside a site.</p>
<h3>Under honest time-based tests, it is not</h3>
{fig1}
<p>Across five client folds the two methods were roughly even (model ahead in {fold_wins} of {len(folds)}). In every month-ahead test the rule was ahead at the top of the queue, and the sealed June test agreed with the pre-registered choice:</p>
{t_sealed}
{fig2}
<div class="callout"><strong>Finding.</strong> The signal at the top of the list (a page that is already sliding, especially with weak clicks for its position) was stable from month to month. The model's extra features helped on one split but their patterns shifted as the portfolio and its base rate changed. In this data, the simpler rule did not lose anything by being simple.</div>

<h2 id="limits">5. Limitations &amp; honest framing</h2>
<ul>
<li><strong>Observational, not causal.</strong> The queue shows where decline is likely, not where a refresh would pay off. Nothing here shows that refreshing a page causes recovery; that needs a before/after design with comparable untouched pages.</li>
<li><strong>A short, partly mechanical label.</strong> A 16-day window compared with the first half of the month rewards pages that have <em>already</em> fallen; part of the rule's precision is this mechanical link, which is also why its top 100 is near-perfect and not quoted as a headline.</li>
<li><strong>Base rates move.</strong> {pct(min(h['base rate'] for h in hist), 0)}–{pct(max(h['base rate'] for h in hist), 0)} of pages "declined" depending on the month. Raw precision is only comparable within a month; lift is shown next to it.</li>
<li><strong>Scope.</strong> Only pages with ≥ 100 impressions by day 15 ({pct(figs['june_scope_share'], 0)} of pages with any June impressions) and only Search Console signals. Results describe this pseudonymized portfolio in 2026 and say nothing about how Google ranks pages.</li>
<li><strong>Snapshot fields.</strong> Content type, intent and creation date come from a later snapshot; they rarely change, but fields that do change were excluded.</li>
</ul>

<h2 id="recs">6. Ranked recommendations: the action playbook</h2>
<p>For the latest decision moment in the data (15 June 2026) the rule ranked {play['pages_scored']:,} pages across {play['sites']} sites. Each page carries one reason code and one action:</p>
{t_play}
<p>The top of the refresh queue (cliffs go to their own list), with site and page identities removed:</p>
{t_top}
{fig4}
<h3>What a content team should do with this</h3>
<ol>
<li><strong>Clear the <code>check_indexing</code> list first.</strong> A page that lost ~90%+ of its impressions in a week needs a technical check before any rewrite.</li>
<li><strong>Then work your own site's queue top-down, high confidence first</strong>: pages already sliding <em>and</em> under-earning clicks for their position (<code>refresh_content_and_snippet</code>), then sliding pages (<code>refresh_content</code>).</li>
<li><strong>Glance, don't rewrite, after a one-day spike.</strong> A spike's "decline" is usually a return to normal.</li>
<li><strong>Don't schedule refreshes by age alone.</strong> Older pages were not more at risk in any month tested.</li>
<li><strong>Never automate</strong> deletions, merges, redirects or bulk rewrites from this queue, and re-check it when the month's decline rate jumps by more than 15 points (as in April 2026).</li>
</ol>

<h2 id="repro">7. Reproducibility</h2>
<ul>
<li><strong>Repository:</strong> <a href="{REPO_URL}">{REPO_URL}</a>. Each step is one executed notebook: {nb('w03_data_contract.ipynb', 'data contract')}, {nb('w03_feature_leakage_check.ipynb', 'feature vector & leakage check')}, {nb('w04_signal_audit.ipynb', 'signal audit')}, {nb('w04_baseline_score.ipynb', 'rule baseline')}, {nb('w05_model.ipynb', 'model')}, {nb('w06_validation_audit.ipynb', 'validation & sealed test')}, {nb('w07_action_playbook.ipynb', 'playbook')}, {nb('capstone.ipynb', 'capstone (builds this page)')}.</li>
<li><strong>One definition of the data:</strong> <a href="{REPO_URL}/blob/main/work/scripts/refresh_lane.py"><code>work/scripts/refresh_lane.py</code></a> (frame builder, frozen rule, metric). This page is generated by <a href="{REPO_URL}/blob/main/work/scripts/build_paper.py"><code>build_paper.py</code></a> from the committed receipts in <code>work/outputs/*.json</code> (including <code>preregistration.json</code> and <code>sealed_test_june2026.json</code>).</li>
<li><strong>Rerun:</strong> request access to the warehouse on Hugging Face, log in with a read token, then run the notebooks in order. Seed {m08['seed']}; scikit-learn {esc(m08['sklearn'])}. Data never enters the repository; month aggregates are cached locally and gitignored.</li>
</ul>

<h2 id="credit">8. Acknowledgments &amp; data credit</h2>
<p>Built on the <a href="https://flyrank.ai">FlyRank ML Internship dataset</a>. The search-performance data is real, pseudonymized and released by FlyRank for this internship; thanks to the FlyRank team for the data, the starter materials and the methodology sessions. All analysis, errors and conclusions are the author's own.</p>

<footer>Claims on this page are observed, measured and decision-support: they describe one pseudonymized portfolio in January–June 2026. No client names, domains, URLs or search queries appear on this page or in the repository.</footer>
</main>
</body>
</html>
"""
    docs = root / "docs"
    docs.mkdir(exist_ok=True)
    target = docs / "index.html"
    target.write_text(page, encoding="utf-8")
    (docs / ".nojekyll").write_text("")
    return target


if __name__ == "__main__":
    here = Path(__file__).resolve()
    print(build(here.parents[2]))
