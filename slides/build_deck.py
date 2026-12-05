"""Build slides/deck.html from the slide-deck skill's template and the numbers in slide_data.json.

slide_data.json is written by slides/extract_numbers.py, which runs MS3.ipynb's code, so every
number on the slides comes from the notebook.
Usage (from the repository root):
    .venv/bin/python slides/extract_numbers.py
    .venv/bin/python slides/build_deck.py
"""
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
TEMPLATE = Path.home() / ".claude/skills/slide-deck/assets/template.html"
sys.path.insert(0, str(Path.home() / ".claude/skills/slide-deck/scripts"))
from charts import ranked_bars  # noqa: E402

D = json.load(open(HERE / "slide_data.json"))

INK, MUTED, GRID = "#1F1D21", "#5E5A60", "#DCD6D7"
CRIMSON, GREY, SLATE, BLUSH = "#A51C30", "#8F888B", "#6B6670", "#E9A5AC"
NICE = {"amp_early": "Amplitude, early", "amp_middle": "Amplitude, middle", "amp_late": "Amplitude, late",
        "pow_theta": "Theta power", "pow_alpha": "Alpha power", "pow_beta": "Beta power", "pow_gamma": "Gamma power"}
TYPES = D["types_order"]


def svg(w, h, body, label):
    return f'<svg viewBox="0 0 {w} {h}" style="width:100%;display:block" role="img" aria-label="{label}">{body}</svg>'


def text(x, y, s, size=20, anchor="start", fill=MUTED, weight=400, extra=""):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{fill}" '
            f'font-weight="{weight}"{extra}>{s}</text>')


def line(x1, y1, x2, y2, stroke=GRID, width=1, dash=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{width}"{d}/>'


def dot(x, y, r, fill, stroke="#fff", sw=2):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


# ---------- charts ----------

def chart_class_balance():
    """Stacked bar of the three conditions + one dot per participant's deviant percentage."""
    W, H = 1380, 330
    c = D["cond_pct"]
    x0, x1 = 0, W
    o = [text(0, 26, "All development trials", 22, fill=INK, weight=800)]
    x = x0
    for name, col in [("standard", GREY), ("exemplar", BLUSH), ("function", CRIMSON)]:
        w = c[name] / 100 * (x1 - x0)
        o.append(f'<rect x="{x:.1f}" y="44" width="{w - 3:.1f}" height="58" rx="6" fill="{col}"/>')
        tx = x + 16 if name == "standard" else x + w / 2
        anchor = "start" if name == "standard" else "middle"
        o.append(text(tx, 83, f"{name.capitalize()} {c[name]}%" if name == "standard" else f"{c[name]}%", 24,
                      anchor, "#fff", 800))
        x += w
    for k, (name, col) in enumerate([("Standard", GREY), ("Exemplar deviant", BLUSH), ("Function deviant", CRIMSON)]):
        o.append(f'<rect x="{k * 260}" y="118" width="20" height="20" rx="4" fill="{col}"/>')
        o.append(text(k * 260 + 30, 135, name, 19, fill=INK, weight=600))
    # per-participant dots
    y_axis = 290
    lo, hi = 10, 20
    X = lambda v: 60 + (v - lo) / (hi - lo) * (W - 120)
    o.append(text(0, 186, "Deviants per participant (% of kept trials), 24 development participants", 22, fill=INK, weight=800))
    for t in range(10, 21, 2):
        o.append(line(X(t), 206, X(t), y_axis, GRID))
        o.append(text(X(t), y_axis + 30, f"{t}%", 20, "middle"))
    o.append(line(X(15.3), 200, X(15.3), y_axis, INK, 2, "6 5"))
    o.append(text(X(15.3) - 8, 222, "15.3% by design", 18, "end", INK, 600))
    vals = sorted(r["pct_deviant"] for r in D["dev_pct"])
    for i, v in enumerate(vals):
        o.append(dot(X(v), 262 - (i % 3) * 14, 9, CRIMSON))
    return svg(W, H + 10, "".join(o), "Class balance")


def chart_sd_strip():
    W, H = 760, 420
    x0, x1 = 230, W - 20
    lo, hi = math.log10(0.2), math.log10(10)
    X = lambda v: x0 + (math.log10(v) - lo) / (hi - lo) * (x1 - x0)
    o = []
    bottom = 40 + 7 * 48
    for t in [0.2, 0.5, 1, 2, 5, 10]:
        o.append(line(X(t), 20, X(t), bottom, GRID))
        o.append(text(X(t), bottom + 28, f"{t:g}", 20, "middle"))
    for i, t in enumerate(TYPES):
        y = 44 + i * 48
        o.append(text(0, y + 7, NICE[t], 21, fill=INK, weight=600))
        col = SLATE if t.startswith("amp") else CRIMSON
        for r in D["sd"]:
            if r["type"] == t:
                o.append(dot(X(r["sd"]), y, 8, col, "#fff", 1.5))
    o.append(text((x0 + x1) / 2, bottom + 58, "Standard deviation of each feature (log scale)", 19, "middle", MUTED, 600))
    return svg(W, H, "".join(o), "Feature standard deviations")


def chart_shares():
    W, H = 1380, 430
    x0, x1 = 260, W - 30
    lo, hi = -4, 2
    X = lambda v: x0 + (math.log10(max(v, 1e-4)) - lo) / (hi - lo) * (x1 - x0)
    o = []
    bottom = 70 + 7 * 44
    for k in range(lo, hi + 1):
        o.append(line(X(10 ** k), 50, X(10 ** k), bottom, GRID))
        lab = {-4: "0.0001%", -3: "0.001%", -2: "0.01%", -1: "0.1%", 0: "1%", 1: "10%", 2: "100%"}[k]
        o.append(text(X(10 ** k), bottom + 28, lab, 20, "middle"))
    o.append(dot(x0 + 10, 20, 9, GREY) + text(x0 + 26, 27, "Explained by participant", 20, fill=INK, weight=600))
    o.append(dot(x0 + 330, 20, 9, CRIMSON) + text(x0 + 346, 27, "Explained by condition (standard vs deviant)", 20, fill=INK, weight=600))
    for i, t in enumerate(TYPES):
        y = 74 + i * 44
        o.append(text(0, y + 7, NICE[t], 21, fill=INK, weight=600))
        for r in D["shares"]:
            if r["type"] == t:
                o.append(dot(X(r["participant"]), y - 6, 7, GREY, "#fff", 1.2))
                o.append(dot(X(r["condition"]), y + 6, 7, CRIMSON, "#fff", 1.2))
    o.append(text((x0 + x1) / 2, bottom + 58, "Share of each feature's variance explained (log scale)", 19, "middle", MUTED, 600))
    return svg(W, H, "".join(o), "Variance explained by participant and by condition")


def chart_theta():
    rows = sorted(D["theta"], key=lambda r: r["s"])
    W, H = 900, 470
    x0, x1 = 20, W - 20
    lo, hi = -0.5, 0.5
    X = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)
    o = [dot(x0 + 10, 16, 9, GREY) + text(x0 + 26, 23, "Standard trials", 20, fill=INK, weight=600),
         dot(x0 + 220, 16, 9, CRIMSON) + text(x0 + 236, 23, "Deviant trials", 20, fill=INK, weight=600)]
    top, step = 50, 15
    bottom = top + step * len(rows) + 6
    for t in [-0.4, -0.2, 0, 0.2, 0.4]:
        o.append(line(X(t), top - 8, X(t), bottom, GRID))
        o.append(text(X(t), bottom + 26, f"{t:+.1f}".replace("+0.0", "0").replace("-", "−"), 19, "middle"))
    for i, r in enumerate(rows):
        y = top + i * step
        o.append(line(X(r["s"]), y, X(r["d"]), y, SLATE, 2))
        o.append(dot(X(r["s"]), y, 6, GREY, "#fff", 1))
        o.append(dot(X(r["d"]), y, 6, CRIMSON, "#fff", 1))
    o.append(text((x0 + x1) / 2, bottom + 54, "Average theta power, centre-middle (log10 µV²/Hz), one row per participant", 19, "middle", MUTED, 600))
    return svg(W, H, "".join(o), "Theta power per participant")


def chart_effects():
    W, H = 640, 470
    lo, hi = -0.24, 0.24
    x0, x1, y0, y1 = 70, W - 20, 20, H - 70
    X = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)
    Y = lambda v: y1 - (v - lo) / (hi - lo) * (y1 - y0)
    o = []
    for t in [-0.2, -0.1, 0, 0.1, 0.2]:
        o.append(line(X(t), y0, X(t), y1, INK if t == 0 else GRID, 1.5 if t == 0 else 1))
        o.append(line(x0, Y(t), x1, Y(t), INK if t == 0 else GRID, 1.5 if t == 0 else 1))
        lab = "0" if t == 0 else f"{t:+.1f}".replace("-", "−")
        o.append(text(X(t), y1 + 26, lab, 18, "middle"))
        o.append(text(x0 - 8, Y(t) + 6, lab, 18, "end"))
    o.append(line(X(lo), Y(lo), X(hi), Y(hi), SLATE, 1.5, "6 5"))
    for r in D["effects"]:
        col = SLATE if r["f"].startswith("amp") else CRIMSON
        o.append(dot(X(r["exemplar"]), Y(r["function"]), 7, col, "#fff", 1.2))
    o.append(text((x0 + x1) / 2, H - 14, "Exemplar effect (participant SDs)", 19, "middle", MUTED, 600))
    o.append(text(18, (y0 + y1) / 2, "Function effect (participant SDs)", 19, "middle", MUTED, 600,
                  f' transform="rotate(-90 18 {(y0 + y1) / 2:.0f})"'))
    o.append(dot(x0 + 16, y0 + 14, 8, SLATE) + text(x0 + 32, y0 + 21, "Amplitude", 19, fill=INK, weight=600))
    o.append(dot(x0 + 16, y0 + 44, 8, CRIMSON) + text(x0 + 32, y0 + 51, "Power", 19, fill=INK, weight=600))
    return svg(W, H, "".join(o), "Exemplar vs function effects")


def chart_auc():
    rows = sorted(D["auc"], key=lambda r: r["auc"])
    W, H = 900, 450
    x0, x1 = 20, W - 30
    lo, hi = 0.45, 0.80
    X = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)
    top, step = 30, 15.5
    bottom = top + step * len(rows)
    o = []
    for t in [0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]:
        o.append(line(X(t), top - 14, X(t), bottom, GRID))
        o.append(text(X(t), bottom + 26, f"{t:.2f}", 19, "middle"))
    o.append(line(X(0.5), top - 14, X(0.5), bottom, INK, 2, "6 5"))
    o.append(text(X(0.5) - 8, top - 1, "Chance (always standard)", 18, "end", INK, 600))
    mean = sum(r["auc"] for r in rows) / len(rows)
    o.append(line(X(mean), top - 14, X(mean), bottom, CRIMSON, 2))
    o.append(text(X(mean) + 8, top - 1, f"Mean {mean:.3f}", 18, "start", CRIMSON, 800))
    for i, r in enumerate(rows):
        y = top + 8 + i * step
        o.append(line(X(0.5), y, X(r["auc"]), y, GRID, 2))
        o.append(dot(X(r["auc"]), y, 6.5, CRIMSON, "#fff", 1))
    o.append(text((x0 + x1) / 2, bottom + 56, "Validation AUC on each participant's own trials, one row per participant", 19, "middle", MUTED, 600))
    return svg(W, H, "".join(o), "Per-participant AUC")


def chart_penalty():
    rows = D["penalty"]
    W, H = 900, 380
    x0, x1, y0, y1 = 90, W - 30, 20, H - 70
    lo, hi = 0.55, 0.61
    X = lambda c: x0 + (math.log10(c) + 4) / 6 * (x1 - x0)
    Y = lambda v: y1 - (v - lo) / (hi - lo) * (y1 - y0)
    o = []
    for t in [0.55, 0.57, 0.59, 0.61]:
        o.append(line(x0, Y(t), x1, Y(t), GRID))
        o.append(text(x0 - 10, Y(t) + 6, f"{t:.2f}", 19, "end"))
    pts = []
    for r in rows:
        x, y = X(r["C"]), Y(r["mean AUC"])
        o.append(line(x, Y(r["mean AUC"] - r["SD"]), x, Y(r["mean AUC"] + r["SD"]), SLATE, 2))
        pts.append(f"{x:.1f},{y:.1f}")
        o.append(text(x, y1 + 34, f'{r["C"]:g}', 19, "middle"))
    o.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{CRIMSON}" stroke-width="3"/>')
    for p in pts:
        x, y = map(float, p.split(","))
        o.append(dot(x, y, 8, CRIMSON))
    o.append(text((x0 + x1) / 2, H - 10, "C (log scale; smaller = stronger penalty)", 19, "middle", MUTED, 600))
    o.append(text(18, (y0 + y1) / 2, "Validation AUC (±1 SD)", 19, "middle", MUTED, 600,
                  f' transform="rotate(-90 18 {(y0 + y1) / 2:.0f})"'))
    return svg(W, H, "".join(o), "Validation AUC by C")


def chart_heatmap():
    corr = D["corr"]
    n = len(corr)
    cell = 6.6
    W, H = 160 + n * cell + 20, n * cell + 20
    o = []

    def col(r):
        # diverging: crimson (positive) - white - slate (negative)
        a = min(abs(r), 1)
        base = (165, 28, 48) if r > 0 else (107, 102, 112)
        rgb = tuple(round(255 + (b - 255) * a) for b in base)
        return "#%02x%02x%02x" % rgb

    for i in range(n):
        for j in range(n):
            o.append(f'<rect x="{160 + j * cell:.1f}" y="{i * cell:.1f}" width="{cell + 0.2:.1f}" height="{cell + 0.2:.1f}" fill="{col(corr[i][j])}"/>')
    for k, t in enumerate(TYPES):
        o.append(line(160, k * 9 * cell, 160 + n * cell, k * 9 * cell, INK, 0.8))
        o.append(line(160 + k * 9 * cell, 0, 160 + k * 9 * cell, n * cell, INK, 0.8))
        o.append(text(150, (k * 9 + 4.5) * cell + 6, NICE[t], 16, "end", INK, 600))
    return svg(W, H, "".join(o), "Correlation heatmap")


# ---------- slides ----------

S = D["scores"]["logistic, per-participant standardization"]
GT = D["groups_table"]
BT = D["by_type"]
CM = D["cm"]

group_bars = ranked_bars([
    ("AUC lost when the group is removed (per-participant mean)", CRIMSON,
     sorted([(NICE[t], max(0.0, -GT[t]["without it: change"])) for t in TYPES], key=lambda r: -r[1])),
], vmax=0.025, unit="", nd=3, width=700)

slides = []

slides.append(("s01", """
  <section data-sid="s01" class="slide title-slide">
    <div class="hero">
      <h1>Detecting Musical Surprise in EEG</h1>
      <p class="sub">Milestone 3: EDA, baseline model and modeling pipeline</p>
    </div>
    <div class="meta">Davis Bone · Rose Friedman · Ana Maria Ramirez Diaz · Trent Rogers · Payton Shen<br>Group 18</div>
  </section>""", """<div class="nh">Say · ~10 s</div><ul><li>“We're Group 18. Our project asks whether EEG can detect musical surprise in people a model has never seen. Today: what the data showed us, a first model, and our plan.”</li></ul>"""))

slides.append(("s02", """
  <section data-sid="s02" class="slide">
    <h1>Can EEG tell an expected chord from a surprising one?</h1>
    <p class="sub">Recap · Question</p>
    <div class="body" style="margin-top:26px; gap:20px">
      <div class="arms" style="grid-template-columns:1fr; gap:0">
        <div class="stations" style="height:104px; gap:0">
          <div class="stn" style="background:#F1F1F1"><b>ii chord</b><span>0.4 s</span></div>
          <div class="ar">→</div>
          <div class="stn" style="background:var(--blush-soft); outline:3px solid var(--crimson); outline-offset:-3px"><b>Middle chord</b><span>Standard (85%) or deviant (15%), 0.4 s</span></div>
          <div class="ar">→</div>
          <div class="stn" style="background:#F1F1F1"><b>I chord</b><span>0.4 s</span></div>
        </div>
      </div>
      <div class="grid3" style="gap:22px">
        <div class="rbox compact"><h3>Standard</h3><p>The block's usual middle chord</p></div>
        <div class="rbox compact"><h3>Exemplar deviant</h3><p>Same notes, different inversion</p></div>
        <div class="rbox compact"><h3>Function deviant</h3><p>Different notes: the chord plays another role</p></div>
      </div>
      <div class="rbox hlbox" style="padding:14px 28px 16px"><p style="font-size:25px">Classify each <b>middle chord</b> as standard or deviant from 63 EEG features, in participants the model has <b>never seen</b>, against an always-standard baseline.</p></div>
      <div class="source plural">[1] Koelsch et al., J Cogn Neurosci 2000. [2] Goldman, Jackson &amp; Sajda, Psychol Music 2020.</div>
    </div>
  </section>""", """<div class="nh">Say · ~40 s</div><ul><li>“Musicians heard three-chord progressions, 1,440 of them, each chord 0.4 seconds. [top row] Only the middle chord can change.”</li><li>“Most of the time it's the block's standard chord. About 15% of the time it's a deviant: an exemplar deviant keeps the notes but inverts them, a function deviant changes the notes. [three boxes]”</li><li>“Our question: can 63 EEG features tell standard from deviant middle chords in people the model has never seen, better than always guessing standard?”</li></ul><p class="nx">Transition: “Here's the data we have to answer it.”</p><div class=\"nh\">If asked</div><ul><li>Secondary questions: (a) which features matter; (b) is the response to function deviants stronger than to exemplars (reworded this milestone, slide 9).</li></ul><p class="nsrc">Sources: [1] Koelsch et al. 2000. [2] Goldman, Jackson &amp; Sajda 2020.</p>"""))

slides.append(("s03", """
  <section data-sid="s03" class="slide">
    <h1>30 musicians, 39,061 clean trials, 63 features fixed in advance</h1>
    <p class="sub">Recap · Data and preprocessing</p>
    <div class="body" style="margin-top:34px; gap:28px">
      <div class="stations" style="height:180px">
        <div class="stn" style="background:#F1F1F1"><b>40 musicians</b><span>64-channel EEG, 2,048 Hz, 39 GB [3]</span></div>
        <div class="ar">→</div>
        <div class="stn" style="background:#F1F1F1"><b>30 kept</b><span>10 recordings truncated in the public release</span></div>
        <div class="ar">→</div>
        <div class="stn" style="background:#F1F1F1"><b>Cleaning</b><span>256 Hz, 0.5–40 Hz, ICA blinks, average reference</span></div>
        <div class="ar">→</div>
        <div class="stn" style="background:#F1F1F1"><b>Trial drops</b><span>Noise, button presses, block edges</span></div>
        <div class="ar">→</div>
        <div class="stn" style="background:var(--blush-soft)"><b>39,061 trials</b><span>One row per middle chord</span></div>
      </div>
      <div class="grid2" style="gap:26px">
        <div class="rbox compact"><h3>27 amplitude features</h3><p>Average voltage in 3 windows (0–0.1, 0.1–0.25, 0.25–0.4 s) × 9 scalp regions</p></div>
        <div class="rbox compact"><h3>36 power features</h3><p>Theta, alpha, beta and gamma power over 0–0.4 s × 9 scalp regions</p></div>
      </div>
      <div class="source">[3] NEMAR dataset on003570 (copy of OpenNeuro ds003570).</div>
    </div>
  </section>""", """<div class="nh">Say · ~40 s</div><ul><li>“Quick recap of Milestone 2. 40 musicians, 64-channel EEG. Ten recordings were truncated in the public release, so we kept 30.”</li><li>“We cleaned the EEG: downsampled, filtered 0.5 to 40 Hz, removed blinks with ICA, re-referenced to the average, then dropped noisy trials and ones that would leak the label, like button presses inside the trial.”</li><li>“That leaves 39,061 trials, each with 63 features: amplitude in three time windows and power in four bands, over nine scalp regions. Windows and bands were fixed from published research, not from our plots.”</li></ul><p class="nx">Transition: “Before exploring, we set some people aside.”</p><div class=\"nh\">If asked</div><ul><li>Drops: 1,920 first-of-block standards, 465 button presses in the window, 159 near block edges, 222 not recorded, 1,373 too noisy (Milestone 2 table).</li></ul><p class="nsrc">Sources: [3] NEMAR on003570.</p>"""))

slides.append(("s04", """
  <section data-sid="s04" class="slide">
    <h1>Six participants held out; everything today uses the other 24</h1>
    <p class="sub">Recap · Data split</p>
    <div class="body" style="margin-top:40px; gap:28px">
      <div style="display:grid; grid-template-columns:1fr 1fr; gap:26px">
        <div class="stat"><div class="big md" style="font-size:66px">24</div><p><b>Development participants</b> (10 classical, 14 improvisers): 31,320 trials, 15.7% deviants. EDA, baseline and tuning.</p></div>
        <div class="stat" style="background:var(--blush-soft)"><div class="big md" style="font-size:66px">6</div><p><b>Test participants</b> (2 classical, 4 improvisers): 7,741 trials, 15.8% deviants. Untouched until the final evaluation.</p></div>
      </div>
      <div class="grid3" style="gap:22px">
        <div class="rbox compact"><h3>Option A</h3><p>Test once on the 6: clean, noisy</p></div>
        <div class="rbox compact"><h3>Option B</h3><p>Nested CV on all 30, new random folds</p></div>
        <div class="rbox compact"><h3>Option C</h3><p>Nested CV, the 6 kept as one fold and also scored alone</p></div>
      </div>
    </div>
  </section>""", """<div class="nh">Say · ~30 s</div><ul><li>“We set aside 6 participants at random within each group, keeping the 2-to-3 ratio of classical to improvisers. Both sets are about 16% deviants.”</li><li>“Everything we show today uses only the 24 development participants.”</li><li>“Six people is a small test set, so we kept three options open [bottom boxes]: test once on the six, which is clean but noisy; nested CV on all 30 with new random folds, which is stable but slightly optimistic because the 24 shaped our decisions; or nested CV with the six kept together as one fold, reporting both numbers. We'll choose before anyone runs anything on the six. We come back to this as a question for you at the end.”</li></ul><p class="nx">Transition: “Now, what the EDA showed.”</p>"""))

slides.append(("s05", f"""
  <section data-sid="s05" class="slide">
    <h1>Deviants are 16% of trials for everyone, so we score with AUC</h1>
    <p class="sub">EDA · Class balance</p>
    <div class="body" style="margin-top:22px; gap:14px">
      <div class="chartbox" style="width:94%">{chart_class_balance()}</div>
      <div class="grid2" style="gap:26px">
        <div class="rbox compact"><h3>Always standard: 84.3% accurate</h3><p>… while finding no deviants, so accuracy alone misleads</p></div>
        <div class="rbox compact"><h3>Our metrics</h3><p>AUC (main) and balanced accuracy, with balanced class weights</p></div>
      </div>
    </div>
  </section>""", """<div class="nh">Say · ~35 s</div><ul><li>“84% of trials are standards [top bar], and that holds for every participant: each one is between 14.5 and 16.6% deviants [dots].”</li><li>“So a model that always says standard is 84.3% accurate while finding nothing. A useful model can even score lower: catching 70% of deviants while flagging 20% of standards is about 78% accurate.”</li><li>“So we use AUC, which ranks deviants above standards across all thresholds, and balanced accuracy, and we weight the classes equally in training.”</li></ul><p class="nx">Transition: “Next, the features themselves.”</p><div class=\"nh\">If asked</div><ul><li>Why above 15.3% by design: the first 8 trials of each block, all standards, were dropped (notebook 3.1).</li><li>Classical participants kept fewer trials (1,275 vs 1,326), mostly from button presses inside the window (36 vs 4 per participant; sub-008, sub-029, sub-027). Appendix slide 22.</li></ul>"""))

slides.append(("s06", f"""
  <section data-sid="s06" class="slide split">
    <h1>Features differ 10× in scale, and 3 are exact combinations of others</h1>
    <p class="sub">EDA · Feature distributions and correlation</p>
    <div class="body" style="margin-top:30px">
      <div class="main chartbox" style="flex:0 0 760px; justify-content:center">{chart_sd_strip()}</div>
      <div class="cards" style="justify-content:center">
        <div class="rbox compact"><h3>→ Standardize everything</h3><p>Fitted on training participants only</p></div>
        <div class="rbox compact"><h3>Average reference</h3><p>In each window the 9 regional amplitudes, weighted by channel count, sum to exactly 0</p></div>
        <div class="rbox compact"><h3>→ Regularization required</h3><p>No unique fit without it; read importance by feature group</p></div>
      </div>
    </div>
  </section>""", """<div class="nh">Say · ~40 s</div><ul><li>“Amplitude features [grey dots] vary about ten times more than power features [crimson], so we standardize everything, inside the model pipeline so it's fitted on training participants only.”</li><li>“The correlations held a surprise: because of the average reference, the nine regional amplitudes in each window add up to exactly zero. So three of our 63 features are exact combinations of the others.”</li><li>“That means an unregularized model has no unique answer: regularization is required, and we judge feature importance by groups, not single coefficients.”</li></ul><p class="nx">Transition: “The biggest finding was about people.”</p><div class=\"nh\">If asked</div><ul><li>Condition number of the correlation matrix: 7.8 × 10¹⁶ (notebook 3.3). Largest weighted sum 0.000004 µV.</li><li>Amplitude: skew near 0 but heavy tails (excess kurtosis 1–10), all values passed the 150 µV rule, kept. Power is near normal after the Milestone 2 log (alpha before the log: skew 3.6).</li><li>Power features overlap strongly across regions (alpha 0.79 on average); amplitude and power are uncorrelated. Heatmap: appendix slide 23.</li></ul>"""))

slides.append(("s07", f"""
  <section data-sid="s07" class="slide">
    <h1>Who a trial came from outweighs whether it was a deviant</h1>
    <p class="sub">EDA · Differences between participants</p>
    <div class="body" style="margin-top:26px">
      <div class="chartbox">{chart_shares()}</div>
    </div>
  </section>""", """<div class="nh">Say · ~35 s</div><ul><li>“For each feature we asked how much of its variance is explained by who the participant is [grey] versus by the label [crimson].”</li><li>“For power features, 36 to 61% is just the person. The label explains at most 0.4% of any feature. So a single trial carries a very weak signal, and we expect a modest AUC.”</li></ul><p class="nx">Transition: “But the weak signal is consistent.”</p><div class=\"nh\">If asked</div><ul><li>Amplitude is only 1.5–4% participant, because each trial was baseline-corrected; spreads still differ 2–4× between people (notebook 3.4).</li><li>Share explained = variance of the group averages / total variance.</li></ul>"""))

slides.append(("s08", f"""
  <section data-sid="s08" class="slide split">
    <h1>Yet theta rises for deviants in all 24 participants</h1>
    <p class="sub">EDA · Differences between participants</p>
    <div class="body" style="margin-top:22px">
      <div class="main chartbox" style="flex:0 0 880px; justify-content:center">{chart_theta()}</div>
      <div class="cards" style="justify-content:center">
        <div class="stat"><div class="big md">24 / 24</div><p>participants with higher theta on deviants</p></div>
        <div class="stat"><div class="big md">4×</div><p>spread between people (0.243) vs the effect (0.058)</p></div>
        <div class="rbox compact"><h3>→ Standardize each participant</h3><p>Own mean and SD, no labels</p></div>
      </div>
    </div>
  </section>""", """<div class="nh">Say · ~40 s</div><ul><li>“Each row is a participant: grey is their average theta on standards, crimson on deviants. Theta is higher for deviants in every single person.”</li><li>“But the differences between people are four times bigger than the effect, so pooled together they hide it.”</li><li>“So we standardize each participant's features with their own mean and SD. That uses no labels, so nothing leaks between people. The assumption: we have a batch of a new person's trials before predicting, like a calibration recording.”</li></ul><p class="nx">Transition: “Last EDA question: the two kinds of deviant.”</p><div class=\"nh\">If asked</div><ul><li>It nearly doubles theta's condition share (median 0.15% → 0.28%). Measured effect on the model: appendix slide 20.</li></ul>"""))

slides.append(("s09", f"""
  <section data-sid="s09" class="slide split">
    <h1>Both deviant types change the same features, so we merge them</h1>
    <p class="sub">EDA · Exemplar vs function</p>
    <div class="body" style="margin-top:22px">
      <div class="main chartbox" style="flex:0 0 640px; justify-content:center">{chart_effects()}</div>
      <div class="cards" style="justify-content:center">
        <div class="stat"><div class="big md">r = 0.94</div><p>between exemplar and function effects across 63 features</p></div>
        <div class="stat"><div class="big md">0 / 63</div><p>features differ reliably (Bonferroni)</p></div>
        <div class="rbox compact"><h3>Question (b), reworded</h3><p>Is the response to function deviants <b>stronger</b>?</p></div>
      </div>
    </div>
  </section>""", """<div class="nh">Say · ~35 s</div><ul><li>“Each dot is a feature: how much exemplar deviants change it [x] against function deviants [y]. They line up on the diagonal, correlation 0.94.”</li><li>“No feature differs reliably between the two after correcting for 63 tests. So merging them into one deviant class is justified.”</li><li>“Function effects are slightly larger, and participants caught function deviants more often, 75–77% versus 64–68%. So we reworded secondary question (b): is the response to function deviants stronger?”</li></ul><p class="nx">Transition: “With that, the baseline.”</p><div class=\"nh\">If asked</div><ul><li>Effects averaged per participant first, so each person counts once; Bonferroni |t| > 3.86 for 63 tests over 24 participants. 11 features pass for function, 7 for exemplar (notebook 3.5).</li></ul>"""))

slides.append(("s10", """
  <section data-sid="s10" class="slide pmeth">
    <h1>Baseline: L2 logistic regression, CV grouped by participant</h1>
    <p class="sub">Baseline · Method</p>
    <div class="body" style="margin-top:30px">
      <div class="grid2" style="gap:30px; align-items:start">
        <div style="display:flex; flex-direction:column; gap:16px">
          <div class="dhead">Model</div>
          <div class="rbox compact"><h3>L2 logistic regression</h3><p>Simple, interpretable; the penalty handles overlapping features. C tuned from 0.0001 to 100</p></div>
          <div class="rbox compact"><h3>Always standard</h3><p>The floor: AUC 0.5, balanced accuracy 50%</p></div>
        </div>
        <div style="display:flex; flex-direction:column; gap:16px">
          <div class="dhead">Preprocessing, two versions</div>
          <div class="rbox compact"><h3>Pooled scaling</h3><p>One scaler, fitted on training participants</p></div>
          <div class="rbox compact"><h3>Per-participant standardization</h3><p>Each person's own mean and SD first</p></div>
        </div>
      </div>
      <div class="evalbar" style="grid-template-columns:1.2fr 1fr 1.3fr">
        <div><b>Outer CV</b><span>6 folds × 4 unseen people</span></div>
        <div><b>Inner CV</b><span>Grouped 5-fold, picks C</span></div>
        <div><b>Metrics</b><span>Per-participant &amp; pooled AUC, bal. acc.</span></div>
      </div>
    </div>
  </section>""", """<div class="nh">Say · ~45 s</div><ul><li>“Our baseline is an L2-regularized logistic regression: a weighted sum of the 63 features. It's simple and interpretable, and the penalty is what the correlation finding requires.”</li><li>“We compare it with always-standard, and we try two versions of preprocessing: one scaler for everyone, or standardizing each participant first.”</li><li>“Validation is grouped by participant [bottom bar]: six folds of four people, each scored by a model that never saw them. Inside each fold, a second grouped CV on the 20 training people picks C, so the scored people never influence tuning.”</li></ul><p class="nx">Transition: “Here's how it did.”</p><div class=\"nh\">If asked</div><ul><li>class_weight=\"balanced\", max_iter=1000. Data: all 31,320 kept development trials; dropped rows have no features or would leak the label.</li></ul>"""))

slides.append(("s11", f"""
  <section data-sid="s11" class="slide split">
    <h1>The baseline beats chance in all 24 unseen participants</h1>
    <p class="sub">Baseline · Results (validation)</p>
    <div class="body" style="margin-top:20px">
      <div class="main chartbox" style="flex:0 0 880px; justify-content:center">{chart_auc()}</div>
      <div class="cards" style="justify-content:center">
        <div class="stat"><div class="big md">{float(S["per-participant AUC mean"]):.3f}</div><p>mean per-participant AUC (always standard: 0.5)</p></div>
        <div class="stat"><div class="big md">{float(S["pooled AUC"]):.3f}</div><p>pooled AUC · balanced accuracy {float(S["balanced accuracy"]) * 100:.1f}%</p></div>
        <div class="stat"><div class="big md">24 / 24</div><p>participants above 0.5</p></div>
      </div>
    </div>
  </section>""", f"""<div class="nh">Say · ~45 s</div><ul><li>“Each dot is one participant's AUC, from the fold where they were held out. Every one is to the right of chance [dashed line].”</li><li>“The mean per-participant AUC is {float(S["per-participant AUC mean"]):.3f}, pooled {float(S["pooled AUC"]):.3f}, against 0.5 for always-standard. Modest, as the EDA predicted, but it works in every new person: a cautious yes to our main question.”</li><li>“The range is wide: from 0.50 for sub-033 to 0.76 for sub-021, who stands out.”</li></ul><p class="nx">Transition: “What is the model using?”</p><div class=\"nh\">If asked</div><ul><li>These are validation scores from grouped CV on the 24 development participants; the 6 test participants are untouched.</li><li>Participants who lost the most trials (sub-008 0.575, sub-029 0.545) are mid-pack; groups score the same (Cl 0.579, Imp 0.583).</li><li>Per-participant standardization: same per-person AUC (Wilcoxon p = 0.62) but pooled AUC +0.008, 95% CI [+0.001, +0.015]. Appendix slide 20.</li><li>C barely matters: validation AUC 0.582 for C from 0.001 to 100. Appendix slide 21.</li></ul>"""))

slides.append(("s12", f"""
  <section data-sid="s12" class="slide split">
    <h1>Theta power and late amplitude carry the model</h1>
    <p class="sub">Baseline · Which features matter (validation)</p>
    <div class="body" style="margin-top:30px">
      <div class="main chartbox" style="flex:0 0 720px; justify-content:center">{group_bars}</div>
      <div class="cards" style="justify-content:center">
        <div class="stat"><div class="big md">22 / 24</div><p>participants worse without theta power (−0.023 AUC)</p></div>
        <div class="stat"><div class="big md">0.581</div><p>amplitude + power together (0.555 amplitude alone, 0.559 power alone)</p></div>
      </div>
    </div>
  </section>""", """<div class="nh">Say · ~40 s</div><ul><li>“We removed one feature group at a time and reran the whole cross-validation. [bars] Removing theta power costs the most, 0.023 AUC, worse for 22 of 24 people; late-window amplitude is next.”</li><li>“Alpha, beta, gamma and early amplitude add almost nothing.”</li><li>“Amplitude and power each reach about 0.56 alone and 0.58 together: they're uncorrelated, so they complement each other.”</li></ul><p class="nx">Transition: “Where does it struggle?”</p><div class=\"nh\">If asked</div><ul><li>Alone: theta 0.555, late amplitude 0.548; others 0.498–0.526 (notebook 5.5).</li><li>Both carry late information (0.25–0.4 s), which could include button preparation: that's a planned check (slide 16).</li></ul>"""))

slides.append(("s13", f"""
  <section data-sid="s13" class="slide">
    <h1>Where it struggles: weak single trials, many false alarms</h1>
    <p class="sub">Baseline · Errors (validation)</p>
    <div class="body" style="margin-top:34px">
      <div class="grid2" style="gap:60px; align-items:start">
        <div>
          <div class="dhead" style="margin-bottom:12px">At a 0.5 threshold, % of each true class</div>
          <table class="t base">
            <thead><tr><th></th><th class="num">Called standard</th><th class="num">Called deviant</th></tr></thead>
            <tbody>
              <tr><td>True standard</td><td class="num">{CM[0][0]}%</td><td class="num"><b>{CM[0][1]}%</b></td></tr>
              <tr class="hl"><td>True deviant</td><td class="num">{CM[1][0]}%</td><td class="num"><b>{CM[1][1]}%</b></td></tr>
            </tbody>
          </table>
        </div>
        <div>
          <div class="dhead" style="margin-bottom:12px">By deviant type</div>
          <table class="t base">
            <thead><tr><th></th><th class="num">Caught</th><th class="num">AUC vs standards</th></tr></thead>
            <tbody>
              <tr><td>Exemplar</td><td class="num">{BT["exemplar"]["caught (%)"]}%</td><td class="num">{BT["exemplar"]["per-participant AUC mean"]:.3f}</td></tr>
              <tr class="hl"><td>Function</td><td class="num">{BT["function"]["caught (%)"]}%</td><td class="num"><b>{BT["function"]["per-participant AUC mean"]:.3f}</b></td></tr>
            </tbody>
          </table>
        </div>
      </div>
      <div class="grid2" style="gap:60px; margin-top:34px">
        <div class="rbox compact"><h3>Near chance for 3 people</h3><p>sub-033, sub-012, sub-030</p></div>
        <div class="rbox compact"><h3>A first hint for (b)</h3><p>Function separated a bit better than exemplar</p></div>
      </div>
    </div>
  </section>""", f"""<div class="nh">Say · ~30 s</div><ul><li>“At a 0.5 threshold it catches {CM[1][1]}% of deviants but also flags {CM[0][1]}% of standards. With an AUC of 0.58 that's expected: single trials are noisy.”</li><li>“Three participants are barely above chance. And function deviants are separated a bit better than exemplars, {BT["function"]["per-participant AUC mean"]:.3f} vs {BT["exemplar"]["per-participant AUC mean"]:.3f}, a first hint for question (b). The real test trains separate models.”</li></ul><p class="nx">Transition: “Here's the pipeline every model will go through.”</p><div class=\"nh\">If asked</div><ul><li>Because standards are 5× more common, most trials called deviant are actually standards; a deployed threshold would be chosen on training data.</li></ul>"""))

slides.append(("s14", """
  <section data-sid="s14" class="slide">
    <h1>Every model goes through the same pipeline</h1>
    <p class="sub">Pipeline</p>
    <div class="body" style="margin-top:34px; gap:22px">
      <div class="stations" style="height:150px">
        <div class="stn" style="background:#F1F1F1"><b>1 · Load</b><span>39,061 trials, 63 features, label</span></div>
        <div class="ar">→</div>
        <div class="stn" style="background:#F1F1F1"><b>2 · Split</b><span>24 development / 6 test</span></div>
        <div class="ar">→</div>
        <div class="stn" style="background:#F1F1F1"><b>3 · Standardize</b><span>Each participant, own mean and SD</span></div>
        <div class="ar">→</div>
        <div class="stn" style="background:#F1F1F1"><b>4 · Outer CV</b><span>6 folds × 4 people</span></div>
      </div>
      <div class="stations" style="height:150px">
        <div class="stn" style="background:#F1F1F1"><b>5 · Inner CV</b><span>Grouped 5-fold tuning on the 20</span></div>
        <div class="ar">→</div>
        <div class="stn" style="background:#F1F1F1"><b>6 · Fit</b><span>Scaler + model, balanced classes</span></div>
        <div class="ar">→</div>
        <div class="stn" style="background:#F1F1F1"><b>7 · Score</b><span>Per-participant AUC, pooled AUC, bal. acc.</span></div>
        <div class="ar">→</div>
        <div class="stn" style="background:var(--blush-soft)"><b>8 · Compare, 9 · Test</b><span>Paired per person; option A, B or C</span></div>
      </div>
      <div class="rbox compact"><h3>Assumptions</h3><p>Participants independent, trials not · a new person's unlabeled trials are available · the label is the chord played, not what was heard</p></div>
    </div>
  </section>""", """<div class="nh">Say · ~50 s</div><ul><li>“Every model runs the same nine steps, so scores compare directly. [top row] Load, split off the six test people, standardize each participant, then split the 24 into six folds of four.”</li><li>“[bottom row] Inside each fold we tune on the 20 training people with their own grouped CV, fit the scaler and model, and score the four held-out people.”</li><li>“Models are compared participant by participant with a paired test, and only then do we touch the test set.”</li><li>“The key assumptions [box]: people are independent but their trials aren't, which grouping handles; we need a batch of a new person's trials for standardization; and we classify the chord that was played, even if the participant missed it.”</li></ul><p class="nx">Transition: “Which models go through it next?”</p><div class=\"nh\">If asked</div><ul><li>Other assumptions: fixed windows fit everyone; no drift across the 8 blocks (not yet checked); group isn't a feature because it's tied to gender and recording date (notebook section 6).</li></ul>"""))

slides.append(("s15", """
  <section data-sid="s15" class="slide">
    <h1>Next: random forest and shrinkage LDA</h1>
    <p class="sub">Pipeline · Models and tuning</p>
    <div class="body" style="margin-top:30px">
      <table class="t lim3">
        <thead><tr><th style="width:300px">Model</th><th style="width:560px">Why</th><th>Tuned</th></tr></thead>
        <tbody>
          <tr><td class="lh">Logistic regression</td><td>Baseline: interpretable</td><td>C (flat: 0.001–100)</td></tr>
          <tr><td class="lh">Random forest</td><td>Interactions between regions, non-linear effects</td><td>Min. leaf size; features per split</td></tr>
          <tr><td class="lh">Shrinkage LDA</td><td>Standard for single-trial EEG; handles dependent features</td><td>Shrinkage (auto or fixed)</td></tr>
        </tbody>
      </table>
    </div>
  </section>""", """<div class="nh">Say · ~35 s</div><ul><li>“Tuning C made no difference, so improvement has to come from the model type.”</li><li>“A random forest can capture interactions between regions and non-linear effects a weighted sum can't. Shrinkage LDA, from outside the course, is the standard classifier for single-trial EEG, and its shrinkage handles our exactly dependent features.”</li></ul><p class="nx">Transition: “And the checks we still owe.”</p><div class=\"nh\">If asked</div><ul><li>Random forest: min_samples_leaf 20/50/100, max_features sqrt/0.3, 300 trees, class_weight balanced_subsample.</li><li>LDA: solver lsqr, shrinkage auto (Ledoit-Wolf) or 0.1–0.9, priors [0.5, 0.5] in place of class weights.</li></ul>"""))

slides.append(("s16", """
  <section data-sid="s16" class="slide">
    <h1>Next steps and who does what</h1>
    <p class="sub">Next steps</p>
    <div class="body" style="margin-top:26px">
      <table class="t lim3">
        <thead><tr><th style="width:520px">Task</th><th style="width:560px">Why</th><th>Owner</th></tr></thead>
        <tbody>
          <tr><td class="lh">Random forest, shrinkage LDA</td><td>Beat the baseline per participant</td><td>&nbsp;</td></tr>
          <tr><td class="lh">Theta over 0–0.25 s only</td><td>Rule out button preparation in late signal</td><td>&nbsp;</td></tr>
          <tr><td class="lh">Exemplar and function models</td><td>Secondary question (b), paired per person</td><td>&nbsp;</td></tr>
          <tr><td class="lh">Feature groups, final model</td><td>Secondary question (a)</td><td>&nbsp;</td></tr>
        </tbody>
      </table>
    </div>
  </section>""", """<div class="nh">Say · ~35 s</div><ul><li>“Four next steps. Train the two new models with the same pipeline. Recompute theta over the first 0.25 seconds only, so we can check the signal isn't button preparation. Train separate exemplar and function models for question (b). And repeat the feature-group analysis on the final model for question (a).”</li><li>[Name the owner of each row.]</li></ul><p class="nx">Transition: “We have a few questions for you.”</p>"""))

slides.append(("s17", """
  <section data-sid="s17" class="slide">
    <h1>Questions for our TF</h1>
    <p class="sub">Next steps</p>
    <div class="body" style="margin-top:36px">
      <div class="grid3" style="gap:24px">
        <div class="rbox"><h3>Final evaluation</h3><p>Test once on the 6, nested CV on all 30, or both (the 6 as one fold)?</p></div>
        <div class="rbox"><h3>Calibration</h3><p>Is it fair to standardize a new person with their own unlabeled trials?</p></div>
        <div class="rbox"><h3>Late window</h3><p>Is recomputing theta over 0–0.25 s enough to rule out button preparation?</p></div>
      </div>
    </div>
  </section>""", """<div class="nh">Say · ~30 s</div><ul><li>“Three questions. First, the final evaluation. Testing once on the six held-out people is clean but noisy. Nested CV on all 30 is more stable, but slightly optimistic, because the 24 shaped our design decisions. A third option is to do both: nested CV with the six kept together as one fold, reporting the 30-person score and the never-seen six separately. Which would you recommend?”</li><li>“Second: per-participant standardization needs a batch of a new person's unlabeled trials. Is that a fair assumption?”</li><li>“Third: is recomputing theta over the first 0.25 seconds enough to rule out button preparation?”</li></ul>"""))

slides.append(("s18", """
  <section data-sid="s18" class="slide section">
    <div class="kicker">Thank you</div>
    <h1>Questions?</h1>
    <p class="sub">Group 18</p>
  </section>""", """<p>“Thank you, we're happy to take questions.”</p><div class=\"nh\">Likely questions</div><ul><li>Is 0.58 good? Above chance in 24/24 unseen people; the label explains under 0.5% of any feature (slide 7), so single-trial AUC is expected to be modest.</li><li>Why not leave-one-participant-out? Grouped 6-fold gives the same guarantee (no person in both sets) with fewer fits; every participant still gets an out-of-fold score.</li><li>Does standardizing each participant leak? No labels are used, and only that person's trials.</li></ul>"""))

slides.append(("sAppx", """
  <section data-sid="sAppx" class="slide section">
    <div class="kicker">Appendix</div>
    <h1>Backup</h1>
    <p class="sub">Standardization · penalty · trial drops · correlations · staff conditions · references</p>
  </section>""", """<p>Backup slides, only if asked.</p>"""))

slides.append(("a1", f"""
  <section data-sid="a1" class="slide">
    <h1>Per-participant standardization helps the pooled score only</h1>
    <p class="sub">Appendix · Baseline versions (validation)</p>
    <div class="body" style="margin-top:28px">
      <table class="t base">
        <thead><tr><th style="width:40%">Model</th><th class="num">Pooled AUC</th><th class="num">Balanced acc.</th><th class="num">Per-participant AUC</th><th class="num">Above 0.5</th></tr></thead>
        <tbody>
          <tr><td>Always standard</td><td class="num">0.500</td><td class="num">50.0%</td><td class="num">0.500</td><td class="num">0 / 24</td></tr>
          <tr><td>Logistic, pooled scaling</td><td class="num">0.573</td><td class="num">55.1%</td><td class="num">0.581 ± 0.049</td><td class="num">24 / 24</td></tr>
          <tr class="hl"><td>Logistic, per-participant standardization</td><td class="num"><b>0.580</b></td><td class="num"><b>56.1%</b></td><td class="num">0.581 ± 0.050</td><td class="num">24 / 24</td></tr>
        </tbody>
      </table>
      <div class="caption">Per participant: +0.001 on average, better for {D["auc_diff"]["better"]} of 24, Wilcoxon p = {D["auc_diff"]["p"]:.2f}. Pooled: +0.008, 95% CI [+{D["pooled_diff"]["low"]:.3f}, +{D["pooled_diff"]["high"]:.3f}], 1,000 bootstrap samples of participants.</div>
    </div>
  </section>""", """<div class="nh">If asked</div><ul><li>“Within one person, shifting and rescaling all their features barely changes which of their trials rank highest, so per-person AUC is the same. What it fixes is comparability between people: a probability of 0.6 means the same for everyone, so the pooled AUC and balanced accuracy go up.”</li></ul>"""))

slides.append(("a2", f"""
  <section data-sid="a2" class="slide split">
    <h1>Validation AUC is flat for C from 0.001 to 100</h1>
    <p class="sub">Appendix · Penalty strength (validation)</p>
    <div class="body" style="margin-top:30px">
      <div class="main chartbox" style="flex:0 0 900px; justify-content:center">{chart_penalty()}</div>
      <div class="cards" style="justify-content:center">
        <div class="stat"><div class="big md">0.582</div><p>validation AUC for every C from 0.001 to 100</p></div>
        <div class="stat"><div class="big md">~0.02</div><p>SD between folds, 100× the differences between C values</p></div>
      </div>
    </div>
  </section>""", """<div class="nh">If asked</div><ul><li>“That's why one outer fold picked C = 100 while the others picked 0.001: the choice is essentially random. With 26,000 training trials and 63 features the coefficients are well determined; the penalty mainly resolves the exact dependencies.”</li></ul>"""))

dr = D["drops"]
slides.append(("a3", f"""
  <section data-sid="a3" class="slide">
    <h1>Classical participants lost more trials, mostly to button presses</h1>
    <p class="sub">Appendix · Trial drops by group (development set)</p>
    <div class="body" style="margin-top:28px">
      <table class="t base">
        <thead><tr><th style="width:44%">Average per participant</th><th class="num">Classical (10)</th><th class="num">Improvisers (14)</th></tr></thead>
        <tbody>
          <tr><td>Kept</td><td class="num">{dr["Cl"]["kept"]:,.1f}</td><td class="num">{dr["Imp"]["kept"]:,.1f}</td></tr>
          <tr class="hl"><td>Button press in window</td><td class="num"><b>{dr["Cl"]["button press in window"]}</b></td><td class="num">{dr["Imp"]["button press in window"]}</td></tr>
          <tr><td>Too noisy</td><td class="num">{dr["Cl"]["too noisy"]}</td><td class="num">{dr["Imp"]["too noisy"]}</td></tr>
          <tr><td>First 8 of block</td><td class="num">{dr["Cl"]["first 8 of block"]}</td><td class="num">{dr["Imp"]["first 8 of block"]}</td></tr>
          <tr><td>Not recorded</td><td class="num">{dr["Cl"]["not recorded"]}</td><td class="num">{dr["Imp"]["not recorded"]}</td></tr>
          <tr><td>Near block edge</td><td class="num">{dr["Cl"]["near block edge"]}</td><td class="num">{dr["Imp"]["near block edge"]}</td></tr>
        </tbody>
      </table>
      <div class="caption">Most button-press drops come from sub-008 (176), sub-029 (75) and sub-027 (58). Their AUCs are mid-pack (0.575, 0.545, 0.560).</div>
    </div>
  </section>""", """<div class="nh">If asked</div><ul><li>“The gap isn't group size: each person heard 1,440 trials. A few classical participants pressed during the middle chord far more often, either false alarms or late presses for the previous trial. It's one more reason group comparisons stay exploratory.”</li></ul>"""))

slides.append(("a4", f"""
  <section data-sid="a4" class="slide split">
    <h1>Power overlaps across regions; amplitude and power don't</h1>
    <p class="sub">Appendix · Feature correlations (development set)</p>
    <div class="body" style="margin-top:20px">
      <div class="main chartbox" style="flex:0 0 640px; justify-content:center">{chart_heatmap()}</div>
      <div class="cards" style="justify-content:center">
        <div class="stat"><div class="big md">0.79</div><p>average alpha correlation between regions</p></div>
        <div class="stat"><div class="big md">≈ 0</div><p>amplitude–power correlations (−0.07 to 0.09)</p></div>
        <div class="rbox compact"><h3>Colour</h3><p>Crimson positive, grey negative</p></div>
      </div>
    </div>
  </section>""", """<div class="nh">If asked</div><ul><li>“Neighbouring amplitude regions go together and front and back are opposite, down to −0.78. Power within a band moves together across the head. Amplitude and power are unrelated, which is why combining them helps.”</li></ul>"""))

slides.append(("a5", """
  <section data-sid="a5" class="slide">
    <h1>How we meet the staff conditions</h1>
    <p class="sub">Appendix · Milestone 2 conditions</p>
    <div class="body" style="margin-top:24px">
      <table class="t base">
        <thead><tr><th style="width:42%">Condition</th><th>How we meet it</th></tr></thead>
        <tbody>
          <tr><td>Clean raw EEG and extract features</td><td>12 documented steps; 63 features per event</td></tr>
          <tr><td>Signal processing isn't taught</td><td>Standard MNE functions, each choice tested and explained</td></tr>
          <tr><td>One row per event within ~2 weeks</td><td>features.csv: 43,200 rows × 75 columns</td></tr>
          <tr class="hl"><td>Keep each participant in one fold</td><td>CV grouped by participant; scaling and tuning on training people only</td></tr>
        </tbody>
      </table>
    </div>
  </section>""", """<div class="nh">If asked</div><ul><li>From the Milestone 2 revised proposal, section 5. In this milestone, grouping by participant also covers the inner tuning loop and the per-participant standardization.</li></ul>"""))

slides.append(("refs", """
  <section data-sid="refs" class="slide">
    <h1>References</h1>
    <p class="sub">Appendix</p>
    <div class="body" style="margin-top:30px">
      <div class="refs">
        <p>[1] Koelsch S, Gunter T, Friederici AD, Schröger E. Brain indices of music processing: “nonmusicians” are musical. <i>Journal of Cognitive Neuroscience</i> 2000;12(3):520–541.</p>
        <p>[2] Goldman A, Jackson T, Sajda P. Improvisation experience predicts how musicians categorize musical structures. <i>Psychology of Music</i> 2020;48(1):18–34.</p>
        <p>[3] EEG: Improvisation and Musical Structures. NEMAR dataset on003570, v1.0.0 (copy of OpenNeuro ds003570). doi.org/10.82901/nemar.on003570</p>
      </div>
    </div>
  </section>""", """<p>Backup slide, only if asked.</p>"""))


# ---------- assemble ----------

html = TEMPLATE.read_text()
html = html.replace("<title>Deck Title</title>", "<title>Detecting Musical Surprise in EEG · Milestone 3</title>", 1)
html = html.replace('const DECK_ID = "new-deck-id";', 'const DECK_ID = "harmonic-eeg-ms3";', 1)
html = html.replace('const DECK_TITLE = "Deck Title";', 'const DECK_TITLE = "Detecting Musical Surprise in EEG";', 1)

start = html.index('<section data-sid="t01"')
end = html.index("</div>\n</div>\n\n<script>window.OFFLINE_NOTES")
html = html[:start] + "\n".join(s[1].strip() for s in slides) + "\n\n" + html[end:]

notes = {sid: note for sid, _, note in slides}
notes_js = json.dumps(notes, ensure_ascii=False).replace("</", "<\\/")
html = re.sub(r"<script>window\.OFFLINE_NOTES = .*?; window\.OFFLINE_NOTES_VER = \"\d+\";</script>",
              lambda m: f'<script>window.OFFLINE_NOTES = {notes_js}; window.OFFLINE_NOTES_VER = "{sys.argv[1] if len(sys.argv) > 1 else "1"}";</script>',
              html, count=1, flags=re.S)


# Shared notes: when the deck is opened as a claude.ai artifact, notes live in the artifact's database,
# so everyone it is shared with (Contributor or above) sees and edits the same notes. Opened as a local
# file, the notes in the file are shown and edits stay in that browser, as before.
OLD_NOTES_START = """    if (!window.claude || !window.claude.use) { notesState = "unavailable"; renderNotes(); return; }
    const user = await window.claude.use("user");
    const owner = user ? await user.isOwner() : false;
    if (!owner) { notesState = "private"; renderNotes(); return; }
    const db = await window.claude.use("db");
    if (!db) { notesState = "unavailable"; renderNotes(); return; }
    notesDb = db;"""
assert OLD_NOTES_START in html
html = html.replace(OLD_NOTES_START, """    notesState = "unavailable"; renderNotes(); return;""", 1)
OLD_OFFLINE_RETURN = """      notesBtn.hidden = false; notesState = "ready"; setStat(""); renderNotes();"""
assert OLD_OFFLINE_RETURN in html
html = html.replace(OLD_OFFLINE_RETURN, OLD_OFFLINE_RETURN + """
      if (window.claude && window.claude.use) window.claude.use("db").then(db => {
        if (!db) return;
        // On claude.ai: the file's notes are the starting point, the shared database overrides them
        notesDb = db;
        Object.keys(NOTES).forEach(k => delete NOTES[k]);
        Object.assign(NOTES, window.OFFLINE_NOTES);
        db.collection("notes").onSnapshot(qs => {
          qs.docs.forEach(d => { const v = d.data(); if (v && typeof v.html === "string" && !(saving[d.id] || timers[d.id])) NOTES[d.id] = v.html; });
          setStat("Shared notes: edits are saved for everyone");
          renderNotes();
        }, () => setStat("Shared notes can't be reached; showing the notes in the file"));
      }).catch(() => {});""", 1)

(HERE / "deck.html").write_text(html)
print(f"Wrote {HERE / 'deck.html'}: {len(slides)} slides")
