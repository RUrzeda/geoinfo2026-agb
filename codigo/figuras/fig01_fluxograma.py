#!/usr/bin/env python3
"""Diagrama da metodologia.

Gera figuras/fluxograma.svg e, quando cairosvg esta instalado,
figuras/fluxograma.pdf.

O diagrama e desenhado no tamanho final de impressao: a largura do canvas e
escolhida para que a fonte dos blocos saia em torno de 7 pt quando a figura
ocupa a largura do texto. O modo --check imprime, para cada rotulo, a fracao da
caixa que o texto ocupa, de modo a flagrar transbordo.

Uso: python fig01_fluxograma.py [--check]
"""
import sys
from PIL import ImageFont

# ---------------------------------------------------------------- parameters
CANVAS_W   = 1180          # px; printed at 426.79 pt  ->  0.3617 pt/px
TEXTWIDTH  = 426.79135     # pt, largura do texto
BODY_PT    = 12.0

F_DTL, F_TTL, F_TTLL, F_SEC = 20, 23, 26, 22     # px

PAD_SEC    = 15            # padding inside a section container
GAP_SEC    = 15            # between section containers
GAP_ARROW  = 20            # vertical room for a connector arrow
GAP_BOX    = 14            # between sibling boxes
MARGIN     = 16            # canvas margin
BAR_W      = 58            # rotated side-label bar
LH_DTL, LH_TTL = 25, 27    # line heights
BOX_PAD_Y  = 12            # vertical padding inside a box
BOX_PAD_X  = 14            # horizontal padding inside a box

PLACED = []
PANEL_TITLES = []

FONTS = {
    "reg": ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", 100),
    "bld": ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 100),
}

def tw(text, px, bold=True):
    """Width in px of `text` rendered at `px` in Liberation Sans."""
    f = FONTS["bld"] if bold else FONTS["reg"]
    return f.getlength(text) * px / 100.0

def pt(px):
    return px * TEXTWIDTH / CANVAS_W

# ---------------------------------------------------------------- box model
class Box:
    def __init__(self, title, details=(), tsize=F_TTL, fill="#FFFFFF",
                 stroke="#DCE6F5", accent="#2563EB", tfill=None):
        self.title, self.details, self.tsize = title, list(details), tsize
        self.fill, self.stroke, self.accent, self.tfill = fill, stroke, accent, tfill
        self.x = self.y = self.w = 0
        self.hfix = None

    @property
    def nat_h(self):
        return BOX_PAD_Y * 2 + LH_TTL + LH_DTL * len(self.details)

    @property
    def h(self):
        return self.hfix or self.nat_h

    def min_w(self):
        need = tw(self.title, self.tsize, bold=True)
        for d in self.details:
            need = max(need, tw(d, F_DTL, bold=False))
        return need + BOX_PAD_X * 2

    def svg(self):
        PLACED.append(self)
        o = []
        o.append(f'<rect x="{self.x}" y="{self.y}" width="{self.w}" height="{self.h}" rx="9" '
                 f'fill="{self.fill}" stroke="{self.stroke}" stroke-width="1.3"/>')
        o.append(f'<rect x="{self.x}" y="{self.y+10}" width="4" height="{self.h-20}" rx="2" '
                 f'fill="{self.accent}"/>')
        cx = self.x + self.w / 2
        base = (self.y + (self.h - self.nat_h) / 2
                + BOX_PAD_Y + self.tsize * 0.80)
        tf = f' fill="{self.tfill}"' if self.tfill else ""
        o.append(f'<text x="{cx}" y="{base:.1f}" text-anchor="middle">')
        o.append(f'  <tspan x="{cx}" font-size="{self.tsize}" font-weight="700"{tf}>'
                 f'{self.title}</tspan>')
        for d in self.details:
            o.append(f'  <tspan x="{cx}" dy="{LH_DTL}" font-size="{F_DTL}" font-weight="500" '
                     f'fill="#475569">{d}</tspan>')
        o.append('</text>')
        return o

def stack(boxes, x, y, w, gap=GAP_ARROW, arrows=True):
    """Lay boxes out vertically, return (svg, bottom_y)."""
    o = []
    for i, b in enumerate(boxes):
        b.x, b.y, b.w = x, y, w
        o += b.svg()
        y += b.h
        if i < len(boxes) - 1:
            if arrows:
                o.append(f'<line x1="{x+w/2}" y1="{y+3}" x2="{x+w/2}" y2="{y+gap-3}" '
                         f'stroke="#8494A8" stroke-width="2" marker-end="url(#arrow)"/>')
            y += gap
    return o, y

def row(boxes, x, y, total_w, gap=GAP_BOX, prop=False):
    """Lay boxes out side by side. prop=True sizes them by content width."""
    o = []
    n = len(boxes)
    avail = total_w - gap * (n - 1)
    if prop:
        need = [b.min_w() for b in boxes]
        widths = [avail * m / sum(need) for m in need]
    else:
        widths = [avail / n] * n
    hmax = max(b.nat_h for b in boxes)
    for b, w in zip(boxes, widths):
        b.x, b.y, b.w, b.hfix = x, y, w, hmax
        o += b.svg()
        x += w + gap
    return o, y + hmax

# ---------------------------------------------------------------- content
SEC = [
    ("Field data and predictor variables",      "#1D4ED8", "#F7FAFF", "#E8F0FE"),
    ("Data preparation and model fitting",      "#4338CA", "#F8F7FF", "#EEF2FF"),
    ("Geographic validation and interpretation", "#047857", "#F6FDFA", "#ECFDF5"),
]
MOD = [("Structure (5)",  "#F5F3FF", "#DDD6FE", "#7C3AED", "#5B21B6"),
       ("Optical (21)",   "#F0FDF4", "#BBF7D0", "#16A34A", "#15803D"),
       ("SAR C-band (4)", "#ECFEFF", "#A5F3FC", "#0891B2", "#0E7490"),
       ("SAR L-band (2)", "#EFF6FF", "#BFDBFE", "#2563EB", "#1D4ED8"),
       ("Topography (3)", "#FFFBEB", "#FDE68A", "#D97706", "#B45309"),
       ("Climate (4)",    "#FFF1F2", "#FECDD3", "#DB2777", "#BE123C")]

def build():
    body, checks, sec_fs = [], [], []
    inner_x = MARGIN + BAR_W + 10
    inner_w = CANVAS_W - inner_x - MARGIN
    cont_x, cont_w = inner_x, inner_w
    col_x = cont_x + PAD_SEC
    col_w = cont_w - PAD_SEC * 2
    y = MARGIN
    sections = []

    # ---- section 1 -------------------------------------------------------
    # the sample flow runs down the left column; the six predictor modalities
    # sit inside a bordered panel on the right whose header is the extraction
    # step, so the connector that leaves "Final dataset" has a visible target.
    s1 = []
    left_w  = round(col_w * 0.50)
    right_w = col_w - left_w - GAP_BOX * 2
    rx = col_x + left_w + GAP_BOX * 2
    flow = [
        Box("IFN-Brasil", ["Biomass and Carbon Panel (Sep/2025 edition)"], F_TTLL),
        Box("Filter of SUs", ["classes 112 or 113 in \u2265 50% of subplots"]),
        Box("Final dataset \u2013 460 SUs", ["Amazon = 192", "Cerrado = 268"], F_TTLL),
        Box("Response variable", ["Mean AGB per SU"]),
    ]
    o, y1 = stack(flow, col_x, y + PAD_SEC, left_w)
    s1 += o

    # predictor panel: header + 3 x 2 grid of modalities
    PANEL_PAD = 14
    ptitle = "Extraction in Google Earth Engine"
    mods = [Box(n, [], F_TTL, f, st, a, tf) for n, f, st, a, tf in MOD]
    grid_h = 3 * mods[0].h + 2 * GAP_BOX
    panel_h = PANEL_PAD * 2 + LH_TTL + 8 + grid_h
    panel_y = y + PAD_SEC + max(0, ((y1 - (y + PAD_SEC)) - panel_h) / 2)
    s1.append(f'<rect x="{rx}" y="{panel_y:.1f}" width="{right_w}" height="{panel_h}" '
              f'rx="12" fill="#FFFFFF" stroke="#DCE6F5" stroke-width="1.3"/>')
    s1.append(f'<text x="{rx+right_w/2}" y="{panel_y+PANEL_PAD+F_TTL*0.80:.1f}" '
              f'text-anchor="middle" font-size="{F_TTL}" font-weight="700" '
              f'fill="#0F172A">{ptitle}</text>')
    PANEL_TITLES.append((ptitle, F_TTL, right_w - PANEL_PAD * 2))
    gy = panel_y + PANEL_PAD + LH_TTL + 8
    gx, gw = rx + PANEL_PAD, right_w - PANEL_PAD * 2
    for i in range(0, 6, 2):
        o, gy = row(mods[i:i+2], gx, gy, gw)
        s1 += o
        gy += GAP_BOX
    gy -= GAP_BOX

    # fork at the final dataset: down to the response variable, right to the panel
    fd = flow[2]
    s1.append(f'<line x1="{col_x+left_w+3}" y1="{fd.y+fd.h/2}" x2="{rx-3}" '
              f'y2="{fd.y+fd.h/2}" stroke="#8494A8" stroke-width="2" '
              f'marker-end="url(#arrow)"/>')
    sections.append((y, max(y1, panel_y + panel_h) - y + PAD_SEC, s1, 0))
    y = max(y1, panel_y + panel_h) + PAD_SEC + GAP_SEC

    # ---- section 2 -------------------------------------------------------
    s2 = []
    f1 = Box("In each fold", ["Median imputation computed only on training set"])
    f2 = Box("Variable selection", ["RFECV with Random Forest – minimum of 5 predictors"])
    GAP_ABL = 30            # wide enough for the connector to show a shaft
    sel_w = round(col_w * 0.62)
    abl_w = col_w - sel_w - GAP_ABL
    o, y2 = stack([f1, f2], col_x, y + PAD_SEC, sel_w)
    s2 += o
    abl = Box("Ablation by groups", ["eight variable configurations"])
    abl.x, abl.y, abl.w = col_x + sel_w + GAP_ABL, f2.y, abl_w
    s2 += abl.svg()
    s2.append(f'<line x1="{col_x+sel_w+4}" y1="{f2.y+f2.h/2}" x2="{abl.x-4}" y2="{f2.y+f2.h/2}" '
              f'stroke="#8494A8" stroke-width="2" marker-end="url(#arrow)"/>')
    models = [Box("Random Forest (RF)", [], F_TTL, accent="#4F46E5"),
              Box("XGBoost (XGB)", [], F_TTL, accent="#4F46E5"),
              Box("Voting", ["average RF + XGB"], F_TTL, accent="#7C3AED"),
              Box("Baseline linear", ["AGB ~ ETH"], F_TTL, "#F8FAFC", "#DDE3F0", "#94A3B8")]
    s2.append(f'<line x1="{col_x+sel_w/2}" y1="{y2+3}" x2="{col_x+sel_w/2}" y2="{y2+GAP_ARROW-3}" '
              f'stroke="#8494A8" stroke-width="2" marker-end="url(#arrow)"/>')
    o, y2 = row(models, col_x, y2 + GAP_ARROW, col_w, prop=True)
    s2 += o
    cv = Box("Random validation – nested CV",
             ["5 outer folds × 3 inner folds; hyperparameters tuned internally"])
    # bus: a stub under each model, one horizontal rail, one arrow into the CV box
    GAP_BUS = 32
    bus_y = y2 + 11
    for b in models:
        bx = b.x + b.w / 2
        s2.append(f'<line x1="{bx:.1f}" y1="{y2}" x2="{bx:.1f}" y2="{bus_y}" '
                  f'stroke="#8494A8" stroke-width="2"/>')
    x_lo = models[0].x + models[0].w / 2
    x_hi = models[-1].x + models[-1].w / 2
    s2.append(f'<line x1="{x_lo:.1f}" y1="{bus_y}" x2="{x_hi:.1f}" y2="{bus_y}" '
              f'stroke="#8494A8" stroke-width="2"/>')
    s2.append(f'<line x1="{col_x+col_w/2}" y1="{bus_y}" x2="{col_x+col_w/2}" '
              f'y2="{y2+GAP_BUS-3}" stroke="#8494A8" stroke-width="2" '
              f'marker-end="url(#arrow)"/>')
    o, y2 = stack([cv], col_x, y2 + GAP_BUS, col_w)
    s2 += o
    sections.append((y, y2 - y + PAD_SEC, s2, 1))
    y = y2 + PAD_SEC + GAP_SEC

    # ---- section 3 -------------------------------------------------------
    s3 = []
    lw = round(col_w * 0.44)
    rw = col_w - lw - GAP_BOX
    left = [Box("Performance", ["R², RMSE, MAE and R² OOF"], F_TTL, accent="#059669"),
            Box("Geographic validation", ["LOBO (leave-one-biome-out)",
                                          "LOSO (leave-one-state-out)"], F_TTL, accent="#059669")]
    o, y3a = stack(left, col_x, y + PAD_SEC, lw, gap=GAP_BOX, arrows=False)
    s3 += o
    right = [Box("SHAP", ["predictor contribution (34 fixed variables)"],
                 F_TTL, "#F0FDFA", "#CCFBF1", "#0D9488"),
             Box("Tree-spread limits", ["percentiles 0.10 and 0.90 – nominal coverage of 80%"],
                 F_TTL, "#F0FDFA", "#CCFBF1", "#0D9488"),
             Box("Scale sensitivity", ["12 buffer combinations; 20–100 m, GEDI 250–1000 m"],
                 F_TTL, "#F0FDFA", "#CCFBF1", "#0D9488")]
    o, y3b = stack(right, col_x + lw + GAP_BOX, y + PAD_SEC, rw, gap=GAP_BOX, arrows=False)
    s3 += o
    sections.append((y, max(y3a, y3b) - y + PAD_SEC, s3, 2))
    y = max(y3a, y3b) + PAD_SEC

    canvas_h = y + MARGIN

    # ---- assemble --------------------------------------------------------
    out = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{CANVAS_W}" height="{canvas_h}" '
        f'viewBox="0 0 {CANVAS_W} {canvas_h}" shape-rendering="geometricPrecision" '
        'text-rendering="geometricPrecision" role="img" aria-labelledby="title desc">',
        '<title id="title">Methodology flowchart</title>',
        '<desc id="desc">Flowchart with field data and predictor variables, data '
        'preparation and model fitting, geographic validation and interpretation.</desc>',
        '<defs>',
        '  <marker id="arrow" markerWidth="8" markerHeight="8" refX="8" refY="4"',
        '          orient="auto" markerUnits="userSpaceOnUse">',
        '    <path d="M0,0 L8,4 L0,8 Z" fill="#8494A8"/>',
        '  </marker>',
        '  <style>',
        '    text{font-family:Helvetica,Arial,"Liberation Sans",sans-serif}',
        '  </style>',
        '</defs>',
        f'<rect x="0" y="0" width="{CANVAS_W}" height="{canvas_h}" fill="#ffffff"/>',
    ]
    for (sy, sh, sbody, idx) in sections:
        name, colr, bg, barbg = SEC[idx]
        out.append(f'<rect x="{cont_x}" y="{sy}" width="{cont_w}" height="{sh}" rx="10" '
                   f'fill="{bg}" stroke="#E3EAF3" stroke-width="1.3"/>')
        out.append(f'<rect x="{MARGIN}" y="{sy}" width="{BAR_W}" height="{sh}" rx="21" '
                   f'fill="{barbg}"/>')
        # split at the point that minimises the longer line, then shrink the
        # font until both lines fit along the height of the side bar
        words = name.split()
        l1, l2 = min(((" ".join(words[:k]), " ".join(words[k:]))
                      for k in range(1, len(words))),
                     key=lambda t: max(tw(t[0], F_SEC), tw(t[1], F_SEC)))
        fs = F_SEC
        while fs > 14 and max(tw(l1, fs), tw(l2, fs)) > sh - 30:
            fs -= 1
        cyy = sy + sh / 2
        out.append(f'<g transform="translate({MARGIN+BAR_W/2},{cyy}) rotate(-90)">')
        # rotate(-90): canvas_x = cx + y_local, so the two baselines straddle the bar
        out.append(f'  <text x="0" y="-1" text-anchor="middle" font-size="{fs}" '
                   f'font-weight="700" fill="{colr}">')
        out.append(f'    <tspan x="0" dy="0">{l1}</tspan>')
        out.append(f'    <tspan x="0" dy="{fs+2}">{l2}</tspan>')
        out.append('  </text>')
        out.append('</g>')
        checks.append((name, tw(l1, fs), tw(l2, fs), sh - 30))
        sec_fs.append((name, fs))
        out += sbody
    out.append('</svg>')
    return "\n".join(out) + "\n", canvas_h, checks, sec_fs

def main():
    svg, canvas_h, checks, sec_fs = build()
    print(f"canvas       : {CANVAS_W} x {canvas_h} px")
    print(f"printed      : {TEXTWIDTH:.1f} x {pt(canvas_h):.1f} pt  at \\linewidth")
    print(f"font on page : dtl {pt(F_DTL):.2f} pt | ttl {pt(F_TTL):.2f} pt | "
          f"ttl-l {pt(F_TTLL):.2f} pt   (body {BODY_PT} pt)")
    for n, f in sec_fs:
        print(f"               section label {pt(f):.2f} pt  ({f} px)  {n!r}")
    bad = [(n, a, b, h) for n, a, b, h in checks if max(a, b) > h]
    for n, a, b, h in bad:
        print(f"  !! side label too long: {n!r} needs {max(a,b):.0f} px, bar has {h:.0f}")
    for t, fs, avail in PANEL_TITLES:
        need = tw(t, fs, bold=True)
        flag = "  !! OVERFLOW" if need > avail else ""
        print(f"panel header : {need:.0f} / {avail:.0f} px  {t!r}{flag}")
    worst = sorted(((b.min_w() / b.w, b) for b in PLACED), key=lambda t: t[0], reverse=True)
    print(f"\nwidest content inside its box ({len(PLACED)} boxes):")
    for use, b in worst[:6]:
        flag = "  !! OVERFLOW" if use > 1 else ""
        print(f"  {use*100:5.1f}%  w={b.w:5.0f}  {b.title[:44]!r}{flag}")
    if any(u > 1 for u, _ in worst):
        print("\n*** at least one box overflows ***")
    if "--check" not in sys.argv:
        import pathlib, cairosvg
        out = pathlib.Path(__file__).resolve().parents[2] / "figuras"
        out.mkdir(exist_ok=True)
        (out / "fluxograma.svg").write_text(svg, encoding="utf-8")
        cairosvg.svg2pdf(url=str(out / "fluxograma.svg"),
                         write_to=str(out / "fluxograma.pdf"))
        print("wrote fluxograma.svg + fluxograma.pdf")

if __name__ == "__main__":
    main()
