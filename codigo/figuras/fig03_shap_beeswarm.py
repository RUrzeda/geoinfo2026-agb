#!/usr/bin/env python3
"""Beeswarm dos valores SHAP out-of-fold.

Os 15 preditores de maior |SHAP| medio aparecem individualmente e os 19
restantes sao somados em uma linha unica, sem que nenhum seja descartado. A
altura de dossel ETH vai em painel e escala proprios, porque varia de -55 a
+117 t/ha enquanto os demais ficam entre -16 e +44; em um eixo unico os outros
33 preditores ficariam comprimidos em torno de zero. A cor segue a escala
viridis, perceptualmente uniforme e legivel por quem tem deficiencia de visao
de cores.

O beeswarm e desenhado diretamente, e nao por shap.summary_plot, porque a
escala dividida nao e alcancavel por aquela API.

Entradas : dados/shap_values.csv
           dados/shap_importancia.csv
           dados/ifn_features_gee.csv
Saida    : figuras/shap_beeswarm.png
Uso      : python fig03_shap_beeswarm.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

import figstyle as fs

fs.use_style()

N_TOP = 15
CMAP = plt.get_cmap("viridis")

LABELS_EN = {
    "canopy_height_eth": "ETH canopy height (m)",
    "mvh_hunter":        "Hunter GSVH (m)",
    "elevation":         "Elevation (m)",
    "PALSAR_HH":         "PALSAR HH (dB)",
    "gedi_agbd":         "GEDI AGBD (t ha⁻¹)",
    "PALSAR_HV":         "PALSAR HV (dB)",
    "VV":                "Sentinel-1 VV (dB)",
    "gedi_rh98":         "GEDI RH98 (m)",
    "NDI45":             "NDI45",
    "VV_VH":             "Sentinel-1 VV/VH",
    "B12":               "Sentinel-2 B12 (SWIR2)",
    "slope":             "Slope (°)",
    "NDVI":              "NDVI",
    "VH":                "Sentinel-1 VH (dB)",
    "aspect":            "Aspect (°)",
}

shap = pd.read_csv(fs.DIR_DADOS / "shap_values.csv")
imp  = pd.read_csv(fs.DIR_DADOS / "shap_importancia.csv")
feat = pd.read_csv(fs.DIR_DADOS / "ifn_features_gee.csv")

imp = imp.sort_values("shap_abs_mean", ascending=False).reset_index(drop=True)
top  = imp["feature"].head(N_TOP).tolist()
rest = imp["feature"].iloc[N_TOP:].tolist()


def beeswarm_offsets(x, half=0.30, nbins=90, step_cap=0.040):
    """Vertical offsets that spread overlapping points without hiding any."""
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    if x.max() == x.min():
        return out
    edges = np.linspace(x.min(), x.max(), nbins + 1)
    which = np.clip(np.digitize(x, edges) - 1, 0, nbins - 1)
    for b in np.unique(which):
        m = which == b
        k = int(m.sum())
        if k == 1:
            continue
        step = min(2 * half / (k - 1), step_cap)
        out[m] = (np.arange(k) - (k - 1) / 2) * step
    return out


def colours(fname):
    """Feature values mapped to viridis, clipped at the 5th/95th percentile."""
    if fname not in feat.columns:
        return np.full(len(shap), 0.5)
    v = feat[fname].to_numpy(dtype=float)
    lo, hi = np.nanpercentile(v, [5, 95])
    if hi <= lo:
        return np.full(len(v), 0.5)
    c = np.clip((v - lo) / (hi - lo), 0, 1)
    return np.where(np.isnan(v), 0.5, c)


def draw(ax, names, values_by_name, labels):
    for row, name in enumerate(names):
        x = values_by_name[name]
        y = row + beeswarm_offsets(x)
        # The collapsed row sums many features, so no single feature value
        # colours it: draw it neutral grey rather than at the ramp's midpoint,
        # which would read as a real mid-range value.
        c = "#a0a0a0" if name == "__others__" else CMAP(colours(name))
        ax.scatter(x, y, s=2.4, c=c, linewidths=0,
                   alpha=0.85, zorder=3, rasterized=True)
    ax.axvline(0, color=fs.RULE, lw=0.6, zorder=2)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(labels)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_axisbelow(True)


fig = plt.figure(figsize=(fs.TEXTWIDTH_IN, 3.28))
gs = fig.add_gridspec(2, 1, height_ratios=[1, 14.6], hspace=0.185,
                      left=0.265, right=0.885, top=0.968, bottom=0.118)
ax_eth = fig.add_subplot(gs[0])
ax_rest = fig.add_subplot(gs[1])

eth = top[0]
draw(ax_eth, [eth], {eth: shap["shap_" + eth].to_numpy()}, [LABELS_EN[eth]])

others = shap[["shap_" + f for f in rest]].sum(axis=1).to_numpy()
names = top[1:] + ["__others__"]
vals = {f: shap["shap_" + f].to_numpy() for f in top[1:]}
vals["__others__"] = others
labels = [LABELS_EN[f] for f in top[1:]] + [f"Sum of {len(rest)} other features"]
draw(ax_rest, names, vals, labels)

# Independent scales, with the break made explicit.
ax_eth.set_xlim(-62, 124)
ax_rest.set_xlim(-20, 48)
for ax in (ax_eth, ax_rest):
    ax.grid(axis="x", zorder=0)
ax_eth.xaxis.set_major_locator(plt.MultipleLocator(25))
ax_rest.xaxis.set_major_locator(plt.MultipleLocator(10))
ax_eth.tick_params(axis="x", labelsize=6.8)
ax_rest.tick_params(axis="x", labelsize=6.8)

ax_eth.set_title("axis break, this panel spans a wider range",
                 loc="right", fontsize=6.5, style="italic",
                 color=fs.INK_SOFT, pad=2)
ax_rest.set_xlabel("SHAP value — contribution to the predicted AGB (t ha⁻¹)")

# The collapsed row is an aggregate, not a feature: mark it as such.
ax_rest.get_yticklabels()[-1].set_style("italic")
ax_rest.get_yticklabels()[-1].set_color(fs.INK_SOFT)

cax = fig.add_axes([0.905, 0.200, 0.016, 0.50])
cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=CMAP), cax=cax)
cb.set_ticks([0, 1])
cb.set_ticklabels(["Low", "High"])
cb.ax.tick_params(labelsize=6.8, length=0)
cb.outline.set_visible(False)
cb.set_label("Feature value", fontsize=7, labelpad=2)

fs.save(fig, "shap_beeswarm.png")

print(f"\nShown individually: {N_TOP} features "
      f"({imp['shap_abs_mean'].head(N_TOP).sum() / imp['shap_abs_mean'].sum():.1%} "
      f"of total mean |SHAP|)")
print(f"Collapsed row: {len(rest)} features")
print(f"ETH share of total mean |SHAP|: "
      f"{imp['shap_abs_mean'].iloc[0] / imp['shap_abs_mean'].sum():.1%}")
