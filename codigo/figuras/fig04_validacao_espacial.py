#!/usr/bin/env python3
"""Resultados da validacao espacial, LOBO e LOSO.

Dois paineis empilhados, um por protocolo, com a cor indicando o bioma
predominante do grupo de teste. Cada barra traz o seu valor e cada rotulo o
tamanho da amostra, de modo que os grupos pouco confiaveis ficam visiveis. O
eixo e cortado em -1,6 e a barra do Piaui (R2 = -3,84, n = 8) e desenhada
rompida, com o valor verdadeiro anotado, para nao comprimir a escala das
demais.

Entradas : dados/spatial_cv_resultados.csv
           dados/oof_predictions.csv
Saida    : figuras/spatial_validation.png
Uso      : python fig04_validacao_espacial.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import figstyle as fs

fs.use_style()

XMIN, XMAX = -1.62, 0.30      # Piaui (-3.84) is drawn clipped at XMIN
PAD = 0.035                   # gap between a bar end and its value label

spatial = pd.read_csv(fs.DIR_DADOS / "spatial_cv_resultados.csv")
oof     = pd.read_csv(fs.DIR_DADOS / "oof_predictions.csv")

uf_biome = (oof.groupby("uf")["bioma"]
               .agg(lambda s: s.mode().iloc[0])
               .map(fs.BIOME_PT2EN)
               .to_dict())

lobo = spatial[spatial["protocolo"] == "leave_one_biome_out"].copy()
loso = spatial[spatial["protocolo"] == "leave_one_state_out"].copy()

lobo["biome"] = lobo["grupo"].map(fs.BIOME_PT2EN)
lobo["label"] = lobo["biome"] + "  (n = " + lobo["n_teste"].astype(str) + ")"

loso["biome"] = loso["grupo"].map(uf_biome)
loso["label"] = loso["grupo"] + "  (n = " + loso["n_teste"].astype(str) + ")"

lobo = lobo.sort_values("r2", ascending=False).reset_index(drop=True)
loso = loso.sort_values("r2", ascending=False).reset_index(drop=True)

fig = plt.figure(figsize=(fs.TEXTWIDTH_IN, 2.80))
gs  = fig.add_gridspec(2, 1, height_ratios=[len(lobo), len(loso)],
                       hspace=0.30, left=0.295, right=0.985,
                       top=0.935, bottom=0.205)
ax_lobo = fig.add_subplot(gs[0])
ax_loso = fig.add_subplot(gs[1], sharex=ax_lobo)


def draw(ax, df, title):
    y = np.arange(len(df))
    colors = [fs.BIOME[b] for b in df["biome"]]
    clipped = df["r2"] < XMIN
    # Inside-bar labels need contrast against their own bar.
    inside = ["white" if b == "Amazon" else fs.INK for b in df["biome"]]
    widths = df["r2"].where(~clipped, XMIN)

    ax.barh(y, widths, color=colors, height=0.58, zorder=3,
            edgecolor="white", linewidth=0.6)

    for yi, (r2, is_clip) in enumerate(zip(df["r2"], clipped)):
        ink_in = inside[yi]
        txt = f"{r2:+.3f}".replace("-", "−")
        if is_clip:
            # Broken bar: two white strokes mark the clip, and the value sits
            # inside the bar so it cannot collide with the tick label.
            for dx in (0.030, 0.062):
                ax.plot([XMIN + dx - 0.013, XMIN + dx + 0.013],
                        [yi - 0.31, yi + 0.31], color="white", lw=1.0,
                        zorder=6, solid_capstyle="butt")
            ax.text(XMIN + 0.105, yi, f"{txt} (off scale)", va="center",
                    ha="left", fontsize=7, color=ink_in, zorder=5)
        elif r2 < XMIN + 0.55:
            # Long bar: label inside, so it never runs into the tick labels.
            ax.text(r2 + PAD, yi, txt, va="center", ha="left",
                    fontsize=7, color=ink_in, zorder=5)
        elif r2 < 0:
            ax.text(r2 - PAD, yi, txt, va="center", ha="right",
                    fontsize=7, color=fs.INK)
        else:
            ax.text(r2 + PAD, yi, txt, va="center", ha="left",
                    fontsize=7, color=fs.INK)

    ax.axvline(0, color=fs.INK, lw=0.8, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels(df["label"])
    ax.set_ylim(len(df) - 0.5, -0.5)          # best fold at the top
    ax.set_xlim(XMIN, XMAX)
    ax.set_title(title, loc="left", fontweight="bold", pad=4)
    ax.grid(axis="x", zorder=0)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


draw(ax_lobo, lobo, "(a)  Leave-one-biome-out (LOBO)")
draw(ax_loso, loso, "(b)  Leave-one-state-out (LOSO)")

ax_lobo.tick_params(axis="x", labelbottom=False)
ax_lobo.spines["bottom"].set_visible(False)
ax_lobo.tick_params(axis="x", length=0)

ax_loso.set_xlabel("R² on the held-out fold")
ax_loso.xaxis.set_major_locator(plt.MultipleLocator(0.25))

handles = [plt.Rectangle((0, 0), 1, 1, facecolor=fs.BIOME[b], label=b)
           for b in ("Amazon", "Cerrado")]
handles.append(Line2D([0], [0], color=fs.INK, lw=0.8,
                      label="R² = 0: no better than the training mean"))
ax_loso.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, -0.38),
               ncol=3, borderaxespad=0.0)

fs.save(fig, "spatial_validation.png")
