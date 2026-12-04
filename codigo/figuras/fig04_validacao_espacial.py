#!/usr/bin/env python3
"""Resultados da validacao espacial, LOBO e LOSO, com o baseline ao lado.

Dois paineis empilhados, um por protocolo. Cada grupo de teste traz duas
barras: o modelo multimodal (Voting) e a regressao linear sobre a altura ETH,
de modo que a inversao de desempenho nos testes espaciais fique visivel na
propria figura. O rotulo de cada grupo e colorido pelo bioma predominante e
traz o tamanho da amostra, para que os grupos pouco confiaveis se identifiquem.
O eixo e cortado em -1,62 e a barra do Piaui (R2 = -3,84, n = 8) e desenhada
rompida, com o valor verdadeiro anotado, para nao comprimir a escala das
demais.

Entradas : dados/baseline_comparacoes.csv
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
plt.rcParams["legend.fontsize"] = 6.8

XMIN, XMAX = -1.62, 0.42      # Piaui (-3.84) is drawn clipped at XMIN
PAD = 0.022                   # gap between a bar end and its value label
BAR = 0.34                    # height of one bar, in row units
GAP = 0.02                    # half-gap between the two bars of a group
VOTING, BASELINE = "#0072B2", "#D55E00"   # Okabe-Ito pair, CVD-safe

comp = pd.read_csv(fs.DIR_DADOS / "baseline_comparacoes.csv")
oof = pd.read_csv(fs.DIR_DADOS / "oof_predictions.csv")

uf_biome = (oof.groupby("uf")["bioma"]
               .agg(lambda s: s.mode().iloc[0])
               .map(fs.BIOME_PT2EN)
               .to_dict())

lobo = comp[comp["analise"] == "lobo"].copy()
lobo["biome"] = lobo["recorte"].map(fs.BIOME_PT2EN)
lobo["label"] = lobo["biome"] + "  (n = " + lobo["n"].astype(int).astype(str) + ")"

loso = comp[comp["analise"] == "loso"].copy()
loso["biome"] = loso["recorte"].map(uf_biome)
loso["label"] = loso["recorte"] + "  (n = " + loso["n"].astype(int).astype(str) + ")"

for frame in (lobo, loso):
    frame.sort_values("r2_voting", ascending=False, inplace=True)
    frame.reset_index(drop=True, inplace=True)

fig = plt.figure(figsize=(fs.TEXTWIDTH_IN, 3.20))
gs = fig.add_gridspec(2, 1, height_ratios=[len(lobo), len(loso)], hspace=0.17,
                      left=0.295, right=0.985, top=0.955, bottom=0.145)
ax_lobo = fig.add_subplot(gs[0])
ax_loso = fig.add_subplot(gs[1], sharex=ax_lobo)


def draw(ax, df, title):
    y = np.arange(len(df))
    series = ((-BAR / 2 - GAP, VOTING, "r2_voting"),
              (+BAR / 2 + GAP, BASELINE, "r2"))

    for offset, color, column in series:
        values = df[column].values
        clipped = values < XMIN
        ax.barh(y + offset, np.where(clipped, XMIN, values), height=BAR,
                color=color, zorder=3, edgecolor="white", linewidth=0.5)

        for row, (value, is_clip) in enumerate(zip(values, clipped)):
            text = f"{value:+.2f}".replace("-", "−")
            if is_clip:
                # Broken bar: two white strokes mark the clip, and the value
                # sits inside the bar so it cannot collide with the axis.
                for dx in (0.030, 0.060):
                    ax.plot([XMIN + dx - 0.012, XMIN + dx + 0.012],
                            [y[row] + offset - BAR / 2, y[row] + offset + BAR / 2],
                            color="white", lw=0.9, zorder=6, solid_capstyle="butt")
                ax.text(XMIN + 0.095, y[row] + offset, f"{text} ↓", va="center",
                        ha="left", fontsize=6.3, color="white", zorder=7)
            else:
                ha, dx = ("right", -PAD) if value < 0 else ("left", PAD)
                ax.text(value + dx, y[row] + offset, text, va="center", ha=ha,
                        fontsize=6.3, color=fs.INK, zorder=5)

    ax.axvline(0, color=fs.INK, lw=0.8, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels(df["label"])
    for tick, biome in zip(ax.get_yticklabels(), df["biome"]):
        tick.set_color(fs.BIOME[biome])
        tick.set_fontweight("bold")
    ax.set_ylim(len(df) - 0.5, -0.5)          # best group at the top
    ax.set_xlim(XMIN, XMAX)
    ax.set_title(title, loc="left", fontweight="bold", pad=3)
    ax.grid(axis="x", zorder=0)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


draw(ax_lobo, lobo, "(a)  Leave-one-biome-out (LOBO)")
draw(ax_loso, loso, "(b)  Leave-one-state-out (LOSO)")

ax_lobo.tick_params(axis="x", labelbottom=False, length=0)
ax_lobo.spines["bottom"].set_visible(False)

ax_loso.set_xlabel("R² on the held-out group")
ax_loso.xaxis.set_major_locator(plt.MultipleLocator(0.25))

handles = [
    plt.Rectangle((0, 0), 1, 1, facecolor=VOTING, label="Multimodal (Voting)"),
    plt.Rectangle((0, 0), 1, 1, facecolor=BASELINE, label="Linear baseline (ETH only)"),
    Line2D([0], [0], color=fs.INK, lw=0.8,
           label="R² = 0: no better than the training mean"),
]
ax_loso.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, -0.30),
               ncol=3, borderaxespad=0.0)

fs.save(fig, "spatial_validation.png")
