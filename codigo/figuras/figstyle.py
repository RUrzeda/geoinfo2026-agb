"""Estilo comum das figuras.

As figuras sao desenhadas no tamanho final de impressao: TEXTWIDTH_IN e a
largura do texto em polegadas, e uma figura construida nessa largura, incluida
sem reescala, preserva os corpos de fonte definidos abaixo.

Define tambem a paleta, os eixos e a funcao `save`, que grava em figuras/.
"""
from pathlib import Path

import matplotlib as mpl

ROOT      = Path(__file__).resolve().parents[2]
DIR_DADOS = ROOT / "dados"
DIR_OUT   = ROOT / "figuras"
DIR_OUT.mkdir(exist_ok=True)

# Largura do texto, em polegadas.
TEXTWIDTH_IN = 426.79135 / 72.27

# Par categorico legivel por quem tem deficiencia de visao de cores (Paul Tol):
# dE 21,6 em protanopia e dE 30,5 em visao normal, ambos acima do piso de dE 8.
BIOME       = {"Amazon": "#117733", "Cerrado": "#DDAA33"}
BIOME_PT2EN = {"Amazônia": "Amazon", "Cerrado": "Cerrado"}

# Model palette (Okabe-Ito), for figures with no biome dimension.
# Validated: worst CVD pair dE 11.0 (deutan), normal-vision dE 25.8,
# all three above 3:1 contrast on white.
MODEL = {"Voting": "#0072B2", "RF": "#D55E00", "XGBoost": "#009E73"}

INK      = "#1a1a1a"   # primary text
INK_SOFT = "#5a5a5a"   # secondary text, ticks
GRID     = "#d9d9d9"
RULE     = "#9a9a9a"
ACCENT   = "#b03a2e"   # reference lines / call-outs


def use_style():
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 400,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "figure.facecolor": "white",
        "axes.facecolor": "white",

        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,

        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": RULE,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,

        "xtick.color": INK_SOFT, "ytick.color": INK_SOFT,
        "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,

        "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.grid": False,
        "legend.frameon": False,
        "legend.handlelength": 1.2,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.2,
    })


def save(fig, name):
    out = DIR_OUT / name
    fig.savefig(out)
    print(f"OK -> {out}  ({fig.get_size_inches()[0]:.2f} x "
          f"{fig.get_size_inches()[1]:.2f} in)")
    return out
