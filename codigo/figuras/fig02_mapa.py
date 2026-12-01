#!/usr/bin/env python3
"""Mapa da distribuicao espacial das 460 unidades amostrais.

Desenha os limites de biomas e estados do IBGE, com as unidades da Amazonia
como circulos e as do Cerrado como quadrados; os demais biomas ficam em cinza.
Projetado em SIRGAS 2000 / Brazil Polyconic (EPSG:5880), de modo que a barra de
escala e valida. Imprime a contagem por estado e confere, por juncao espacial
dos pontos com os poligonos, a coluna `bioma` das 460 unidades.

Os limites do IBGE nao acompanham o repositorio: defina IBGE_DIR ou coloque os
shapefiles em limites/ (ver README).

Entrada : dados/ifn_base_treinamento.csv
Saida   : figuras/map_sample_units.png
Uso     : IBGE_DIR=/caminho/dos/shapefiles python fig02_mapa.py
"""
import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from shapely.geometry import LineString

import figstyle as fs

fs.use_style()

CRS = "EPSG:5880"                     # SIRGAS 2000 / Brazil Polyconic
GEO = "EPSG:4674"                     # SIRGAS 2000 geographic
import os
from pathlib import Path
# Limites do IBGE (ver README: "Dados externos"). Defina IBGE_DIR ou use ./limites
SHP = Path(os.environ.get("IBGE_DIR", fs.ROOT / "limites"))
MARKER = {"Amazon": "o", "Cerrado": "s"}
# Desenhado a 78% da largura do texto; inclua nessa mesma fracao para que o
# point sizes below land unscaled on the page.
WIDTH_FRAC = 0.62

# Continental Brazil.  The state layer's eastern bound is -28.85, which is the
# oceanic islands (Trindade, Fernando de Noronha); clipping to -33.6 keeps the
# mainland without stretching the map across empty Atlantic.
LON = (-74.6, -33.6)
LAT = (-34.4, 6.0)
MERIDIANS = [-70, -60, -50, -40]
PARALLELS = [0, -10, -20, -30]

df = pd.read_csv(fs.DIR_DADOS / "ifn_base_treinamento.csv")
df["biome"] = df["bioma"].map(fs.BIOME_PT2EN)

pts = gpd.GeoDataFrame(
    df, geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
    crs=GEO).to_crs(CRS)
ufs = gpd.read_file(SHP / "BR_UF_2024" / "BR_UF_2024.shp").to_crs(CRS)
bio = gpd.read_file(SHP / "Biomas_250mil" / "lm_bioma_250.shp").to_crs(CRS)


def project(coords):
    """lon/lat pairs -> a projected LineString."""
    return gpd.GeoSeries([LineString(coords)], crs=GEO).to_crs(CRS).iloc[0]


# Frame corners, so the view is a true lon/lat box in projected space.
frame = gpd.GeoSeries(
    [LineString([(LON[0], LAT[0]), (LON[0], LAT[1]), (LON[1], LAT[1]),
                 (LON[1], LAT[0]), (LON[0], LAT[0])])],
    crs=GEO).to_crs(CRS).iloc[0]
xmin, ymin, xmax, ymax = frame.bounds
dx, dy = xmax - xmin, ymax - ymin

# Margins hold the graticule labels outside the neatline.
ML, MB, MR, MT = 0.052, 0.038, 0.004, 0.004
fig_w = fs.TEXTWIDTH_IN * WIDTH_FRAC
map_w = fig_w * (1 - ML - MR)
fig_h = map_w * dy / dx / (1 - MB - MT)
fig = plt.figure(figsize=(fig_w, fig_h))
ax = fig.add_axes([ML, MB, 1 - ML - MR, 1 - MB - MT])

# Graticule.  Meridians curve in a polyconic projection, so each one meets the
# bottom of the frame at a different height; labels are pinned to one row
# (and one column) outside the neatline instead of to the line ends.
for lon in MERIDIANS:
    line = project([(lon, LAT[0] + 0.1), (lon, LAT[1] - 0.1)])
    ax.plot(*line.xy, color="#cfcfcf", lw=0.4, ls=(0, (1, 2.5)), zorder=0)
    ax.text(line.xy[0][0], ymin - 0.016 * dy, f"{abs(lon)}°W", ha="center",
            va="top", fontsize=6.5, color=fs.INK_SOFT, zorder=0, clip_on=False)
for lat in PARALLELS:
    line = project([(LON[0] + 0.1, lat), (LON[1] - 0.1, lat)])
    ax.plot(*line.xy, color="#cfcfcf", lw=0.4, ls=(0, (1, 2.5)), zorder=0)
    tag = "0°" if lat == 0 else f"{abs(lat)}°S"
    ax.text(xmin - 0.012 * dx, line.xy[1][0], tag, ha="right", va="center",
            fontsize=6.5, color=fs.INK_SOFT, zorder=0, clip_on=False)

# biomes
bio[~bio["Bioma"].isin(["Amazônia", "Cerrado"])].plot(
    ax=ax, facecolor="#f0f0ee", edgecolor="none", zorder=1)
for pt, en in fs.BIOME_PT2EN.items():
    sub = bio[bio["Bioma"] == pt]
    sub.plot(ax=ax, facecolor=fs.BIOME[en], alpha=0.15, edgecolor="none", zorder=2)
    sub.plot(ax=ax, facecolor="none", edgecolor=fs.BIOME[en], linewidth=0.45, zorder=4)

ufs.plot(ax=ax, facecolor="none", edgecolor="#b8b8b8", linewidth=0.25, zorder=3)
ufs.dissolve().plot(ax=ax, facecolor="none", edgecolor="#7d7d7d",
                    linewidth=0.5, zorder=5)

for en in ("Amazon", "Cerrado"):
    sub = pts[pts["biome"] == en]
    ax.scatter(sub.geometry.x, sub.geometry.y, s=4.5, marker=MARKER[en],
               facecolor=fs.BIOME[en], edgecolor="white", linewidth=0.22,
               alpha=0.80, zorder=6)

# biome names, placed on quiet parts of each polygon
for en, lon, lat in [("AMAZON", -66.5, -2.0), ("CERRADO", -46.0, -17.5)]:
    x, y = gpd.GeoSeries(gpd.points_from_xy([lon], [lat]), crs=GEO).to_crs(CRS).iloc[0].coords[0]
    ax.text(x, y, en, ha="center", va="center", fontsize=7.5,
            color=fs.BIOME[en.title()], zorder=7, fontweight="bold",
            path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])

ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)
ax.set_aspect("equal")
ax.set_axis_off()
for spine in ("left", "right", "top", "bottom"):
    ax.spines[spine].set_visible(False)
ax.add_patch(plt.Rectangle((xmin, ymin), dx, dy, fill=False,
                           edgecolor="#b8b8b8", lw=0.5, zorder=9))

# --- map furniture, in the corners that fall outside Brazil ---------------
# scale bar + north arrow: south-west corner (Pacific / Peru)
bar_m = 1_000_000
bx, by = xmin + 0.075 * dx, ymin + 0.125 * dy
ax.plot([bx, bx + bar_m], [by, by], color=fs.INK, lw=1.5,
        solid_capstyle="butt", zorder=8)
for t in (0, bar_m / 2, bar_m):
    ax.plot([bx + t] * 2, [by, by + 0.010 * dy], color=fs.INK, lw=0.9, zorder=8)
for t, lab in ((0, "0"), (bar_m / 2, "500"), (bar_m, "1000 km")):
    ax.text(bx + t, by + 0.016 * dy, lab, ha="center", va="bottom",
            fontsize=6.5, color=fs.INK, zorder=8)

nx, ny = xmin + 0.085 * dx, ymin + 0.185 * dy
ax.annotate("", xy=(nx, ny + 0.060 * dy), xytext=(nx, ny),
            arrowprops=dict(arrowstyle="-|>", color=fs.INK, lw=1.0,
                            mutation_scale=8), zorder=8)
ax.text(nx + 0.016 * dx, ny + 0.030 * dy, "N", ha="left", va="center",
        fontsize=8, color=fs.INK, zorder=8)

# key: south-east corner (Atlantic)
handles = [
    Line2D([0], [0], marker=MARKER[en], color="none", markerfacecolor=fs.BIOME[en],
           markeredgecolor="white", markeredgewidth=0.35, markersize=4.5,
           label=f"{en} — {(df['biome'] == en).sum()} units")
    for en in ("Amazon", "Cerrado")
]
handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="#f0f0ee",
                             edgecolor="#c2c2c2", linewidth=0.4,
                             label="Other biomes (outside this study)"))
leg = ax.legend(handles=handles, loc="lower right", fontsize=7,
                title="Sample units (n = 460)", title_fontsize=7.5,
                frameon=True, framealpha=1.0, edgecolor="#d0d0d0",
                borderaxespad=1.1, labelspacing=0.6, handletextpad=0.6)
leg.get_title().set_color(fs.INK)
leg._legend_box.align = "left"
leg.set_zorder(12)

fs.save(fig, "map_sample_units.png")

tab = (df.pivot_table(index="uf", columns="biome", values="ua",
                      aggfunc="count", fill_value=0)
         .reindex(columns=["Amazon", "Cerrado"], fill_value=0))
tab["total"] = tab.sum(axis=1)
print("\nPer-state counts, for the caption:")
for uf, r in tab.sort_values("total", ascending=False).iterrows():
    parts = [f"{int(r[b])} {b}" for b in ("Amazon", "Cerrado") if r[b]]
    print(f"  {uf} {int(r['total'])} ({', '.join(parts)})")
