#!/usr/bin/env python3
"""Baseline linear (AGB ~ altura de dossel ETH) e comparacoes pareadas.

Ajusta a regressao linear sob o mesmo protocolo do modelo multimodal (KFold de
5 particoes, shuffle=True, random_state=42, imputacao pela mediana dentro de
cada particao de treino) e a confronta com as predicoes do Voting:

  - R2 out-of-fold, RMSE e MAE dos dois modelos
  - diferenca de R2 por fold, Wilcoxon pareado sobre o erro absoluto por
    unidade amostral e IC95% bootstrap da diferenca de R2
  - erro e vies do Voting: MAE por bioma, inclinacao da reta predito ~
    observado e vies por faixa de AGB
  - baseline espacial: LOBO e LOSO da regressao linear, e em quantos estados
    com n >= 20 ela supera o Voting

Entradas : dados/ifn_features_gee.csv
           dados/oof_predictions.csv        predicoes do Voting
           dados/spatial_cv_resultados.csv  LOBO e LOSO do Voting
Saida    : dados/baseline_comparacoes.csv
Uso      : python 08_baseline_e_comparacoes.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "dados"

RANDOM_STATE = 42
N_FOLDS = 5
PREDITOR = "canopy_height_eth"
TARGET = "agb_media_t_ha"
N_MIN_ESTADO = 20          # limiar de UAs para entrar na contagem por estado
N_BOOTSTRAP = 5000

rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))


def pipe():
    """Imputacao pela mediana + regressao linear, ajustadas so no treino."""
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("lr", LinearRegression())])


# ─── Dados ────────────────────────────────────────────────────────────────────
df = pd.read_csv(DIR / "ifn_features_gee.csv")
oof = pd.read_csv(DIR / "oof_predictions.csv")
df["ua"] = df["ua"].astype(str)
oof["ua"] = oof["ua"].astype(str)

m = df[["ua", "bioma", "uf", PREDITOR, TARGET]].merge(
    oof[["ua", "y_obs", "y_pred"]], on="ua", validate="one_to_one")
assert len(m) == len(df), f"merge perdeu linhas: {len(m)} de {len(df)}"
assert np.allclose(m[TARGET], m["y_obs"]), "alvo divergente entre os dois arquivos"

X = m[[PREDITOR]].values
y = m["y_obs"].values
vot = m["y_pred"].values
bioma = m["bioma"].astype(str).values
uf = m["uf"].astype(str).values

print(f"n = {len(m)} UAs | {PREDITOR} ausente em {int(np.isnan(X).sum())} | "
      f"biomas: {pd.Series(bioma).value_counts().to_dict()}")

linhas = []   # acumula o CSV de saida
add = lambda **kw: linhas.append(kw)


# ─── 1. Baseline out-of-fold ──────────────────────────────────────────────────
cv = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
base = np.full(len(y), np.nan)
fold_id = np.full(len(y), -1)
for k, (tr, te) in enumerate(cv.split(X)):
    p = pipe().fit(X[tr], y[tr])
    base[te] = p.predict(X[te])
    fold_id[te] = k

r2_base, rmse_base = r2_score(y, base), rmse(y, base)
r2_vot, rmse_vot = r2_score(y, vot), rmse(y, vot)

print("\n=== 1. Out-of-fold ===")
print(f"  Baseline linear  R2_OOF = {r2_base:.4f}  RMSE = {rmse_base:.2f}  "
      f"MAE = {mean_absolute_error(y, base):.2f}")
print(f"  Voting           R2_OOF = {r2_vot:.4f}  RMSE = {rmse_vot:.2f}  "
      f"MAE = {mean_absolute_error(y, vot):.2f}")
add(analise="oof", recorte="baseline_linear", n=len(y),
    r2=round(r2_base, 4), rmse=round(rmse_base, 2),
    mae=round(mean_absolute_error(y, base), 2))
add(analise="oof", recorte="voting", n=len(y),
    r2=round(r2_vot, 4), rmse=round(rmse_vot, 2),
    mae=round(mean_absolute_error(y, vot), 2))


# ─── 2. Comparacao pareada Voting x baseline ──────────────────────────────────
print("\n=== 2. Voting x baseline, pareado ===")
d_folds = []
for k in range(N_FOLDS):
    s = fold_id == k
    rv, rb = r2_score(y[s], vot[s]), r2_score(y[s], base[s])
    d_folds.append(rv - rb)
    print(f"  fold {k + 1}: Voting {rv:+.3f} | baseline {rb:+.3f} | "
          f"delta {rv - rb:+.3f}")
    add(analise="fold", recorte=f"fold_{k + 1}", n=int(s.sum()),
        r2=round(rv, 4), r2_baseline=round(rb, 4), delta_r2=round(rv - rb, 4))
d_folds = np.array(d_folds)
print(f"  delta entre folds: media {d_folds.mean():+.3f} | "
      f"DP {d_folds.std(ddof=1):.3f} | min {d_folds.min():+.3f} | "
      f"max {d_folds.max():+.3f}")

ae_v, ae_b = np.abs(y - vot), np.abs(y - base)
w = wilcoxon(ae_b, ae_v)
print(f"  erro absoluto pareado por UA: MAE Voting {ae_v.mean():.2f} | "
      f"baseline {ae_b.mean():.2f} | Wilcoxon p = {w.pvalue:.4f}")
print(f"  Voting erra menos em {(ae_b - ae_v > 0).sum()} de {len(y)} UAs")

rng = np.random.default_rng(RANDOM_STATE)
idx = np.arange(len(y))
bs = np.array([r2_score(y[i], vot[i]) - r2_score(y[i], base[i])
               for i in (rng.choice(idx, len(y), True) for _ in range(N_BOOTSTRAP))])
lo, hi = np.percentile(bs, [2.5, 97.5])
print(f"  delta R2 bootstrap ({N_BOOTSTRAP}x): {bs.mean():+.4f}  "
      f"IC95% [{lo:+.4f}, {hi:+.4f}]  -> contem zero: "
      f"{'SIM' if lo <= 0 <= hi else 'NAO'}")
add(analise="pareado", recorte="delta_r2_bootstrap", n=len(y),
    delta_r2=round(float(bs.mean()), 4), ic95_inf=round(float(lo), 4),
    ic95_sup=round(float(hi), 4), wilcoxon_p=round(float(w.pvalue), 4))


# ─── 3. Erro e vies do Voting ─────────────────────────────────────────────────
print("\n=== 3. Erro e vies do Voting ===")
print(f"  amplitude observada: {y.min():.1f} a {y.max():.1f} t/ha")
for b in sorted(set(bioma)):
    s = bioma == b
    print(f"  MAE {b:<10} n={s.sum():>3}  {mean_absolute_error(y[s], vot[s]):.1f} t/ha")
    add(analise="erro_bioma", recorte=b, n=int(s.sum()),
        mae=round(mean_absolute_error(y[s], vot[s]), 1))

# Reta ajustada entre observado e predito, com o predito na variavel dependente:
# inclinacao abaixo de 1 indica compressao da amplitude estimada.
incl = np.polyfit(y, vot, 1)[0]
print(f"  inclinacao da reta predito ~ observado: {incl:.3f}")
add(analise="tendencia", recorte="inclinacao_pred_obs", n=len(y),
    valor=round(float(incl), 3))

vies = y - vot
faixas = [("global", np.ones(len(y), bool)),
          ("abaixo_25", y < 25),
          ("acima_200", y > 200)]
for nome, s in faixas:
    print(f"  vies (obs - pred) {nome:<10} n={s.sum():>3}  {vies[s].mean():+.1f} t/ha")
    add(analise="vies_faixa", recorte=nome, n=int(s.sum()),
        valor=round(float(vies[s].mean()), 1))


# ─── 4. Baseline espacial: LOBO e LOSO ───────────────────────────────────────
print("\n=== 4. Baseline espacial ===")
spatial = pd.read_csv(DIR / "spatial_cv_resultados.csv")

print("  LOBO — treino em um bioma, teste no outro:")
for b in sorted(set(bioma)):
    te = bioma == b
    p = pipe().fit(X[~te], y[~te])
    pr = p.predict(X[te])
    r2_b = r2_score(y[te], pr)
    ref = spatial.query("protocolo == 'leave_one_biome_out' and grupo == @b")
    r2_v = float(ref["r2"].iloc[0]) if len(ref) else np.nan
    print(f"    teste={b:<10} n={te.sum():>3}  linear {r2_b:+.3f} | "
          f"Voting {r2_v:+.3f}")
    add(analise="lobo", recorte=b, n=int(te.sum()), r2=round(r2_b, 3),
        r2_voting=round(r2_v, 3) if r2_v == r2_v else None)

print(f"  LOSO — um estado de fora por vez (reportado para n >= {N_MIN_ESTADO}):")
venceu = total = 0
for u in sorted(set(uf)):
    te = uf == u
    if te.sum() == 0:
        continue
    p = pipe().fit(X[~te], y[~te])
    r2_b = r2_score(y[te], p.predict(X[te]))
    ref = spatial.query("protocolo == 'leave_one_state_out' and grupo == @u")
    r2_v = float(ref["r2"].iloc[0]) if len(ref) else np.nan
    conta = te.sum() >= N_MIN_ESTADO and r2_v == r2_v
    if conta:
        total += 1
        venceu += r2_b > r2_v
    print(f"    {u:<20} n={te.sum():>3}  linear {r2_b:+8.3f} | "
          f"Voting {r2_v:+8.3f}{'  *' if conta and r2_b > r2_v else ''}")
    add(analise="loso", recorte=u, n=int(te.sum()), r2=round(r2_b, 3),
        r2_voting=round(r2_v, 3) if r2_v == r2_v else None,
        no_recorte_n_minimo=bool(conta))
print(f"  linear supera Voting em {venceu} dos {total} estados com "
      f"n >= {N_MIN_ESTADO}")
add(analise="loso_resumo", recorte=f"linear_supera_voting_n>={N_MIN_ESTADO}",
    n=total, valor=venceu)


# ─── Saida ────────────────────────────────────────────────────────────────────
out = DIR / "baseline_comparacoes.csv"
pd.DataFrame(linhas).to_csv(out, index=False)
print(f"\nSalvo: {out}  ({len(linhas)} linhas)")
