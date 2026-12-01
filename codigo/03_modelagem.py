"""Modelagem de AGB com validacao aninhada e validacao espacial.

Ajusta Random Forest, XGBoost e o conjunto dos dois (Voting) sobre as 460
unidades amostrais, em duas variantes do conjunto de preditores: com e sem a
altura de dossel ETH.

A selecao por RFECV e a imputacao pela mediana de bioma sao refeitas dentro de
cada particao de treino, tanto na validacao aninhada quanto nos protocolos
espaciais, de modo que nada do conjunto de teste participa do ajuste.

Protocolos:
  validacao aninhada    5 particoes externas x 3 internas, random_state=42
  leave-one-biome-out   treina em um bioma e testa no outro
  leave-one-state-out   deixa um estado de fora por vez

Entrada : dados/ifn_features_gee.csv
Saidas  : dados/nested_cv_resultados.csv       R2 por modelo, variante e fold
          dados/oof_predictions.csv            observado e predito out-of-fold
          dados/prediction_intervals.csv       percentis 0,10 e 0,90 das arvores
          dados/spatial_cv_resultados.csv      LOBO e LOSO
          dados/features_selecionadas.json     conjunto fixo de 34 preditores
          dados/features_rfecv_sem_eth.json    idem, variante sem ETH
          dados/features_selecionadas_meta.csv estabilidade entre folds
          dados/ablacao_grupos.csv             ablacao com Random Forest
Uso     : python 03_modelagem.py
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFECV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (GridSearchCV, KFold, LeaveOneGroupOut,
                                     cross_val_score)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import xgboost as xgb

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "dados"
DIR_FIGS = ROOT / "figuras"
DIR_FIGS.mkdir(exist_ok=True)

RANDOM_STATE = 42
N_OUTER = 5
N_INNER = 3
TARGET = "agb_media_t_ha"
N_TREES_RFECV = 150
MIN_FEATURES = 5

# ─── Hiperparâmetros (sem prefixo de pipeline) ────────────────────────────────
PARAM_RF = {
    "n_estimators":     [150, 300],
    "max_depth":        [None, 15],
    "min_samples_leaf": [1, 3],
}
PARAM_XGB = {
    "n_estimators":  [100, 200],
    "learning_rate": [0.05, 0.1],
    "max_depth":     [3, 5],
}

GRUPOS = {
    "Estrutura":  ["canopy_height_eth", "mvh_hunter", "gedi_agbd", "gedi_rh98", "gedi_rh75"],
    "Óptico S2":  ["B2","B3","B4","B5","B6","B7","B8","B8A","B11","B12",
                   "NDVI","EVI","SAVI","NDWI","NBR","NDRE","BSI","NDI45","CIre","NDMI","NIRv"],
    "SAR C-band": ["VV","VH","VV_VH","RVI"],
    "SAR L-band": ["PALSAR_HH","PALSAR_HV"],
    "Topografia": ["elevation","slope","aspect"],
    "Clima":      ["precip_anual","temp_max_media","pet_media","umidade_solo"],
}
CANDIDATOS = [f for g in GRUPOS.values() for f in g]
CANDIDATOS_SEM_ETH = [f for f in CANDIDATOS if f != "canopy_height_eth"]


# ─── Imputação por bioma (per-fold) ──────────────────────────────────────────
def impute_biome(X_tr_raw, biomas_tr, X_te_raw=None, biomas_te=None):
    """Imputa usando mediana por bioma calculada SOMENTE no treino."""
    X_tr = X_tr_raw.copy().astype(float)

    biome_medians = {}
    for b in np.unique(biomas_tr):
        mask = biomas_tr == b
        biome_medians[b] = np.nanmedian(X_tr[mask], axis=0)
    global_median = np.nanmedian(X_tr, axis=0)

    for b, med in biome_medians.items():
        mask = biomas_tr == b
        for j in range(X_tr.shape[1]):
            nan_idx = np.isnan(X_tr[mask, j])
            if nan_idx.any():
                tmp = X_tr[mask, j]
                tmp[nan_idx] = med[j]
                X_tr[mask, j] = tmp
    # fallback global
    for j in range(X_tr.shape[1]):
        nan_idx = np.isnan(X_tr[:, j])
        if nan_idx.any():
            X_tr[nan_idx, j] = global_median[j]

    if X_te_raw is None:
        return X_tr

    X_te = X_te_raw.copy().astype(float)
    for b in np.unique(biomas_te):
        mask_te = biomas_te == b
        med = biome_medians.get(b, global_median)
        for j in range(X_te.shape[1]):
            nan_idx = np.isnan(X_te[mask_te, j])
            if nan_idx.any():
                tmp = X_te[mask_te, j]
                tmp[nan_idx] = med[j]
                X_te[mask_te, j] = tmp
    for j in range(X_te.shape[1]):
        nan_idx = np.isnan(X_te[:, j])
        if nan_idx.any():
            X_te[nan_idx, j] = global_median[j]

    return X_tr, X_te


# ─── Nested CV com RFECV per-fold ─────────────────────────────────────────────
def nested_cv_full(X_raw, y, biomas, candidatos, label=""):
    """
    Nested CV completo: imputação + RFECV + GridSearchCV dentro de cada fold externo.
    Elimina leakage de seleção de features e de imputação.
    """
    outer_cv = KFold(n_splits=N_OUTER, shuffle=True, random_state=RANDOM_STATE)
    inner_cv = KFold(n_splits=N_INNER, shuffle=True, random_state=RANDOM_STATE)

    rf_scores, xgb_scores, vote_scores = [], [], []
    oof_rf   = np.full(len(y), np.nan)
    oof_xgb  = np.full(len(y), np.nan)
    oof_vote = np.full(len(y), np.nan)
    oof_y    = np.full(len(y), np.nan)
    fold_features = []

    for fold, (tr, te) in enumerate(outer_cv.split(X_raw), 1):
        biomas_tr = biomas[tr]
        biomas_te = biomas[te]

        # 1. Imputação per-fold (treino only)
        X_tr, X_te = impute_biome(X_raw[tr], biomas_tr, X_raw[te], biomas_te)
        y_tr, y_te = y[tr], y[te]

        # 2. RFECV no treino
        rfecv = RFECV(
            estimator=RandomForestRegressor(
                n_estimators=N_TREES_RFECV, random_state=RANDOM_STATE, n_jobs=1),
            step=1,
            cv=KFold(5, shuffle=True, random_state=RANDOM_STATE),
            scoring="r2",
            min_features_to_select=MIN_FEATURES,
            n_jobs=1,
        )
        rfecv.fit(X_tr, y_tr)
        sel = rfecv.support_
        fold_features.append([candidatos[i] for i, s in enumerate(sel) if s])
        n_sel = int(sel.sum())

        X_tr_s = X_tr[:, sel]
        X_te_s = X_te[:, sel]

        # 3. GridSearchCV RF
        gs_rf = GridSearchCV(
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            PARAM_RF, cv=inner_cv, scoring="r2", n_jobs=-1
        )
        gs_rf.fit(X_tr_s, y_tr)
        p_rf = gs_rf.predict(X_te_s)

        # 4. GridSearchCV XGB
        gs_xgb = GridSearchCV(
            xgb.XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbosity=0),
            PARAM_XGB, cv=inner_cv, scoring="r2", n_jobs=-1
        )
        gs_xgb.fit(X_tr_s, y_tr)
        p_xgb = gs_xgb.predict(X_te_s)

        p_vote = (p_rf + p_xgb) / 2

        rf_scores.append(r2_score(y_te, p_rf))
        xgb_scores.append(r2_score(y_te, p_xgb))
        vote_scores.append(r2_score(y_te, p_vote))

        oof_rf[te]   = p_rf
        oof_xgb[te]  = p_xgb
        oof_vote[te] = p_vote
        oof_y[te]    = y_te

        print(f"  [{label}] Fold {fold}: {n_sel} features | "
              f"RF={rf_scores[-1]:.3f}  XGB={xgb_scores[-1]:.3f}  "
              f"Vote={vote_scores[-1]:.3f}", flush=True)

    print(f"\n  [{label}] RF  = {np.mean(rf_scores):.4f} ± {np.std(rf_scores, ddof=1):.4f}")
    print(f"  [{label}] XGB = {np.mean(xgb_scores):.4f} ± {np.std(xgb_scores, ddof=1):.4f}")
    print(f"  [{label}] Vote= {np.mean(vote_scores):.4f} ± {np.std(vote_scores, ddof=1):.4f}")

    return {
        "rf":   {"scores": rf_scores,   "oof": oof_rf},
        "xgb":  {"scores": xgb_scores,  "oof": oof_xgb},
        "vote": {"scores": vote_scores, "oof": oof_vote},
        "y":    oof_y,
        "fold_features": fold_features,
    }


# ─── LOBO com RFECV per-fold ──────────────────────────────────────────────────
def lobo_full(X_raw, y, biomas, candidatos):
    resultados = []
    for bioma_te in np.unique(biomas):
        mask_te = biomas == bioma_te
        mask_tr = ~mask_te

        X_tr, X_te = impute_biome(X_raw[mask_tr], biomas[mask_tr],
                                   X_raw[mask_te], biomas[mask_te])
        y_tr, y_te = y[mask_tr], y[mask_te]

        # RFECV no treino
        rfecv = RFECV(
            estimator=RandomForestRegressor(
                n_estimators=N_TREES_RFECV, random_state=RANDOM_STATE, n_jobs=1),
            step=1,
            cv=KFold(5, shuffle=True, random_state=RANDOM_STATE),
            scoring="r2",
            min_features_to_select=MIN_FEATURES,
            n_jobs=1,
        )
        rfecv.fit(X_tr, y_tr)
        sel = rfecv.support_
        n_sel = int(sel.sum())

        X_tr_s = X_tr[:, sel]
        X_te_s = X_te[:, sel]

        rf = RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
        xgb_m = xgb.XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=5,
                                   random_state=RANDOM_STATE, n_jobs=-1, verbosity=0)
        rf.fit(X_tr_s, y_tr)
        xgb_m.fit(X_tr_s, y_tr)
        pred = (rf.predict(X_te_s) + xgb_m.predict(X_te_s)) / 2

        r2   = r2_score(y_te, pred)
        rmse = np.sqrt(mean_squared_error(y_te, pred))
        mae  = mean_absolute_error(y_te, pred)

        bioma_treino = [b for b in np.unique(biomas) if b != bioma_te]
        print(f"  LOBO: treino={bioma_treino} → teste={bioma_te} "
              f"[{n_sel} features]  R²={r2:.4f}  RMSE={rmse:.2f}  MAE={mae:.2f}", flush=True)

        resultados.append({
            "protocolo": "leave_one_biome_out",
            "grupo": bioma_te,
            "bioma_teste": bioma_te,
            "n_treino": int(mask_tr.sum()),
            "n_teste": int(mask_te.sum()),
            "r2": round(r2, 4),
            "rmse": round(rmse, 2),
            "mae": round(mae, 2),
            "n_features_sel": n_sel,
        })
    return pd.DataFrame(resultados)


# ─── LOSO com RFECV per-fold ──────────────────────────────────────────────────
def loso_full(X_raw, y, biomas, ufs, df_ref, candidatos):
    logo = LeaveOneGroupOut()
    resultados = []
    for tr, te in logo.split(X_raw, y, groups=ufs):
        uf_te = ufs[te][0]
        biomas_tr = biomas[tr]
        biomas_te = biomas[te]

        X_tr, X_te = impute_biome(X_raw[tr], biomas_tr, X_raw[te], biomas_te)
        y_tr, y_te = y[tr], y[te]

        rfecv = RFECV(
            estimator=RandomForestRegressor(
                n_estimators=N_TREES_RFECV, random_state=RANDOM_STATE, n_jobs=1),
            step=1,
            cv=KFold(5, shuffle=True, random_state=RANDOM_STATE),
            scoring="r2",
            min_features_to_select=MIN_FEATURES,
            n_jobs=1,
        )
        rfecv.fit(X_tr, y_tr)
        sel = rfecv.support_
        n_sel = int(sel.sum())

        X_tr_s = X_tr[:, sel]
        X_te_s = X_te[:, sel]

        rf = RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
        xgb_m = xgb.XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=5,
                                   random_state=RANDOM_STATE, n_jobs=-1, verbosity=0)
        rf.fit(X_tr_s, y_tr)
        xgb_m.fit(X_tr_s, y_tr)
        pred = (rf.predict(X_te_s) + xgb_m.predict(X_te_s)) / 2

        r2   = r2_score(y_te, pred)
        rmse = np.sqrt(mean_squared_error(y_te, pred))
        mae  = mean_absolute_error(y_te, pred)
        bioma_uf = df_ref.loc[df_ref["uf"] == uf_te, "bioma"].mode().iloc[0]

        print(f"  LOSO {uf_te:<25} ({bioma_uf:<10}) [{n_sel} feat] "
              f"n={len(te):>3}  R²={r2:>7.4f}  RMSE={rmse:.2f}", flush=True)

        resultados.append({
            "protocolo": "leave_one_state_out",
            "grupo": uf_te,
            "uf": uf_te,
            "bioma": bioma_uf,
            "n_teste": len(te),
            "r2": round(r2, 4),
            "rmse": round(rmse, 2),
            "mae": round(mae, 2),
            "n_features_sel": n_sel,
        })
    return pd.DataFrame(resultados)


# ─── Carregar dados ────────────────────────────────────────────────────────────
print("=== Carregando dados ===", flush=True)
df = pd.read_csv(DIR / "ifn_features_gee.csv", parse_dates=["data_campo"])
print(f"Dataset: {df.shape[0]} UAs × {df.shape[1]} colunas", flush=True)

# Dados RAW (com NaN intactos)
X_raw_com = df[CANDIDATOS].values
X_raw_sem = df[CANDIDATOS_SEM_ETH].values

y      = df[TARGET].values
biomas = df["bioma"].values
ufs    = df["uf"].values
anos   = df["ano_campo"].values
tipos  = df["tipo_restauracao"].values

print(f"X_raw_com: {X_raw_com.shape}  |  NaN: {np.isnan(X_raw_com).sum()}", flush=True)
print(f"X_raw_sem: {X_raw_sem.shape}  |  NaN: {np.isnan(X_raw_sem).sum()}", flush=True)


# ─── RFECV sobre todas as UAs: define o conjunto fixo usado no passo de SHAP ───
print("\n=== RFECV sobre todas as UAs (conjunto fixo para o SHAP) ===", flush=True)

# Imputação global para RFECV final (usado SOMENTE para determinar features do modelo final)
df_imp = df.copy()
for bioma_val in df["bioma"].unique():
    mask = df["bioma"] == bioma_val
    for col in CANDIDATOS:
        if col in df_imp.columns and df_imp.loc[mask, col].isna().any():
            df_imp.loc[mask, col] = df_imp.loc[mask, col].fillna(df_imp.loc[mask, col].median())

X_imp_com = df_imp[CANDIDATOS].values
X_imp_sem = df_imp[CANDIDATOS_SEM_ETH].values

rfecv_final = RFECV(
    estimator=RandomForestRegressor(n_estimators=N_TREES_RFECV, random_state=RANDOM_STATE, n_jobs=1),
    step=1, cv=KFold(5, shuffle=True, random_state=RANDOM_STATE),
    scoring="r2", min_features_to_select=MIN_FEATURES, n_jobs=1,
)
print("Rodando RFECV com ETH...", flush=True)
rfecv_final.fit(X_imp_com, y)
features_sel = [CANDIDATOS[i] for i, s in enumerate(rfecv_final.support_) if s]
n_opt = rfecv_final.n_features_
r2_rfecv = rfecv_final.cv_results_["mean_test_score"][n_opt - MIN_FEATURES]
print(f"Features selecionadas (final): {n_opt}  |  R²={r2_rfecv:.4f}", flush=True)
for f in features_sel:
    grupo = next(g for g, fs in GRUPOS.items() if f in fs)
    print(f"  {f:<25} [{grupo}]")

json.dump(features_sel, (DIR / "features_selecionadas.json").open("w"), ensure_ascii=False, indent=2)

rfecv_sem_final = RFECV(
    estimator=RandomForestRegressor(n_estimators=N_TREES_RFECV, random_state=RANDOM_STATE, n_jobs=1),
    step=1, cv=KFold(5, shuffle=True, random_state=RANDOM_STATE),
    scoring="r2", min_features_to_select=MIN_FEATURES, n_jobs=1,
)
print("\nRodando RFECV sem ETH...", flush=True)
rfecv_sem_final.fit(X_imp_sem, y)
features_sem = [CANDIDATOS_SEM_ETH[i] for i, s in enumerate(rfecv_sem_final.support_) if s]
n_opt_sem = rfecv_sem_final.n_features_
r2_rfecv_sem = rfecv_sem_final.cv_results_["mean_test_score"][n_opt_sem - MIN_FEATURES]
print(f"Features sem ETH (final): {n_opt_sem}  |  R²={r2_rfecv_sem:.4f}", flush=True)
for f in features_sem:
    print(f"  {f}")
json.dump(features_sem, (DIR / "features_rfecv_sem_eth.json").open("w"), ensure_ascii=False, indent=2)


# ─── Ablação (dados brutos + Pipeline per-fold) ────────────────────────────────
print("\n=== Estudo de ablação (dados brutos, imputação per-fold) ===", flush=True)
cv_abl = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

EXPERIMENTOS_ABL = {
    "Estrutura apenas":   GRUPOS["Estrutura"],
    "Óptico S2 apenas":   GRUPOS["Óptico S2"],
    "SAR C-band apenas":  GRUPOS["SAR C-band"],
    "SAR L-band apenas":  GRUPOS["SAR L-band"],
    "Topografia apenas":  GRUPOS["Topografia"],
    "Clima apenas":       GRUPOS["Clima"],
    "Estrutura + Óptico": GRUPOS["Estrutura"] + GRUPOS["Óptico S2"],
    "Estrutura + SAR":    GRUPOS["Estrutura"] + GRUPOS["SAR C-band"] + GRUPOS["SAR L-band"],
    "Sem clima":          [f for g, fs in GRUPOS.items() if g != "Clima" for f in fs],
    "Sem estrutura":      [f for g, fs in GRUPOS.items() if g != "Estrutura" for f in fs],
    "Todos os grupos":    CANDIDATOS,
    "RFECV selecionadas": features_sel,
}

resultados_abl = []
print(f"{'Experimento':<30} {'R² médio':>9} {'± dp':>7} {'n_feat':>7}")
print("-" * 57)
for nome, feats in EXPERIMENTOS_ABL.items():
    feats_disp = [f for f in feats if f in df.columns]
    X_exp = df[feats_disp].values  # dados BRUTOS (NaN intactos)
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),  # per-fold, sem leakage
        ("rf", RandomForestRegressor(n_estimators=N_TREES_RFECV,
                                     random_state=RANDOM_STATE, n_jobs=-1))
    ])
    scores = cross_val_score(pipe, X_exp, y, cv=cv_abl, scoring="r2", n_jobs=-1)
    r2_med = scores.mean()
    r2_std = scores.std(ddof=1)
    resultados_abl.append({
        "experimento": nome,
        "r2_medio": round(r2_med, 4),
        "r2_std":   round(r2_std, 4),
        "n_features": len(feats_disp),
        "scores": scores.tolist(),
    })
    print(f"{nome:<30} {r2_med:>9.4f} {r2_std:>7.4f} {len(feats_disp):>7}", flush=True)

df_abl = pd.DataFrame(resultados_abl).sort_values("r2_medio", ascending=False)
df_abl[["experimento","r2_medio","r2_std","n_features"]].to_csv(DIR / "ablacao_grupos.csv", index=False)
print("Ablação salva.", flush=True)


# ─── Nested CV com RFECV per-fold ─────────────────────────────────────────────
print("\n=== Nested CV com ETH (RFECV per-fold) ===", flush=True)
res_com = nested_cv_full(X_raw_com, y, biomas, CANDIDATOS, label="com ETH")

print("\n=== Nested CV sem ETH (RFECV per-fold) ===", flush=True)
res_sem = nested_cv_full(X_raw_sem, y, biomas, CANDIDATOS_SEM_ETH, label="sem ETH")

# Wilcoxon
print("\n=== Wilcoxon ===", flush=True)
for na, sa, nb_w, sb in [
    ("Vote sem ETH", res_sem["vote"]["scores"], "Vote com ETH", res_com["vote"]["scores"]),
    ("RF sem ETH",   res_sem["rf"]["scores"],   "RF com ETH",   res_com["rf"]["scores"]),
    ("XGB sem ETH",  res_sem["xgb"]["scores"],  "XGB com ETH",  res_com["xgb"]["scores"]),
]:
    diff = np.array(sa) - np.array(sb)
    if np.all(diff == 0):
        print(f"  {na} vs {nb_w}: diferença zero")
        continue
    stat, p = wilcoxon(sa, sb, alternative="two-sided")
    sig = "*" if p < 0.05 else "ns"
    print(f"  {na} vs {nb_w}: W={stat:.1f}  p={p:.4f}  {sig}", flush=True)


# ─── LOBO com RFECV per-fold ──────────────────────────────────────────────────
print("\n=== Leave-one-biome-out (RFECV per-fold) ===", flush=True)
df_lobo = lobo_full(X_raw_com, y, biomas, CANDIDATOS)

# ─── LOSO com RFECV per-fold ──────────────────────────────────────────────────
print("\n=== Leave-one-state-out (RFECV per-fold) ===", flush=True)
df_loso = loso_full(X_raw_com, y, biomas, ufs, df, CANDIDATOS)

df_loso_sorted = df_loso.sort_values("r2", ascending=False)
print(f"\nR² médio LOSO: {df_loso['r2'].mean():.4f} ± {df_loso['r2'].std():.4f}", flush=True)


# ─── OOF scatter e resíduos ────────────────────────────────────────────────────
y_oof   = res_com["y"]
p_oof   = res_com["vote"]["oof"]
res_oof = y_oof - p_oof

r2_oof   = r2_score(y_oof, p_oof)
rmse_oof = np.sqrt(mean_squared_error(y_oof, p_oof))
mae_oof  = mean_absolute_error(y_oof, p_oof)
bias_oof = np.mean(p_oof - y_oof)

print(f"\nOOF Voting com ETH — R²={r2_oof:.4f}  RMSE={rmse_oof:.2f}  "
      f"MAE={mae_oof:.2f}  Bias={bias_oof:+.2f}", flush=True)

df_oof = pd.DataFrame({
    "ua":      df["ua"].values,
    "y_obs":   y_oof,
    "y_pred":  p_oof,
    "residuo": res_oof,
    "abs_err": np.abs(res_oof),
    "bioma":   biomas,
    "uf":      ufs,
    "ano":     anos,
    "tipo":    tipos,
})
df_oof.to_csv(DIR / "oof_predictions.csv", index=False)

# MAE por bioma
for bioma_val in ["Amazônia", "Cerrado"]:
    m = df_oof[df_oof["bioma"] == bioma_val]
    print(f"  MAE {bioma_val}: {m['abs_err'].mean():.1f}  Bias: {(m['y_pred']-m['y_obs']).mean():+.1f}", flush=True)


# ─── Intervalos de predição (Quantile RF OOF) ────────────────────────────────
print("\n=== Quantile RF OOF [P10, P90] ===", flush=True)
outer_cv_pi = KFold(n_splits=N_OUTER, shuffle=True, random_state=RANDOM_STATE)
pi_p10 = np.full(len(y), np.nan)
pi_p90 = np.full(len(y), np.nan)

# Usar features do modelo final para Quantile RF
X_imp_final = df_imp[features_sel].values
for fold, (tr, te) in enumerate(outer_cv_pi.split(X_imp_final), 1):
    rf_pi = RandomForestRegressor(n_estimators=500, random_state=RANDOM_STATE, n_jobs=-1)
    rf_pi.fit(X_imp_final[tr], y[tr])
    tree_preds = np.array([t.predict(X_imp_final[te]) for t in rf_pi.estimators_])
    pi_p10[te] = np.percentile(tree_preds, 10, axis=0)
    pi_p90[te] = np.percentile(tree_preds, 90, axis=0)
    print(f"  Fold {fold}: n_te={len(te)}", flush=True)

pred_width = pi_p90 - pi_p10
dentro = (y >= pi_p10) & (y <= pi_p90)
cobertura = dentro.mean()

print(f"Cobertura OOF: {cobertura:.1%}  "
      f"Largura média: {pred_width.mean():.2f}  "
      f"Largura mediana: {np.median(pred_width):.2f}", flush=True)

df_intervals = pd.DataFrame({
    "ua": df["ua"].values,
    "y_obs": y,
    "pred_mean": p_oof,
    "pred_p10_oof": pi_p10,
    "pred_p90_oof": pi_p90,
    "dentro_intervalo_oof": dentro,
})
df_intervals.to_csv(DIR / "prediction_intervals.csv", index=False)


# ─── Salvar nested CV e spatial CV ────────────────────────────────────────────
rows_ncv = []
for modelo, res, variante in [
    ("RF",     res_sem, "sem_ETH"), ("XGB",   res_sem, "sem_ETH"),
    ("Voting", res_sem, "sem_ETH"), ("RF",    res_com, "com_ETH"),
    ("XGB",    res_com, "com_ETH"), ("Voting",res_com, "com_ETH"),
]:
    key = modelo.lower().replace("voting", "vote")
    for fold_i, s in enumerate(res[key]["scores"], 1):
        rows_ncv.append({"modelo": modelo, "variante": variante, "fold": fold_i, "r2": round(s, 4)})

pd.DataFrame(rows_ncv).to_csv(DIR / "nested_cv_resultados.csv", index=False)

df_spatial = pd.concat([
    df_lobo[["protocolo", "grupo", "n_teste", "r2", "rmse", "mae"]],
    df_loso[["protocolo", "grupo", "n_teste", "r2", "rmse", "mae"]].rename(
        columns={"uf": "grupo"} if "uf" in df_loso.columns else {})
], ignore_index=True)
df_spatial.to_csv(DIR / "spatial_cv_resultados.csv", index=False)


# ─── Features selecionadas por fold (relatório) ───────────────────────────────
print("\n=== Features selecionadas por fold (com ETH) ===", flush=True)
all_folds = res_com["fold_features"]
from collections import Counter
feat_count = Counter(f for fold in all_folds for f in fold)
print("Feature                    | Folds selecionados")
print("-" * 45)
for feat, cnt in sorted(feat_count.items(), key=lambda x: -x[1]):
    print(f"  {feat:<25} | {cnt}/5", flush=True)

# Consenso: features em ≥3 folds
consensus_features = [f for f, c in feat_count.items() if c >= 3]
print(f"\nFeatures em ≥3 folds: {len(consensus_features)}")
for f in consensus_features:
    grupo = next((g for g, fs in GRUPOS.items() if f in fs), "?")
    print(f"  {f:<25} [{grupo}] ({feat_count[f]}/5 folds)")

# Salvar metadados de features
df_feat_meta = pd.DataFrame([
    {"feature": f, "n_folds": feat_count.get(f, 0),
     "grupo": next((g for g, fs in GRUPOS.items() if f in fs), "?"),
     "in_final_model": f in features_sel,
     "in_consensus_3": f in consensus_features}
    for f in CANDIDATOS
]).sort_values("n_folds", ascending=False)
df_feat_meta.to_csv(DIR / "features_selecionadas_meta.csv", index=False)


# ─── Figuras ──────────────────────────────────────────────────────────────────
print("\n=== Gerando figuras ===", flush=True)

# Fig 1: Boxplot Nested CV
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, res, titulo in zip(axes,
                            [res_sem, res_com],
                            ["Sem ETH (comparativo)", "Com ETH (modelo principal)"]):
    dados = [res["rf"]["scores"], res["xgb"]["scores"], res["vote"]["scores"]]
    bp = ax.boxplot(dados, labels=["RF","XGBoost","Voting"], patch_artist=True, widths=0.5)
    for patch, cor in zip(bp["boxes"], ["#3498db","#e74c3c","#2ecc71"]):
        patch.set_facecolor(cor); patch.set_alpha(0.7)
    for i, scores in enumerate(dados, 1):
        ax.scatter([i]*len(scores), scores, color="black", s=30, zorder=5, alpha=0.8)
    ax.axhline(0, color="gray", ls="--", lw=0.8)
    ax.set_title(titulo, fontsize=11)
    ax.set_ylabel("R² (outer fold)")
    ax.grid(axis="y", alpha=0.3)
plt.suptitle("Nested CV — R² por modelo (5 outer folds, RFECV per-fold)", fontsize=12)
plt.tight_layout()
plt.savefig(DIR_FIGS / "04_nested_cv_boxplot.png", dpi=130, bbox_inches="tight")
plt.close()
print("  04_nested_cv_boxplot.png", flush=True)

# Fig 2: Validação espacial
cores_biome = {"Amazônia": "#27ae60", "Cerrado": "#f39c12"}
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ax = axes[0]
for _, row in df_lobo.iterrows():
    cor = cores_biome.get(row["grupo"], "#95a5a6")
    ax.barh(row["grupo"], row["r2"], color=cor, alpha=0.8)
    ax.text(row["r2"] + 0.01, row["grupo"],
            f"R²={row['r2']:.3f}  RMSE={row['rmse']:.0f}", va="center", fontsize=9)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlim(-0.3, 1.0)
ax.set_xlabel("R²")
ax.set_title("Leave-one-biome-out")
ax.grid(axis="x", alpha=0.3)

ax = axes[1]
df_loso_plot = df_loso.sort_values("r2")
cores_uf = [cores_biome.get(b, "#95a5a6") for b in df_loso_plot["bioma"]]
ax.barh(df_loso_plot["uf"], df_loso_plot["r2"], color=cores_uf, alpha=0.8)
ax.axvline(0, color="black", lw=0.8)
ax.axvline(df_loso["r2"].mean(), color="#e74c3c", ls="--", lw=1.5,
           label=f"Média={df_loso['r2'].mean():.3f}")
ax.set_xlabel("R²"); ax.set_title("Leave-one-state-out")
ax.grid(axis="x", alpha=0.3)
from matplotlib.patches import Patch
legend_els = [Patch(facecolor=c, label=b) for b, c in cores_biome.items()]
legend_els.append(plt.Line2D([0],[0], color="#e74c3c", ls="--", lw=1.5,
                              label=f"Média={df_loso['r2'].mean():.3f}"))
ax.legend(handles=legend_els, fontsize=8, loc="lower right")
plt.suptitle("Validação Espacial — Voting com ETH (RFECV per-fold)", fontsize=12)
plt.tight_layout()
plt.savefig(DIR_FIGS / "04_spatial_cv.png", dpi=130, bbox_inches="tight")
plt.close()
print("  04_spatial_cv.png", flush=True)

# Fig 3: Scatter OOF
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
ax = axes[0]
for bioma_val, cor, marker in [("Amazônia","#27ae60","o"),("Cerrado","#f39c12","s")]:
    mask = biomas == bioma_val
    ax.scatter(y_oof[mask], p_oof[mask], c=cor, marker=marker, s=18, alpha=0.6, label=bioma_val)
lim = [min(y_oof.min(), p_oof.min())-5, max(y_oof.max(), p_oof.max())+5]
ax.plot(lim, lim, "k--", lw=1, label="1:1")
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("AGB observada (t/ha)"); ax.set_ylabel("AGB predita (t/ha)")
ax.set_title(f"OOF Voting com ETH — R²={r2_oof:.3f}  RMSE={rmse_oof:.1f} t/ha")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
ax = axes[1]
for bioma_val, cor, marker in [("Amazônia","#27ae60","o"),("Cerrado","#f39c12","s")]:
    mask = biomas == bioma_val
    ax.scatter(p_oof[mask], res_oof[mask], c=cor, marker=marker, s=18, alpha=0.6, label=bioma_val)
ax.axhline(0, color="black", lw=1, ls="--")
ax.set_xlabel("AGB predita (t/ha)"); ax.set_ylabel("Resíduo (obs − pred) t/ha")
ax.set_title("Resíduos vs AGB predita")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(DIR_FIGS / "04_scatter_obs_pred.png", dpi=130, bbox_inches="tight")
plt.close()
print("  04_scatter_obs_pred.png", flush=True)

# Fig 4: Intervalos de predição
idx_sort = np.argsort(y)
y_s = y[idx_sort]; p10_s = pi_p10[idx_sort]; p90_s = pi_p90[idx_sort]
mean_s = p_oof[idx_sort]; dentro_s = dentro[idx_sort]
fig, ax = plt.subplots(figsize=(12, 4))
x_idx = np.arange(len(y_s))
ax.fill_between(x_idx, p10_s, p90_s, alpha=0.25, color="#3498db", label="Intervalo OOF [P10, P90]")
ax.plot(x_idx, mean_s, color="#2980b9", lw=1.5, label="Predição OOF Voting")
ax.scatter(x_idx[dentro_s],  y_s[dentro_s],  s=8,  color="#27ae60", alpha=0.7, label="y dentro do intervalo")
ax.scatter(x_idx[~dentro_s], y_s[~dentro_s], s=12, color="#e74c3c", alpha=0.9, label="y fora do intervalo")
ax.set_xlabel("Amostras ordenadas por AGB observada"); ax.set_ylabel("AGB (t/ha)")
ax.set_title(f"Quantile RF OOF — cobertura: {cobertura:.1%} (nominal: 80%)")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(DIR_FIGS / "04_prediction_intervals.png", dpi=130, bbox_inches="tight")
plt.close()
print("  04_prediction_intervals.png", flush=True)

# Fig 5: Ablação
fig, ax = plt.subplots(figsize=(9, 6))
df_abl_s = df_abl.copy()
cores_abl = []
for exp in df_abl_s["experimento"]:
    if exp == "RFECV selecionadas":    cores_abl.append("#e74c3c")
    elif exp == "Todos os grupos":     cores_abl.append("#2c3e50")
    elif "apenas" in exp:              cores_abl.append("#3498db")
    else:                              cores_abl.append("#95a5a6")
ax.barh(df_abl_s["experimento"][::-1], df_abl_s["r2_medio"][::-1],
        xerr=df_abl_s["r2_std"][::-1], color=cores_abl[::-1], capsize=3, height=0.6)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("R² médio (KFold 5×, Random Forest)")
ax.set_title("Estudo de ablação (dados brutos, imputação per-fold)")
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(DIR_FIGS / "03_ablacao_grupos.png", dpi=130, bbox_inches="tight")
plt.close()
print("  03_ablacao_grupos.png", flush=True)

# Fig 6: RFECV curva
mean_s_rf = rfecv_final.cv_results_["mean_test_score"]
std_s_rf  = rfecv_final.cv_results_["std_test_score"]
n_range   = range(MIN_FEATURES, MIN_FEATURES + len(mean_s_rf))
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(n_range, mean_s_rf, "o-", color="#2980b9", lw=2, ms=5, label="R² médio CV")
ax.fill_between(n_range, mean_s_rf - std_s_rf, mean_s_rf + std_s_rf, alpha=0.2, color="#2980b9")
ax.axvline(n_opt, color="#e74c3c", ls="--", lw=1.5, label=f"n={n_opt} (ótimo)")
ax.set_xlabel("Número de features"); ax.set_ylabel("R² (KFold 5×)")
ax.set_title("RFECV — Curva de seleção de features (com ETH, modelo final)")
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(DIR_FIGS / "03_rfecv_curva.png", dpi=130, bbox_inches="tight")
plt.close()
print("  03_rfecv_curva.png", flush=True)

print("\n=== Concluído. Resultados salvos em dados/ e figuras/ ===", flush=True)

# ─── Resumo final para conferência ────────────────────────────────────────────
print("\n" + "="*60)
print("RESUMO FINAL")
print("="*60)
print(f"\nNested CV com ETH (RFECV per-fold):")
print(f"  RF  = {np.mean(res_com['rf']['scores']):.4f} ± {np.std(res_com['rf']['scores'], ddof=1):.4f}")
print(f"  XGB = {np.mean(res_com['xgb']['scores']):.4f} ± {np.std(res_com['xgb']['scores'], ddof=1):.4f}")
print(f"  Vote= {np.mean(res_com['vote']['scores']):.4f} ± {np.std(res_com['vote']['scores'], ddof=1):.4f}")
print(f"\nNested CV sem ETH:")
print(f"  Vote= {np.mean(res_sem['vote']['scores']):.4f} ± {np.std(res_sem['vote']['scores'], ddof=1):.4f}")
print(f"\nOOF (Vote com ETH): R²={r2_oof:.4f}  RMSE={rmse_oof:.2f}  MAE={mae_oof:.2f}  Bias={bias_oof:+.2f}")
print(f"\nLOBO:")
for _, row in df_lobo.iterrows():
    print(f"  {row['grupo']}: R²={row['r2']:.4f}  RMSE={row['rmse']:.2f}")
print(f"\nLOSO Top 3 R²:")
for _, row in df_loso_sorted.head(3).iterrows():
    print(f"  {row['uf']}: n={row['n_teste']}  R²={row['r2']:.4f}")
print(f"\nLOSO R² médio: {df_loso['r2'].mean():.4f} ± {df_loso['r2'].std():.4f}")
print(f"\nIntervalos: cobertura={cobertura:.1%}  largura_media={pred_width.mean():.2f}  mediana={np.median(pred_width):.2f}")
print(f"\nAblação (top 5 R²):")
for _, row in df_abl.head(5).iterrows():
    print(f"  {row['experimento']:<30}: {row['r2_medio']:.4f}")
