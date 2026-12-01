#!/usr/bin/env python3
"""Ablacao por grupo de modalidades com o modelo Voting (RF + XGB).

Avalia nove configuracoes de preditores sobre uma unica particao de 5 folds,
com hiperparametros fixos e sem RFECV por fold, de modo que cada configuracao e
julgada sobre o seu grupo completo de variaveis. Por isso os valores comparam-se
entre si, e nao com os da validacao aninhada de 03_modelagem.py, que carregam o
custo de selecao e ajuste dentro de cada fold.

Oito configuracoes sao combinacoes de modalidades; a nona, "RFECV
selecionadas", usa o conjunto fixo de 34 preditores.

Entradas : dados/ifn_features_gee.csv
           dados/features_selecionadas.json
Saida    : dados/ablacao_voting.csv
Uso      : python 04_ablacao_voting.py
"""
import json
import warnings
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
import xgboost as xgb

warnings.filterwarnings("ignore")

DIR      = Path(__file__).resolve().parent.parent / "dados"
RANDOM_STATE = 42

GRUPOS = {
    "Estrutura":  ["canopy_height_eth","mvh_hunter","gedi_agbd","gedi_rh98","gedi_rh75"],
    "Óptico S2":  ["B2","B3","B4","B5","B6","B7","B8","B8A","B11","B12",
                   "NDVI","EVI","SAVI","NDWI","NBR","NDRE","BSI","NDI45","CIre","NDMI","NIRv"],
    "SAR C-band": ["VV","VH","VV_VH","RVI"],
    "SAR L-band": ["PALSAR_HH","PALSAR_HV"],
    "Topografia": ["elevation","slope","aspect"],
    "Clima":      ["precip_anual","temp_max_media","pet_media","umidade_solo"],
}
CANDIDATOS = [f for g in GRUPOS.values() for f in g]

features_sel = json.load((DIR / "features_selecionadas.json").open())

EXPERIMENTOS = {
    "Estrutura + SAR":    GRUPOS["Estrutura"] + GRUPOS["SAR C-band"] + GRUPOS["SAR L-band"],
    "Todos os grupos":    CANDIDATOS,
    "Sem clima":          [f for g, fs in GRUPOS.items() if g != "Clima" for f in fs],
    "RFECV selecionadas": features_sel,
    "Estrutura + Óptico": GRUPOS["Estrutura"] + GRUPOS["Óptico S2"],
    "Estrutura apenas":   GRUPOS["Estrutura"],
    "Sem estrutura":      [f for g, fs in GRUPOS.items() if g != "Estrutura" for f in fs],
    "Óptico S2 apenas":   GRUPOS["Óptico S2"],
    "Clima apenas":       GRUPOS["Clima"],
}

df = pd.read_csv(DIR / "ifn_features_gee.csv")
y  = df["agb_media_t_ha"].values

# Hiperparâmetros fixos, os mesmos usados em LOBO/LOSO
cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

print(f"{'Experimento':<30} {'R²_RF':>8} {'R²_XGB':>8} {'R²_Voting':>10} {'± dp':>7} {'n_feat':>7}")
print("-" * 75)

resultados = []
for nome, feats in EXPERIMENTOS.items():
    feats_disp = [f for f in feats if f in df.columns]
    X = df[feats_disp].values

    # RF
    pipe_rf = Pipeline([("imp", SimpleImputer(strategy="median")),
                        ("rf",  RandomForestRegressor(n_estimators=200,
                                                      random_state=RANDOM_STATE, n_jobs=-1))])
    r2_rf = cross_val_score(pipe_rf, X, y, cv=cv, scoring="r2").mean()

    # XGB
    pipe_xgb = Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("xgb", xgb.XGBRegressor(n_estimators=200, learning_rate=0.05,
                                                    max_depth=5, random_state=RANDOM_STATE,
                                                    verbosity=0, n_jobs=1))])
    r2_xgb = cross_val_score(pipe_xgb, X, y, cv=cv, scoring="r2").mean()

    # Voting
    pipe_v = Pipeline([("imp",    SimpleImputer(strategy="median")),
                       ("voting", VotingRegressor(
                           [("rf",  RandomForestRegressor(n_estimators=200,
                                                          random_state=RANDOM_STATE, n_jobs=-1)),
                            ("xgb", xgb.XGBRegressor(n_estimators=200, learning_rate=0.05,
                                                      max_depth=5, random_state=RANDOM_STATE,
                                                      verbosity=0, n_jobs=1))],
                           n_jobs=1))])
    scores_v = cross_val_score(pipe_v, X, y, cv=cv, scoring="r2")
    r2_v   = scores_v.mean()
    r2_std = scores_v.std(ddof=1)

    print(f"{nome:<30} {r2_rf:>8.4f} {r2_xgb:>8.4f} {r2_v:>10.4f} {r2_std:>7.4f} {len(feats_disp):>7}",
          flush=True)
    resultados.append({"experimento": nome, "r2_rf": round(r2_rf,4),
                       "r2_xgb": round(r2_xgb,4), "r2_voting": round(r2_v,4),
                       "r2_std_voting": round(r2_std,4), "n_features": len(feats_disp)})

out = DIR / "ablacao_voting.csv"
pd.DataFrame(resultados).to_csv(out, index=False)
print(f"\nSalvo: {out}")
