"""Sensibilidade do desempenho ao raio de extracao.

Para cada combinacao de raio de Sentinel-2 (20, 30, 60 e 100 m) e de GEDI
(250, 500 e 1.000 m), reajusta Random Forest com RFECV por fold e registra o R2
medio dos folds e o R2 out-of-fold.

O par de referencia, 60 m com GEDI a 500 m, e o proprio
dados/ifn_features_gee.csv; as outras onze combinacoes vem dos arquivos
dados/ifn_features_s2{B}m_gedi{G}m.csv gerados por 06_extracao_buffers.py.
`carregar_dataset` aplica essa convencao, e por isso ha onze arquivos para
doze celulas da grade.

Este script apenas avalia: a extracao e feita por 06_extracao_buffers.py. O
modo gee existe como gancho, mas `extrair_para_buffer` nao esta implementada e
apenas avisa qual script usar, de modo que a combinacao faltante e ignorada.

Entradas : dados/ifn_features_gee.csv e os onze arquivos do teste de escala
Saida    : dados/sensibilidade_buffer.csv
Uso      : python 07_sensibilidade_buffer.py --modo offline
           python 07_sensibilidade_buffer.py --modo offline --buffers_s2 20,30,60,100 --buffers_gedi 250,500,1000
"""

import argparse
import os
import itertools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFECV
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")

# ─── Caminhos ────────────────────────────────────────────────────────────────
DIR_DADOS  = Path(__file__).parent.parent / "dados"
DIR_FIG    = Path(__file__).parent.parent / "figuras"
DIR_FIG.mkdir(exist_ok=True)

# Conjunto de referência: S2 a 60 m e GEDI a 500 m
CSV_REF    = DIR_DADOS / "ifn_features_gee.csv"

# Grupos de modalidades, como em 03_modelagem.py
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

# Raios avaliados; o par de referência é S2 60 m / GEDI 500 m
BUFFERS_S2_DEFAULT   = [20, 30, 60, 100]   # metros — S2/S1/PALSAR/SRTM/ETH/Hunter
BUFFERS_GEDI_DEFAULT = [250, 500, 1000]     # metros — GEDI

SEED  = 42
N_CV  = 5   # folds externos nested CV
N_INN = 3   # folds internos RFECV


# ─── Imputação dentro do fold, como em 03_modelagem.py ───────────────────────
def impute_biome(X_tr_raw, biomas_tr, X_te_raw=None, biomas_te=None):
    """Imputa mediana-do-bioma calculada SOMENTE no treino."""
    X_tr = X_tr_raw.copy()
    biomes = np.unique(biomas_tr)
    biome_medians = {}
    for b in biomes:
        mask = biomas_tr == b
        biome_medians[b] = np.nanmedian(X_tr[mask], axis=0)
    global_median = np.nanmedian(X_tr, axis=0)
    for b, med in biome_medians.items():
        mask = biomas_tr == b
        for j in range(X_tr.shape[1]):
            nan_idx = np.isnan(X_tr[mask, j])
            if nan_idx.any():
                tmp = X_tr[mask, j]
                tmp[nan_idx] = med[j] if not np.isnan(med[j]) else global_median[j]
                X_tr[mask, j] = tmp
    for j in range(X_tr.shape[1]):
        nan_idx = np.isnan(X_tr[:, j])
        if nan_idx.any():
            X_tr[nan_idx, j] = global_median[j]
    if X_te_raw is None:
        return X_tr
    X_te = X_te_raw.copy()
    for b in biomes:
        mask_te = biomas_te == b
        med = biome_medians.get(b, global_median)
        for j in range(X_te.shape[1]):
            nan_idx = np.isnan(X_te[mask_te, j])
            if nan_idx.any():
                tmp = X_te[mask_te, j]
                tmp[nan_idx] = med[j] if not np.isnan(med[j]) else global_median[j]
                X_te[mask_te, j] = tmp
    for j in range(X_te.shape[1]):
        nan_idx = np.isnan(X_te[:, j])
        if nan_idx.any():
            X_te[nan_idx, j] = global_median[j]
    return X_tr, X_te


# ─── Nested CV simplificado (RF + RFECV per-fold) ────────────────────────────
def nested_cv_r2(X_raw: np.ndarray, y: np.ndarray, biomas: np.ndarray,
                 candidatos: list) -> dict:
    """
    Retorna R²_fold_medio e R²_OOF para um dataset com features `candidatos`.
    Usa RF com hiperparâmetros fixos (n_estimators=200, random_state=42).
    """
    kf = KFold(n_splits=N_CV, shuffle=True, random_state=SEED)
    rf_fixed = RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1)

    fold_r2s: list = []
    oof_preds = np.full(len(y), np.nan)

    for fold, (tr_idx, te_idx) in enumerate(kf.split(X_raw)):
        X_tr_raw = X_raw[tr_idx]
        X_te_raw = X_raw[te_idx]
        y_tr = y[tr_idx]
        y_te = y[te_idx]
        btr  = biomas[tr_idx]
        bte  = biomas[te_idx]

        # Imputação per-fold
        X_tr, X_te = impute_biome(X_tr_raw, btr, X_te_raw, bte)

        # RFECV per-fold (3-fold interno)
        rfecv = RFECV(
            estimator=RandomForestRegressor(n_estimators=150, random_state=SEED, n_jobs=1),
            step=1, cv=KFold(n_splits=N_INN, shuffle=True, random_state=SEED),
            scoring="r2", n_jobs=1
        )
        rfecv.fit(X_tr, y_tr)
        mask_feat = rfecv.support_

        X_tr_sel = X_tr[:, mask_feat]
        X_te_sel = X_te[:, mask_feat]

        rf_fixed.fit(X_tr_sel, y_tr)
        y_pred = rf_fixed.predict(X_te_sel)
        oof_preds[te_idx] = y_pred

        r2 = r2_score(y_te, y_pred)
        fold_r2s.append(r2)
        n_sel = int(mask_feat.sum())
        print(f"  Fold {fold+1}: {n_sel} features | R²={r2:.4f}")

    r2_oof = r2_score(y, oof_preds)
    return {
        "r2_fold_medio": float(np.mean(fold_r2s)),
        "r2_fold_dp":    float(np.std(fold_r2s, ddof=1)),
        "r2_oof":        float(r2_oof),
    }


# ─── Carregar dataset para buffer específico ──────────────────────────────────
def carregar_dataset(buf_s2: int, buf_gedi: int) -> pd.DataFrame | None:
    """
    Tenta carregar o CSV para a combinação buffer_s2 / buffer_gedi.
    Convenção de nome de arquivo:
      - Se buf_s2 == 60 e buf_gedi == 500: usa CSV_REF (arquivo padrão)
      - Caso contrário: dados/ifn_features_s2{buf_s2}m_gedi{buf_gedi}m.csv
    """
    if buf_s2 == 60 and buf_gedi == 500:
        csv = CSV_REF
    else:
        csv = DIR_DADOS / f"ifn_features_s2{buf_s2}m_gedi{buf_gedi}m.csv"

    if not csv.exists():
        print(f"  [AVISO] Arquivo não encontrado: {csv}")
        print(f"  Gere com: python 06_extracao_buffers.py "
              f"--buffers_s2 {buf_s2} --buffers_gedi {buf_gedi}")
        return None

    return pd.read_csv(csv)


# ─── Extração GEE (opcional, requer earthengine-api autenticado) ──────────────
def extrair_para_buffer(buf_s2: int, buf_gedi: int) -> Path | None:
    """
    Gancho de extração, nao implementado: sempre retorna None apos indicar
    o script a usar. A extracao por raio esta em 06_extracao_buffers.py.
    """
    try:
        import ee
        ee.Initialize(project=os.environ.get("GEE_PROJECT", "carbonoprojetodoutorado"))
    except Exception as exc:
        print(f"  [ERRO] GEE não inicializado: {exc}")
        return None

    # Nao implementado aqui: a extracao por raio vive em 06_extracao_buffers.py,
    # que paraleliza as chamadas e grava checkpoints.
    print(f"  Extração não implementada neste script (S2={buf_s2} m, GEDI={buf_gedi} m).")
    print("  Use: python 06_extracao_buffers.py "
          f"--buffers_s2 {buf_s2} --buffers_gedi {buf_gedi}")
    return None


# ─── Análise de sensibilidade ─────────────────────────────────────────────────
def analisar_sensibilidade(buffers_s2: list, buffers_gedi: list, modo: str,
                           csv_out: Path) -> pd.DataFrame:
    """
    Para cada combinação (buf_s2, buf_gedi):
      1. Carrega dataset (modo offline) ou extrai via GEE (modo gee)
      2. Roda nested CV
      3. Registra R² médio e OOF — salvando incrementalmente (checkpoint)
    """
    # Carregar resultados já concluídos (checkpoint)
    if csv_out.exists():
        df_ckpt = pd.read_csv(csv_out)
        resultados = df_ckpt.to_dict("records")
        concluidos = {(int(r["buf_s2"]), int(r["buf_gedi"])) for r in resultados}
        if concluidos:
            print(f"[checkpoint] {len(concluidos)} combinação(ões) já concluída(s): {sorted(concluidos)}")
    else:
        resultados = []
        concluidos = set()

    for buf_s2, buf_gedi in itertools.product(buffers_s2, buffers_gedi):
        if (buf_s2, buf_gedi) in concluidos:
            print(f"  [skip] S2={buf_s2}m / GEDI={buf_gedi}m — já processado")
            continue

        print(f"\n{'='*60}")
        print(f"Buffer S2/S1/PALSAR: {buf_s2} m | Buffer GEDI: {buf_gedi} m")
        print(f"{'='*60}")

        # Carregar dados
        if modo == "gee":
            csv_comb = DIR_DADOS / f"ifn_features_s2{buf_s2}m_gedi{buf_gedi}m.csv"
            if not csv_comb.exists():
                extrair_para_buffer(buf_s2, buf_gedi)

        df = carregar_dataset(buf_s2, buf_gedi)
        if df is None:
            row = {
                "buf_s2": buf_s2, "buf_gedi": buf_gedi,
                "r2_fold_medio": np.nan, "r2_fold_dp": np.nan, "r2_oof": np.nan,
                "status": "sem_dados", "n_cands": 0,
            }
            resultados.append(row)
            pd.DataFrame(resultados).to_csv(csv_out, index=False)
            continue

        # Filtrar candidatos disponíveis
        cands = [c for c in CANDIDATOS if c in df.columns]
        if not cands:
            print("  [ERRO] Nenhuma feature candidata encontrada no CSV.")
            continue

        X_raw = df[cands].values
        y     = df["agb_media_t_ha"].values
        biomas = df["bioma"].values

        # Avaliar
        metricas = nested_cv_r2(X_raw, y, biomas, cands)
        metricas.update({
            "buf_s2": buf_s2,
            "buf_gedi": buf_gedi,
            "status": "ok",
            "n_cands": len(cands),
        })
        resultados.append(metricas)
        print(f"  R²_fold_medio={metricas['r2_fold_medio']:.4f} "
              f"± {metricas['r2_fold_dp']:.4f} | R²_OOF={metricas['r2_oof']:.4f}")

        # Checkpoint: salva imediatamente após cada combinação concluída
        pd.DataFrame(resultados).to_csv(csv_out, index=False)
        print(f"  [checkpoint] salvo ({len(resultados)}/12 combinações)")

    return pd.DataFrame(resultados)


# ─── Visualização dos resultados ──────────────────────────────────────────────
def plot_sensibilidade(df_res: pd.DataFrame) -> None:
    """Gera heatmap de R²_OOF por combinação de buffers."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib não disponível — pulando visualização.")
        return

    df_plot = df_res.dropna(subset=["r2_oof"])
    if df_plot.empty:
        print("Sem resultados para plotar.")
        return

    # Pivot para heatmap
    pivot = df_plot.pivot(index="buf_gedi", columns="buf_s2", values="r2_oof")

    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(pivot.values, cmap="RdYlGn", aspect="auto",
                   vmin=max(0, df_plot["r2_oof"].min() - 0.05),
                   vmax=min(1, df_plot["r2_oof"].max() + 0.05))

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{b}m" for b in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{b}m" for b in pivot.index])
    ax.set_xlabel("Buffer S2/S1/PALSAR")
    ax.set_ylabel("Buffer GEDI")
    ax.set_title("Sensibilidade ao Buffer: R²_OOF (Nested CV, RF)")

    for i, row in enumerate(pivot.index):
        for j, col in enumerate(pivot.columns):
            val = pivot.loc[row, col]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                        fontsize=9, color="black" if 0.3 < val < 0.7 else "white")

    plt.colorbar(im, ax=ax, label="R²_OOF")
    plt.tight_layout()

    out = DIR_FIG / "06_sensibilidade_buffer.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\nFigura salva: {out}")
    plt.close()

    print("\nNota: par de referência = S2 60 m / GEDI 500 m")
    ref = df_plot[(df_plot.buf_s2 == 60) & (df_plot.buf_gedi == 500)]
    if not ref.empty:
        print(f"  R²_OOF referência (60m/500m) = {ref.iloc[0].r2_oof:.4f}")


# ─── Main ────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modo", choices=["offline", "gee"], default="offline",
                        help="'offline': usa CSVs já extraídos; 'gee': extrai via GEE se necessário")
    parser.add_argument("--buffers_s2", default=",".join(map(str, BUFFERS_S2_DEFAULT)),
                        help="Buffers S2/S1/PALSAR em metros, separados por vírgula")
    parser.add_argument("--buffers_gedi", default=",".join(map(str, BUFFERS_GEDI_DEFAULT)),
                        help="Buffers GEDI em metros, separados por vírgula")
    parser.add_argument("--csv_out", default=str(DIR_DADOS / "sensibilidade_buffer.csv"),
                        help="Arquivo de saída com os resultados")
    args = parser.parse_args()

    buf_s2   = [int(b) for b in args.buffers_s2.split(",")]
    buf_gedi = [int(b) for b in args.buffers_gedi.split(",")]

    print("=" * 60)
    print("ANÁLISE DE SENSIBILIDADE AO BUFFER DE EXTRAÇÃO GEE")
    print("=" * 60)
    print(f"Buffers S2/S1/PALSAR: {buf_s2} m")
    print(f"Buffers GEDI:         {buf_gedi} m")
    print(f"Modo:                 {args.modo}")
    print(f"Nested CV:            {N_CV}×{N_INN}-fold (RF, RFECV per-fold)")
    print()

    csv_out = Path(args.csv_out)
    df_res = analisar_sensibilidade(buf_s2, buf_gedi, args.modo, csv_out)
    print(f"\nResultados salvos: {csv_out}  ({len(df_res)} combinações)")

    # Tabela resumo
    print("\n" + "=" * 60)
    print("RESUMO")
    print("=" * 60)
    print(df_res[["buf_s2", "buf_gedi", "r2_fold_medio", "r2_fold_dp", "r2_oof", "status"]]
          .to_string(index=False))

    # Plotar
    plot_sensibilidade(df_res)

    # Interpretação
    df_ok = df_res[df_res.status == "ok"]
    if not df_ok.empty:
        best = df_ok.loc[df_ok.r2_oof.idxmax()]
        print(f"\nMelhor combinação: S2={best.buf_s2}m / GEDI={best.buf_gedi}m → R²_OOF={best.r2_oof:.4f}")
        ref = df_ok[(df_ok.buf_s2 == 60) & (df_ok.buf_gedi == 500)]
        if not ref.empty:
            delta = best.r2_oof - ref.iloc[0].r2_oof
            print(f"Δ vs referência (60m/500m): {delta:+.4f}")
            if abs(delta) < 0.01:
                print("→ Resultado ROBUSTO ao buffer (Δ < 0,01).")
            elif abs(delta) < 0.05:
                print("→ Sensibilidade MODERADA ao buffer (0,01 ≤ Δ < 0,05).")
            else:
                print("→ SENSÍVEL ao raio (Δ ≥ 0,05) — importante discutir no artigo.")


if __name__ == "__main__":
    main()
