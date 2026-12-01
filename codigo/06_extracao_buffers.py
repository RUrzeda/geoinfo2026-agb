#!/usr/bin/env python3
"""Extracao no Google Earth Engine para diferentes raios de buffer.

Gera os conjuntos alternativos do teste de escala, nomeados
dados/ifn_features_s2{B}m_gedi{G}m.csv. Reaproveita do conjunto de referencia
tudo que nao depende do raio (ETH, Hunter, TerraClimate e metadados) e extrai
apenas:

  - S2, S1, PALSAR e SRTM para cada novo raio de Sentinel-2
  - GEDI para cada novo raio de GEDI

As chamadas ao GEE sao paralelizadas com ThreadPoolExecutor e gravadas em
checkpoints, de modo que a execucao pode ser retomada. O par de referencia,
60 m com GEDI a 500 m, e o proprio dados/ifn_features_gee.csv e nao e
reextraido.

Requer uma conta autenticada no Earth Engine; o projeto vem de GEE_PROJECT.

Entradas : dados/ifn_base_treinamento.csv
           dados/ifn_features_gee.csv
Saidas   : dados/ifn_features_s2{B}m_gedi{G}m.csv
Uso      : python 06_extracao_buffers.py
           python 06_extracao_buffers.py --buffers_s2 20,30,100 --buffers_gedi 250,1000
           python 06_extracao_buffers.py --workers 8 --dry_run
"""

import argparse
import os
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import ee
import pandas as pd

# ── Caminhos ──────────────────────────────────────────────────────────────────
DIR = Path(__file__).resolve().parent.parent
DIR_DADOS   = DIR / "dados"
DIR_CKPT    = DIR_DADOS / "ckpt_buffers"
BASE_CSV    = DIR_DADOS / "ifn_base_treinamento.csv"
EXISTENTE   = DIR_DADOS / "ifn_features_gee.csv"

# ── GEE ───────────────────────────────────────────────────────────────────────
PROJETO_GEE = os.environ.get("GEE_PROJECT", "carbonoprojetodoutorado")

# ── Parâmetros de extração, iguais aos do notebook 02 ─────────────────────────
JANELA_S2_1    = 45    # dias — janela primária S2
JANELA_S2_2    = 90    # dias — fallback
MAX_NUVEM_S2   = 20    # % máxima de nuvem por cena
GEDI_ANOS_ANTES = 1
GEDI_ANOS_APOS  = 2
GEDI_ANO_INICIO = 2019
GEDI_ANO_FIM    = 2025

# ── Buffers default (já extraídos em ifn_features_gee.csv) ────────────────────
BUFFER_S2_DEFAULT   = 60
BUFFER_GEDI_DEFAULT = 500

# ── Colunas que dependem do buffer S2/SAR ─────────────────────────────────────
COLS_S2 = [
    "B2","B3","B4","B5","B6","B7","B8","B8A","B11","B12",
    "NDVI","EVI","SAVI","NDWI","NBR","NDRE","BSI","NDI45","CIre","NDMI","NIRv",
    "VV","VH","VV_VH","RVI",
    "PALSAR_HH","PALSAR_HV",
    "elevation","slope","aspect",
    "passagem_s2",
]
# Colunas que dependem do buffer GEDI
COLS_GEDI = ["gedi_agbd","gedi_rh98","gedi_rh75"]

# Colunas a reutilizar do dataset existente (não precisam de re-extração)
COLS_META = [
    "ua","bioma","uf","longitude","latitude",
    "data_campo","ano_campo","agb_media_t_ha",
    "tipo_restauracao","prop_restauracao",
]
COLS_REUTILIZAR = ["canopy_height_eth","mvh_hunter",
                   "precip_anual","temp_max_media","pet_media","umidade_solo"]

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Funções GEE — S2
# ═══════════════════════════════════════════════════════════════════════════════

def _mascara_nuvem_s2(img):
    scl = img.select("SCL")
    return img.updateMask(
        scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)))


def _indices_s2(img):
    B2=img.select("B2"); B3=img.select("B3"); B4=img.select("B4")
    B5=img.select("B5"); B6=img.select("B6"); B7=img.select("B7")
    B8=img.select("B8"); B8A=img.select("B8A"); B11=img.select("B11")

    NDVI  = B8.subtract(B4).divide(B8.add(B4)).rename("NDVI")
    EVI   = B8.subtract(B4).multiply(2.5).divide(
                B8.add(B4.multiply(6)).subtract(B2.multiply(7.5)).add(1)).rename("EVI")
    SAVI  = B8.subtract(B4).multiply(1.5).divide(B8.add(B4).add(0.5)).rename("SAVI")
    NDWI  = B3.subtract(B8).divide(B3.add(B8)).rename("NDWI")
    NBR   = B8.subtract(B11).divide(B8.add(B11)).rename("NBR")
    NDRE  = B8A.subtract(B5).divide(B8A.add(B5)).rename("NDRE")
    BSI   = B11.add(B4).subtract(B8.add(B2)).divide(
                B11.add(B4).add(B8).add(B2)).rename("BSI")
    NDI45 = B5.subtract(B4).divide(B5.add(B4)).rename("NDI45")
    CIre  = B7.divide(B5).subtract(1).rename("CIre")
    NDMI  = B8.subtract(B11).divide(B8.add(B11)).rename("NDMI")
    NIRv  = NDVI.subtract(0.08).multiply(B8).rename("NIRv")

    return img.addBands([NDVI,EVI,SAVI,NDWI,NBR,NDRE,BSI,NDI45,CIre,NDMI,NIRv])


def _extrair_s2_janela(row, buffer_m, janela_dias):
    """Tenta extrair S2 com a janela especificada. Retorna dict ou None."""
    ponto  = ee.Geometry.Point([row["longitude"], row["latitude"]])
    buffer = ponto.buffer(buffer_m)
    data   = pd.Timestamp(row["data_campo"])
    d_ini  = (data - pd.Timedelta(days=janela_dias)).strftime("%Y-%m-%d")
    d_fim  = (data + pd.Timedelta(days=janela_dias)).strftime("%Y-%m-%d")

    bandas_s2 = ["B2","B3","B4","B5","B6","B7","B8","B8A","B11","B12"]
    col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
             .filterBounds(buffer)
             .filterDate(d_ini, d_fim)
             .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", MAX_NUVEM_S2))
             .map(_mascara_nuvem_s2)
             .map(_indices_s2)
             .select(bandas_s2 + ["NDVI","EVI","SAVI","NDWI","NBR","NDRE",
                                  "BSI","NDI45","CIre","NDMI","NIRv"]))
    if col.size().getInfo() == 0:
        return None

    comp = col.median()
    vals = comp.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=buffer, scale=10, maxPixels=50000, bestEffort=True
    ).getInfo()
    if not vals or all(v is None for v in vals.values()):
        return None
    return vals


def _extrair_s1_palsar_srtm(row, buffer_m):
    """Extrai S1, PALSAR e SRTM para uma UA."""
    ponto  = ee.Geometry.Point([row["longitude"], row["latitude"]])
    buffer = ponto.buffer(buffer_m)
    data   = pd.Timestamp(row["data_campo"])
    ano    = int(row["ano_campo"])
    res    = {}

    # Sentinel-1
    d_ini = (data - pd.Timedelta(days=JANELA_S2_1)).strftime("%Y-%m-%d")
    d_fim = (data + pd.Timedelta(days=JANELA_S2_1)).strftime("%Y-%m-%d")
    try:
        s1 = (ee.ImageCollection("COPERNICUS/S1_GRD")
                .filterBounds(buffer).filterDate(d_ini, d_fim)
                .filter(ee.Filter.listContains("transmitterReceiverPolarisation","VV"))
                .filter(ee.Filter.listContains("transmitterReceiverPolarisation","VH"))
                .filter(ee.Filter.eq("instrumentMode","IW"))
                .select(["VV","VH"]))
        comp   = s1.median()
        vv_lin = comp.select("VV").divide(10).pow(10)
        vh_lin = comp.select("VH").divide(10).pow(10)
        rvi    = vh_lin.multiply(4).divide(vv_lin.add(vh_lin)).rename("RVI")
        vv_vh  = comp.select("VV").subtract(comp.select("VH")).rename("VV_VH")
        s1_img = comp.addBands([rvi, vv_vh])
        vals   = s1_img.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=buffer, scale=10, maxPixels=50000, bestEffort=True
        ).getInfo()
        res.update({k: vals.get(k) for k in ["VV","VH","RVI","VV_VH"]})
    except Exception:
        pass

    # PALSAR
    try:
        palsar = (ee.ImageCollection("JAXA/ALOS/PALSAR/YEARLY/SAR_EPOCH")
                    .filter(ee.Filter.calendarRange(ano, ano, "year"))
                    .select(["HH","HV"]).first())
        palsar_db = palsar.log10().multiply(10).subtract(83).rename(["PALSAR_HH","PALSAR_HV"])
        vals = palsar_db.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=buffer, scale=25, maxPixels=50000, bestEffort=True
        ).getInfo()
        res["PALSAR_HH"] = vals.get("PALSAR_HH")
        res["PALSAR_HV"] = vals.get("PALSAR_HV")
    except Exception:
        pass

    # SRTM
    try:
        srtm   = ee.Image("USGS/SRTMGL1_003")
        terr   = ee.Algorithms.Terrain(srtm)
        vals   = terr.select(["elevation","slope","aspect"]).reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=buffer, scale=30, maxPixels=50000, bestEffort=True
        ).getInfo()
        res["elevation"] = vals.get("elevation")
        res["slope"]     = vals.get("slope")
        res["aspect"]    = vals.get("aspect")
    except Exception:
        pass

    return res


def extrair_s2_block_ua(row, buffer_m):
    """Extrai todos os features dependentes do buffer S2 para uma UA."""
    res = {"ua": row["ua"]}

    # S2 — Passagem 1
    try:
        vals = _extrair_s2_janela(row, buffer_m, JANELA_S2_1)
        if vals is not None:
            res.update(vals)
            res["passagem_s2"] = 1
        else:
            # Passagem 2 fallback
            vals2 = _extrair_s2_janela(row, buffer_m, JANELA_S2_2)
            if vals2 is not None:
                res.update(vals2)
                res["passagem_s2"] = 2
            else:
                res["passagem_s2"] = 0
    except Exception:
        res["passagem_s2"] = -1

    # S1, PALSAR, SRTM
    try:
        res.update(_extrair_s1_palsar_srtm(row, buffer_m))
    except Exception:
        pass

    return res


# ═══════════════════════════════════════════════════════════════════════════════
# Funções GEE — GEDI
# ═══════════════════════════════════════════════════════════════════════════════

def _filtrar_gedi_l4a(img):
    return img.updateMask(img.select("l4_quality_flag").eq(1))


def _filtrar_gedi_l2a(img):
    return img.updateMask(
        img.select("quality_flag").eq(1).And(img.select("degrade_flag").eq(0)))


def extrair_gedi_ua(row, buffer_gedi_m):
    """Extrai gedi_agbd, gedi_rh98, gedi_rh75 para uma UA com janela temporal."""
    ano     = int(row["ano_campo"])
    ano_ini = max(ano - GEDI_ANOS_ANTES, GEDI_ANO_INICIO)
    ano_fim = min(ano + GEDI_ANOS_APOS,  GEDI_ANO_FIM)
    d_ini   = f"{ano_ini}-01-01"
    d_fim   = f"{ano_fim}-12-31"

    ponto       = ee.Geometry.Point([row["longitude"], row["latitude"]])
    buffer_gedi = ponto.buffer(buffer_gedi_m)

    res = {"ua": row["ua"], "gedi_agbd": None, "gedi_rh98": None, "gedi_rh75": None}

    try:
        col_l4a = (ee.ImageCollection("LARSE/GEDI/GEDI04_A_002_MONTHLY")
                     .filterDate(d_ini, d_fim)
                     .map(_filtrar_gedi_l4a)
                     .select("agbd"))
        vals_l4a = col_l4a.median().rename("gedi_agbd").reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=buffer_gedi, scale=25, maxPixels=50000, bestEffort=True
        ).getInfo()
        res["gedi_agbd"] = vals_l4a.get("gedi_agbd")
    except Exception:
        pass

    try:
        col_l2a = (ee.ImageCollection("LARSE/GEDI/GEDI02_A_002_MONTHLY")
                     .filterDate(d_ini, d_fim)
                     .map(_filtrar_gedi_l2a)
                     .select(["rh98","rh75"]))
        vals_l2a = col_l2a.median().reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=buffer_gedi, scale=25, maxPixels=50000, bestEffort=True
        ).getInfo()
        res["gedi_rh98"] = vals_l2a.get("rh98")
        res["gedi_rh75"] = vals_l2a.get("rh75")
    except Exception:
        pass

    return res


# ═══════════════════════════════════════════════════════════════════════════════
# Extração paralela com ThreadPoolExecutor
# ═══════════════════════════════════════════════════════════════════════════════

def _extrair_s2_block_parallel(df_base, buffer_m, workers, ckpt_path):
    """Extrai S2+S1+PALSAR+SRTM para todas as UAs com N workers paralelos."""
    if ckpt_path.exists():
        df_ckpt   = pd.read_csv(ckpt_path)
        ja_feitos = set(df_ckpt["ua"])
        resultados = df_ckpt.to_dict("records")
        log.info(f"  Checkpoint S2 {buffer_m}m: {len(ja_feitos)} UAs prontas")
    else:
        ja_feitos  = set()
        resultados = []

    df_faz = df_base[~df_base["ua"].isin(ja_feitos)].reset_index(drop=True)
    if df_faz.empty:
        log.info(f"  S2 {buffer_m}m: todas as UAs já extraídas")
        return pd.DataFrame(resultados)

    log.info(f"  S2 {buffer_m}m: extraindo {len(df_faz)} UAs com {workers} workers")
    t0 = time.time()
    futures_map = {}

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for _, row in df_faz.iterrows():
            fut = executor.submit(extrair_s2_block_ua, row.to_dict(), buffer_m)
            futures_map[fut] = row["ua"]

        for i, fut in enumerate(as_completed(futures_map), 1):
            try:
                res = fut.result(timeout=120)
            except Exception as exc:
                ua  = futures_map[fut]
                res = {"ua": ua, "passagem_s2": -1}
                log.warning(f"  Erro UA {ua}: {exc}")

            resultados.append(res)

            if i % 50 == 0 or i == len(df_faz):
                elapsed = time.time() - t0
                taxa    = i / elapsed if elapsed > 0 else 0.01
                eta     = (len(df_faz) - i) / taxa / 60
                total   = len(ja_feitos) + i
                log.info(f"  [{total:3d}/{len(df_base)}] {total/len(df_base)*100:.0f}%  "
                         f"ETA {eta:.0f} min")
                pd.DataFrame(resultados).to_csv(ckpt_path, index=False)

    log.info(f"  S2 {buffer_m}m concluído em {(time.time()-t0)/60:.1f} min")
    return pd.DataFrame(resultados)


def _extrair_gedi_parallel(df_base, buffer_gedi_m, workers, ckpt_path):
    """Extrai GEDI para todas as UAs com N workers paralelos."""
    if ckpt_path.exists():
        df_ckpt   = pd.read_csv(ckpt_path)
        ja_feitos = set(df_ckpt["ua"])
        resultados = df_ckpt.to_dict("records")
        log.info(f"  Checkpoint GEDI {buffer_gedi_m}m: {len(ja_feitos)} UAs prontas")
    else:
        ja_feitos  = set()
        resultados = []

    df_faz = df_base[~df_base["ua"].isin(ja_feitos)].reset_index(drop=True)
    if df_faz.empty:
        log.info(f"  GEDI {buffer_gedi_m}m: todas as UAs já extraídas")
        return pd.DataFrame(resultados)

    log.info(f"  GEDI {buffer_gedi_m}m: extraindo {len(df_faz)} UAs com {workers} workers")
    t0 = time.time()
    futures_map = {}

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for _, row in df_faz.iterrows():
            fut = executor.submit(extrair_gedi_ua, row.to_dict(), buffer_gedi_m)
            futures_map[fut] = row["ua"]

        for i, fut in enumerate(as_completed(futures_map), 1):
            try:
                res = fut.result(timeout=120)
            except Exception as exc:
                ua  = futures_map[fut]
                res = {"ua": ua, "gedi_agbd": None, "gedi_rh98": None, "gedi_rh75": None}
                log.warning(f"  Erro UA {ua}: {exc}")

            resultados.append(res)

            if i % 50 == 0 or i == len(df_faz):
                elapsed = time.time() - t0
                taxa    = i / elapsed if elapsed > 0 else 0.01
                eta     = (len(df_faz) - i) / taxa / 60
                total   = len(ja_feitos) + i
                log.info(f"  [{total:3d}/{len(df_base)}] {total/len(df_base)*100:.0f}%  "
                         f"ETA {eta:.0f} min")
                pd.DataFrame(resultados).to_csv(ckpt_path, index=False)

    log.info(f"  GEDI {buffer_gedi_m}m concluído em {(time.time()-t0)/60:.1f} min")
    return pd.DataFrame(resultados)


# ═══════════════════════════════════════════════════════════════════════════════
# Montagem dos CSVs finais
# ═══════════════════════════════════════════════════════════════════════════════

def montar_csv_final(df_base, df_existente, df_s2_block, df_gedi_block,
                     buf_s2, buf_gedi):
    """
    Combina as extrações parciais com as colunas reutilizadas do dataset existente.
    Salva em dados/ifn_features_s2{buf_s2}m_gedi{buf_gedi}m.csv
    """
    cols_meta  = [c for c in COLS_META if c in df_base.columns]
    df_final   = df_base[cols_meta].copy()

    # Colunas reutilizadas do dataset existente (ETH, Hunter, TerraClimate)
    cols_reuse = [c for c in COLS_REUTILIZAR if c in df_existente.columns]
    df_final   = df_final.merge(df_existente[["ua"] + cols_reuse],
                                on="ua", how="left")

    # S2+S1+PALSAR+SRTM do novo buffer
    cols_s2_ok = [c for c in COLS_S2 if c in df_s2_block.columns]
    df_final   = df_final.merge(df_s2_block[["ua"] + cols_s2_ok],
                                on="ua", how="left")

    # GEDI do novo buffer
    cols_gedi_ok = [c for c in COLS_GEDI if c in df_gedi_block.columns]
    df_final     = df_final.merge(df_gedi_block[["ua"] + cols_gedi_ok],
                                  on="ua", how="left")

    # Arquivo de saída
    if buf_s2 == BUFFER_S2_DEFAULT and buf_gedi == BUFFER_GEDI_DEFAULT:
        out_path = DIR_DADOS / "ifn_features_gee.csv"
    else:
        out_path = DIR_DADOS / f"ifn_features_s2{buf_s2}m_gedi{buf_gedi}m.csv"

    df_final.to_csv(out_path, index=False)
    log.info(f"  Salvo: {out_path.name}  ({df_final.shape[0]} × {df_final.shape[1]})")
    return out_path


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--buffers_s2",   default="20,30,100",
                        help="Buffers S2/S1/PALSAR/SRTM em metros (default: 20,30,100)")
    parser.add_argument("--buffers_gedi", default="250,1000",
                        help="Buffers GEDI em metros (default: 250,1000)")
    parser.add_argument("--workers",      type=int, default=8,
                        help="Threads paralelas por extração (default: 8)")
    parser.add_argument("--dry_run",      action="store_true",
                        help="Estima tempo sem executar a extração GEE")
    args = parser.parse_args()

    buffers_s2   = [int(b) for b in args.buffers_s2.split(",")]
    buffers_gedi = [int(b) for b in args.buffers_gedi.split(",")]

    # Buffers que realmente precisam de nova extração (pular os defaults)
    novos_s2   = [b for b in buffers_s2   if b != BUFFER_S2_DEFAULT]
    novos_gedi = [b for b in buffers_gedi if b != BUFFER_GEDI_DEFAULT]

    # ── Estimativa de tempo ─────────────────────────────────────────────────
    # Medidas do notebook 02 (sequencial): S2+S1+PALSAR ~2.3 s/UA, GEDI ~1.6 s/UA
    UA = 460
    S2_SEG_UA   = 2.3
    GEDI_SEG_UA = 1.6
    speedup     = min(args.workers, 6)   # GEE limita concorrência efetiva

    t_s2_seq  = UA * S2_SEG_UA * len(novos_s2)   / 60
    t_s2_par  = t_s2_seq / speedup
    t_g_seq   = UA * GEDI_SEG_UA * len(novos_gedi) / 60
    t_g_par   = t_g_seq / speedup
    t_total   = t_s2_par + t_g_par

    print("=" * 60)
    print(f"Buffers S2/S1/PALSAR/SRTM: {buffers_s2} m")
    print(f"Buffers GEDI: {buffers_gedi} m")
    print(f"Workers: {args.workers}  (speedup estimado: {speedup}×)")
    print(f"Novos buffers S2:   {novos_s2} ({len(novos_s2)} extrações)")
    print(f"Novos buffers GEDI: {novos_gedi} ({len(novos_gedi)} extrações)")
    print(f"\nTempo estimado:")
    print(f"  S2/S1/PALSAR (sequencial): {t_s2_seq:.0f} min")
    print(f"  S2/S1/PALSAR (paralelo):   {t_s2_par:.0f} min")
    print(f"  GEDI (sequencial):         {t_g_seq:.0f} min")
    print(f"  GEDI (paralelo):           {t_g_par:.0f} min")
    print(f"  TOTAL estimado:            {t_total:.0f} min  ({t_total/60:.1f} h)")
    print("=" * 60)

    if args.dry_run or not novos_s2 and not novos_gedi:
        print("--dry_run: nenhuma extração executada.")
        return

    # ── Inicializar GEE ─────────────────────────────────────────────────────
    try:
        ee.Initialize(project=PROJETO_GEE)
        log.info(f"GEE inicializado: {PROJETO_GEE}")
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=PROJETO_GEE)

    DIR_CKPT.mkdir(exist_ok=True)
    df_base      = pd.read_csv(BASE_CSV, parse_dates=["data_campo"])
    df_existente = pd.read_csv(EXISTENTE)
    log.info(f"Base IFN: {len(df_base)} UAs")

    t_global = time.time()

    # ── Extrações S2/S1/PALSAR/SRTM ─────────────────────────────────────────
    cache_s2 = {}   # buffer_m → DataFrame parcial
    for buf in novos_s2:
        log.info(f"\n[S2 block] Buffer = {buf} m")
        ckpt = DIR_CKPT / f"s2_{buf}m.csv"
        df   = _extrair_s2_block_parallel(df_base, buf, args.workers, ckpt)
        cache_s2[buf] = df

    # Dataset existente para o buffer padrão
    cols_s2_ok = [c for c in COLS_S2 if c in df_existente.columns]
    cache_s2[BUFFER_S2_DEFAULT] = df_existente[["ua"] + cols_s2_ok].copy()

    # ── Extrações GEDI ───────────────────────────────────────────────────────
    cache_gedi = {}
    for buf in novos_gedi:
        log.info(f"\n[GEDI] Buffer = {buf} m")
        ckpt = DIR_CKPT / f"gedi_{buf}m.csv"
        df   = _extrair_gedi_parallel(df_base, buf, args.workers, ckpt)
        cache_gedi[buf] = df

    # Dataset existente para o buffer GEDI padrão
    cols_gedi_ok = [c for c in COLS_GEDI if c in df_existente.columns]
    cache_gedi[BUFFER_GEDI_DEFAULT] = df_existente[["ua"] + cols_gedi_ok].copy()

    # ── Montar CSVs combinados ───────────────────────────────────────────────
    log.info("\n[Montagem] Criando CSVs combinados...")
    todos_s2   = sorted(set(buffers_s2)   | {BUFFER_S2_DEFAULT})
    todos_gedi = sorted(set(buffers_gedi) | {BUFFER_GEDI_DEFAULT})

    for buf_s2 in todos_s2:
        for buf_gedi in todos_gedi:
            if buf_s2 == BUFFER_S2_DEFAULT and buf_gedi == BUFFER_GEDI_DEFAULT:
                continue  # arquivo original já existe
            montar_csv_final(
                df_base, df_existente,
                cache_s2[buf_s2], cache_gedi[buf_gedi],
                buf_s2, buf_gedi,
            )

    elapsed = (time.time() - t_global) / 60
    log.info(f"\nConcluído em {elapsed:.1f} min")
    log.info("Próximo passo: python 06_sensibilidade_buffer.py --modo offline "
             "--buffers_s2 20,30,60,100 --buffers_gedi 250,500,1000")


if __name__ == "__main__":
    main()
