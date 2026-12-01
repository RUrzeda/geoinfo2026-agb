# Multimodal AGB estimation in Brazilian secondary forests

Code and data of the methodology published in:

> Paiva, R. U.; Ferreira, M. E. **Multimodal Analysis and Spatial Generalization for
> Aboveground Biomass Estimation in Secondary Forests.** Brazilian Symposium on
> Geoinformatics (GEOINFO), 2026.

Aboveground biomass (AGB) of 460 sample units (SUs) of the Brazilian National
Forest Inventory (IFN-Brasil) in the Amazon and the Cerrado, all classified as
secondary forest, modelled from 39 candidate predictors drawn from six remote
sensing and environmental modalities. Random Forest, XGBoost, their ensemble
(Voting) and a linear regression on canopy height alone are evaluated under
random partitions and under leave-one-biome-out (LOBO) and leave-one-state-out
(LOSO) protocols.

---

## Layout

```
codigo/           pipeline, in run order
codigo/figuras/   plotting scripts
dados/            field base, extracted predictors and result tables
```

The raw IFN spreadsheets and the IBGE boundaries are not stored here; see
[External data](#external-data). The plotting scripts write into a `figuras/`
directory that they create; steps 01, 03, 05 and 07 also drop diagnostic plots of
their own there.

---

## Environment

Developed on Python 3.10.20, with the versions pinned in
[`requirements.txt`](requirements.txt):

```bash
conda create -n agb python=3.10 && conda activate agb && pip install -r requirements.txt
```

Steps 02 and 06 call Google Earth Engine and need an authenticated account
(`earthengine authenticate`). They read the project id from `GEE_PROJECT`:

```bash
export GEE_PROJECT=your-earthengine-project
```

Everything else runs offline from the CSV files in `dados/`, so all statistics
and plots can be rebuilt without Earth Engine.

---

## Running it

Run from inside `codigo/`; the notebooks resolve `../dados` and expect that
working directory.

| # | Step | Needs | Produces | Approx. time |
|---|------|-------|----------|--------------|
| 01 | `01_aquisicao_dados.ipynb` | internet | `ifn_base_treinamento.csv` | ~5 min |
| 02 | `02_extracao_gee.ipynb` | Earth Engine | `ifn_features_gee.csv` | hours |
| 03 | `03_modelagem.py` | step 02 | nested CV, out-of-fold predictions, tree-spread intervals, LOBO/LOSO, variable selection | ~1–3 h |
| 04 | `04_ablacao_voting.py` | step 03 | `ablacao_voting.csv` | ~1.5 min |
| 05 | `05_shap_oof.ipynb` | step 03 | `shap_values.csv`, `shap_importancia.csv` | ~10 min |
| 06 | `06_extracao_buffers.py` | Earth Engine | the 11 `ifn_features_s2*m_gedi*m.csv` | hours |
| 07 | `07_sensibilidade_buffer.py` | step 06 | `sensibilidade_buffer.csv` | ~30 min |
| 08 | `08_baseline_e_comparacoes.py` | step 03 | `baseline_comparacoes.csv` | ~10 s |

Then, from inside `codigo/figuras/`:

```bash
python fig01_fluxograma.py          # methodology diagram
IBGE_DIR=/path/to/shapefiles python fig02_mapa.py   # map of the sample units
python fig03_shap_beeswarm.py       # SHAP beeswarm
python fig04_validacao_espacial.py  # LOBO and LOSO results
```

Only `fig02_mapa.py` needs an external download; the other three run from
`dados/` alone.

Steps 03 to 08 and the four plots are deterministic — every model is seeded with
`random_state=42`. Re-running step 04 and the plotting scripts against the files
in `dados/` reproduces `ablacao_voting.csv` byte for byte and all four images
pixel for pixel.

---

## The data

| File | Rows | Content |
|------|------|---------|
| `ifn_base_treinamento.csv` | 460 | SU identifier, biome, state, coordinates, field date, AGB |
| `ifn_features_gee.csv` | 460 | the same SUs with every extracted band and index (75 columns; 39 of them are the candidate predictors, the rest are Sentinel-2 quality layers and identifiers kept from the extraction) |
| `features_selecionadas_meta.csv` | 39 | each candidate, its modality, how many of the five folds kept it, and whether it belongs to the fixed set of 34 |
| `features_selecionadas.json` | 34 | the fixed set used in the SHAP step |
| `features_rfecv_sem_eth.json` | 5 | the same selection for the variant without ETH |
| `nested_cv_resultados.csv` | 30 | R² per model, variant and fold (3 models × 2 variants × 5 folds) |
| `oof_predictions.csv` | 460 | observed and out-of-fold predicted AGB, residual, biome, state |
| `prediction_intervals.csv` | 460 | the 0.10 and 0.90 percentiles of the Random Forest tree spread |
| `spatial_cv_resultados.csv` | 12 | LOBO (2 biomes) and LOSO (10 states): R², RMSE, MAE |
| `ablacao_voting.csv` | 9 | the ablation configurations |
| `ablacao_grupos.csv` | 12 | a separate Random-Forest ablation written by step 03 |
| `shap_values.csv` | 460 | out-of-fold SHAP contribution of each of the 34 predictors, per SU |
| `shap_importancia.csv` | 34 | mean absolute, mean signed and SD of the SHAP values |
| `sensibilidade_buffer.csv` | 12 | the scale test: mean fold R², out-of-fold R² and candidate count per buffer pair |
| `baseline_comparacoes.csv` | 27 | the linear baseline and the paired comparisons from step 08 |
| `ifn_features_s2*m_gedi*m.csv` | 460 each | the 11 alternative extractions of the scale test |

Column names and the `bioma` and `tipo_restauracao` values are in Portuguese,
matching the IFN source. AGB is in t ha⁻¹ throughout; `agb_media_kg_ha` in the
field base is the original IFN column, divided by 1000 to give `agb_media_t_ha`.

**Extraction scales.** `ifn_features_gee.csv` uses a 60 m radius for every
product except GEDI, which uses 500 m. The eleven files of the scale test cover
the other combinations of 20, 30, 60 and 100 m for Sentinel-2 against 250, 500
and 1,000 m for GEDI. The twelfth cell of that grid, 60 m with GEDI at 500 m, is
`ifn_features_gee.csv` itself, which is why only eleven are stored; step 07
applies that convention when it loads the grid.

---

## Caveats

**The ablation is not comparable with the nested-CV results.** It uses one 5-fold
partition with fixed hyperparameters and no per-fold RFECV, so each configuration
is judged on its whole modality group. Its values compare with each other, not
with the nested-CV rows, which carry the cost of selection and tuning inside
every fold.

**`ablacao_voting.csv` has nine rows.** Eight are modality configurations: the
complete set, structure, optical, climate, without structure, without climate,
structure with SAR, and structure with optical. The ninth, `RFECV selecionadas`,
evaluates the fixed set of 34 predictors, which is the same configuration already
measured by the nested CV in step 03.

**SHAP is out-of-fold, but the variable set is not.** Step 05 refits RF and
XGBoost in the same five folds and takes each SU's contributions from a model
that never saw it. The 34 predictors, however, were chosen by RFECV over all 460
SUs, so the contributions describe the model inside an already selected space and
are not an unbiased measure of importance.

**The tree-spread intervals are not fully out-of-fold.** The Random Forest behind
`prediction_intervals.csv` is refitted in each of the five folds, but it runs on
the globally imputed matrix and on the fixed set of 34 predictors chosen over all
460 SUs. The reported coverage therefore sits on the optimistic side of a strictly
nested procedure — which matters little here, since the finding is
under-coverage (70.2% against a nominal 80%).

**Step 03 supersedes earlier exploratory notebooks.** It redoes RFECV and the
median imputation inside each outer fold, including in LOBO and LOSO. Earlier
feature-selection and modelling notebooks imputed globally; they are not included
here, because their results differ.

---

## External data

**IFN-Brasil** — Biomass and Carbon Panel, Land Use and Regeneration tables,
September 2025 edition, from the Brazilian Forest Service open data portal
(<https://dados.florestal.gov.br>). Step 01 fetches them through the CKAN API and
caches them in `dados/brutos/` (about 90 MB, of which one 53 MB CSV), so the
chain runs from zero with no manual download.

**IBGE boundaries** — needed only by `fig02_mapa.py`: state limits
(`BR_UF_2024`) and the 1:250,000 biome limits (`lm_bioma_250`), from
<https://geoftp.ibge.gov.br>. Unpack both shapefiles into one directory and point
`IBGE_DIR` at it, or place them in `limites/` next to this README.

---

## Licence

Code (`codigo/`): MIT, see [`LICENSE`](LICENSE).

Data (`dados/`), and the images the scripts generate: CC BY 4.0, see
[`LICENSE-DATA`](LICENSE-DATA). The tables are derived from IFN-Brasil data
published by the Brazilian Forest Service; please cite both the paper above and
the original inventory.
