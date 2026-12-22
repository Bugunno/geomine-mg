# GeoMine MG — Mapping Open-Pit Mining with GeoAI

**Detecting open-pit mining areas in Minas Gerais (Brazil) from Sentinel-2 imagery, measuring how much they grew between 2019 and 2025, and checking every number against an independent human review.**

End-to-end GeoAI project: satellite data search via STAC, ground truth from MapBiomas and OpenStreetMap, a geospatial lakehouse on Databricks (Unity Catalog, spatial SQL, H3), a zero-shot foundation-model baseline, a trained U-Net, morphological post-processing, a blind stratified human review in QGIS, and experiment tracking in MLflow.

![U-Net mining polygons over Sentinel-2, Itabira and Mariana, 2019 and 2025](docs/img/unet_polygons.png)

> 🇧🇷 Notebooks and comments are in Portuguese; this README is in English.
>
> **Run it on Kaggle:** [public notebooks](KAGGLE_LINK) · Datasets: [ground truth](KAGGLE_DATASET_LINK_1) · [human review](KAGGLE_DATASET_LINK_2)

---

## Key results

| Question | Answer |
|---|---|
| Does a trained model beat simple baselines on an **unseen** area? | **Yes.** U-Net IoU on the test area (Mariana): **0.71 / 0.70** (2019 / 2025) vs NDVI 0.65 / 0.54 and zero-shot LangSAM 0.20 / 0.25 — all measured against MapBiomas |
| How good is it **really**? | Against a blind human review, the U-Net's IoU in Mariana is **0.53** — MapBiomas itself scores **0.59**. The 0.70 measured against MapBiomas overstated real quality |
| How much mining is there in 2025? | Stratified estimate with 95% CI: **Mariana 3,166 ± 953 ha**, **Itabira 4,443 ± 1,258 ha**. The U-Net map for Mariana (3,273 ha) falls closest to the center of the interval |
| How much did mining grow 2019 → 2025? | Two independent sources agree on the order of magnitude: **Itabira +291 ha (MapBiomas) / +351 ha (U-Net)**; **Mariana +479 ha / +461 ha** |
| Where did it grow? | H3 (res 8) hotspot analysis: the single largest change is a hexagon in Itabira going from 4.5 to 45 ha; 7 of the 10 largest advances are in Mariana |

**Main lesson:** the bottleneck was **label quality, not the model**. A U-Net trained on MapBiomas labels learns MapBiomas — including its errors. The next iteration should invest in better labels (reviewed points, negative examples of natural rock outcrops), not a bigger network.

---

## Architecture

```
 Sentinel-2 (STAC)   MapBiomas Col.11   OpenStreetMap   IBGE
        │                   │                 │
        ▼                   ▼                 ▼
 ┌──────────────── Kaggle (GPU) ────────────────┐      ┌──────── Databricks Free Edition ────────┐
 │ 01 AOIs & CRS        03 Cloud-free composites │      │ 05 Lakehouse bronze → silver → gold      │
 │ 02 Ground truth      04 Tiles + masks         │ ───▶ │    GEOMETRY(31983), ST_* SQL, H3, UC      │
 │ 06 Zero-shot LangSAM 07 U-Net training        │      │ 10 Model results + MLflow tracking       │
 │ 08 Post-processing   09 Stratified review    │      └──────────────────────────────────────────┘
 └───────────────────────────────────────────────┘                     │
                      │                                                ▼
                      ▼                                     Gold tables / dashboard
                QGIS: blind human review (200 points) · final map layout
```

**Design choice:** rasters (imagery, tiles, model inference) run where there is a GPU (Kaggle); vectors, metrics and decisions live in the governed lakehouse (Databricks + Unity Catalog), which is the system of record.

---

## Pipeline

| # | Notebook | What it does | Key output |
|---|---|---|---|
| 01 | `notebooks/etapa1_aoi.ipynb` | Two 10×10 km AOIs (Itabira = train, Mariana = test) in SIRGAS 2000 / UTM 23S | `aoi.gpkg` |
| 02 | `etapa2_ground_truth.ipynb` | MapBiomas Col. 11 class 30 via Earth Engine + OSM `landuse=quarry`; source agreement (IoU) | `ground_truth.gpkg` |
| 03 | `etapa3_sentinel2_stac.ipynb` | Sentinel-2 L2A via Planetary Computer STAC, SCL cloud mask, median composite, **+1000 offset harmonization** (baseline ≥ 04.00) | 4 composites (2 AOIs × 2 years) |
| 04 | `etapa4_tiles.ipynb` | 256×256 tiles, 50% overlap, masks with ignore index 255, leak-free spatial split | 70 train / 28 val / 98 test tiles |
| 05 | `etapa5_databricks_lakehouse.ipynb` | Bronze/silver/gold, `ST_*` spatial SQL, H3 hotspots, UC comments/tags/lineage | `gold_mineracao_h3` |
| 06 | `etapa6_langsam_zero_shot.ipynb` | Grounding DINO + SAM zero-shot, calibrated on train area only | baseline metrics |
| 07 | `etapa7_unet.ipynb` | U-Net (ResNet-34, 4 bands), BCE + Dice, augmentation, early stopping, threshold tuned on validation | model + metrics |
| 08 | `etapa8_pos_processamento.ipynb` | Morphological cleaning tuned on train area, vectorization, Douglas-Peucker | GeoPackage + GeoParquet |
| 09 | `etapa9a/9b` | Blind stratified sample (4 strata × 25 points × 2 AOIs), QGIS labeling, stratified area estimator with 95% CI | accuracy vs human, area ± CI |
| 10 | `etapa10_databricks_mlflow.ipynb` | Predictions into the lakehouse, SQL cross-checks, one MLflow run per method | MLflow experiment |

---

## Results in detail

### Detection metrics (reference: MapBiomas, test area Mariana)

| Method | IoU 2019 | IoU 2025 |
|---|---|---|
| LangSAM zero-shot | 0.195 | 0.246 |
| NDVI < 0.2 | 0.648 | 0.535 |
| **U-Net** | **0.705** | **0.696** |

![NDVI vs LangSAM on Mariana 2019](docs/img/ndvi_vs_langsam_mariana2019.png)

The zero-shot model **degenerated**: Grounding DINO returned at least one box covering almost the whole image and SAM filled it — precision ≈ prevalence of mining, i.e. "everything is a mine". Classic domain shift (trained on ground-level photos, not 10 m top-down imagery). Tiled inference and a max-box-size filter would be the fix; it was documented and deliberately not pursued in favor of the trained model.

### Against a blind human review (area-weighted)

| Area | Source | Precision (user's) | Recall (producer's) | IoU |
|---|---|---|---|---|
| Itabira (train) | U-Net | 0.71 | 0.58 | 0.47 |
| Itabira (train) | MapBiomas | 0.70 | 0.53 | 0.43 |
| Mariana (test) | U-Net | 0.68 | 0.71 | 0.53 |
| Mariana (test) | MapBiomas | 0.80 | 0.70 | 0.59 |

Where the two maps disagree, neither wins (humans confirmed mining in 38% of U-Net-only points and 37% of MapBiomas-only points): disagreement zones are mostly edges and transitions, where 10 m vs 30 m resolution and class definitions matter most.

---

## Engineering decisions worth noting

- **No data leakage:** train and test AOIs are geographically separate; validation is a spatial band inside the train AOI; all thresholds, prompts and cleaning parameters were chosen on train/validation only.
- **Sentinel-2 harmonization:** scenes from processing baseline ≥ 04.00 carry a +1000 offset; without removing it, 2025 looks "brighter" than 2019 and change detection breaks.
- **Cross-validation of pipelines:** IoU computed in Python (raster) and in Databricks SQL (vector) matched (0.57 / 0.26); H3 aggregation reconciled to the total area with 0% difference.
- **Reproducibility:** GPU training is not fully deterministic even with fixed seeds — committed-run numbers are the ones reported and used downstream.
- **Idempotent lakehouse:** `CREATE OR REPLACE` / overwrite everywhere; re-running yields the same tables.
- **Metric honesty:** a metric measures agreement with its reference, not truth. The human review lowered the U-Net's IoU from 0.70 to 0.53 — and that is the number that matters.

---

## Stack

Python · GeoPandas · Rasterio · Shapely · xarray · odc-stac · pystac-client · Google Earth Engine · OSMnx · PyTorch · segmentation-models-pytorch · Hugging Face Transformers (Grounding DINO, SAM) · Databricks (Unity Catalog, spatial SQL, H3, MLflow) · QGIS · Kaggle

## Data sources & licenses

- **Sentinel-2 L2A** — Copernicus / ESA, via Microsoft Planetary Computer
- **MapBiomas Collection 11** — Projeto MapBiomas (CC BY 4.0), via Google Earth Engine
- **OpenStreetMap** — © OpenStreetMap contributors (ODbL)
- **Esri World Imagery** — used only as visual reference during human review

## How to reproduce

1. Run notebooks 01 → 04 on Kaggle (GPU not needed); commit each version so outputs become inputs for the next.
2. Notebook 02 needs a free Earth Engine noncommercial project; run it interactively and publish `ground_truth.gpkg` as a Kaggle dataset.
3. Run 06 and 07 on a Kaggle GPU (T4).
4. Run 08 and 09a; label `revisao_pontos.gpkg` in QGIS (protocol in the notebook); upload as a dataset and run 09b.
5. Upload outputs to a Unity Catalog volume and run 05 and 10 on Databricks Free Edition (serverless).

## Author

**Bruno Petelin** — Tech Lead & Data Engineering Coordinator · [linkedin.com/in/bruno-petelin](https://linkedin.com/in/bruno-petelin)
