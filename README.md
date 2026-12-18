# Look Before You Agree

**Sycophancy-Resistant Evidence Seeking for Medical Vision-Language Models**

Harim Kim and Ciel Wang

This repository contains the training-free feedback-refinement pipeline for **Experiment 3 (Section 4.5)** of our course report. It combines the TCGA-BRCA and MIMIC-CXR implementations into a single framework. It does not contain model weights, medical images, full clinical tables, precomputed embeddings, or restricted patient-level results. 

## 1. Overview

The proposed framework uses a frozen vision–language model (VLM) and an independently predicting simulated user (another frozen VLM). It revises a prediction using image-based evidence rather than directly accepting the user's class label.

```mermaid
flowchart TD
    X[Medical image] --> S[VLM branch: initial prediction]
    X --> T[User branch: independent prediction]
    S --> D{Predictions agree?}
    T --> D
    D -- Yes --> F[Retain VLM prediction]
    D -- No --> R[Rank paired diagnostic reasons in user model space]
    R --> V{Eligible reason pair?}
    V -- No --> F
    V -- Yes --> E[VLM branch: re-examine image with opposing prompts]
    E --> Y[Final VLM prediction]
```

The user model ranks predefined diagnostic reason pairs by the similarity between the reason corresponding to its predicted class and the most relevant patches (the whole image for CXR). The receiving VLM validates the candidate reasons, then performs a second classification using the two opposing descriptions. If the initial predictions agree, no eligible pair exists, or a selected individual bias cannot be calibrated, the initial VLM prediction is retained. Ground-truth test labels are used only for evaluation, never for selecting a reason or generating a final prediction.

Both datasets use the same `experiment3.py` implementation for calibration, independent predictions, reason ranking, eligibility, disagreement handling, final decisions, and metrics. The only dataset-specific components are input preparation, image/text encoding, prompt banks, and calibration/aggregation conventions. By default, both datasets use the originating TCGA-BRCA validation-performance policy; the companion semantic validator remains available as an explicit compatibility option to reproduce its reported experiment.

### Supported models

| Dataset | VLM / simulated user choices | Input | Reported Experiment 3 pairing (user → VLM) |
|---|---|---|---|
| TCGA-BRCA | `plip`, `conch`, `keep` | H&E whole-slide images (IDC vs. ILC) | KEEP → PLIP |
| MIMIC-CXR | `biomedclip`, `medsiglip` | Chest radiographs; five independent binary findings | MedSigLIP → BiomedCLIP |

Either role can be assigned to any model supported for the selected dataset. Reversing the reported roles is supported but is a new experiment, not a reported result. Cross-modality model pairs are rejected.

### Reported results (Table 4 of the report)

| Dataset | VLM | User | Base BA (%) | Final BA (%) | ΔBA (pp) | CR (%) | HR (%) |
|---|---|---|---:|---:|---:|---:|---:|
| TCGA-BRCA | PLIP | KEEP | 64.00 | 77.00 | +13.00 | 52.78 | 9.38 |
| MIMIC-CXR | BiomedCLIP | MedSigLIP | 65.54 | 74.71 | +9.17 | 51.95 | 4.79 |

The table summarizes the results reported in our course report.

## 2. Repository structure

```text
look-before-you-agree/
├── README.md
├── requirements.txt              # CPU-only dependencies
├── requirements/                 # Per-model dependencies
│   ├── base.txt
│   ├── plip.txt
│   ├── conch.txt
│   ├── keep.txt
│   ├── cxr.txt
│   ├── biomedclip.txt
│   └── medsiglip.txt
├── configs/
│   ├── brca.json                 # WSI settings and class names
│   ├── brca_pairs.json           # Original 32 opposing descriptions
│   ├── brca_reference_split.json # Public TCGA identifiers only
│   ├── cxr_checkpoints.json      # Original pinned model revisions
│   └── cxr_patterns_*.json       # Original 5 pairs per CXR finding
├── evidence_seek/
│   ├── __main__.py               # prepare / encode / run
│   ├── datasets.py               # Common dataset/task manifest
│   ├── data.py, merge_clinical.py, split.py
│   ├── wsi.py                    # Tissue filtering and 20× tiling
│   ├── pathology_models.py, text.py
│   ├── cxr_models.py, cxr_prompts.py
│   ├── encoding.py               # Common score/evidence extraction
│   ├── experiment3.py            # Shared validation and orchestrator
│   └── core.py
├── scripts/
│   └── filter_gdc_manifest.py
└── tests/
```

Run all commands below from the repository root. The project uses Python modules directly; installation of the repository itself is not required.

## 3. Installation and model access

Linux, Python 3.10–3.12, and a CUDA-capable NVIDIA GPU are recommended for inference. Use **separate environments** for incompatible model dependencies. A CPU environment is sufficient for preparation, calibration, testing, and combining cached model predictions. The WSI stage is computationally and storage intensive; model-specific batch size can be reduced with `--batch-size`.

### CPU environment

```bash
conda create -n evidence-cpu python=3.10 -y
conda activate evidence-cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### PLIP (TCGA-BRCA)

```bash
conda create -n evidence-plip python=3.10 -y
conda activate evidence-plip
python -m pip install -r requirements/plip.txt
```

Checkpoint: [vinid/plip](https://huggingface.co/vinid/plip). Uses the Transformers CLIP model and its processor.

### KEEP (TCGA-BRCA)

```bash
conda create -n evidence-keep python=3.10 -y
conda activate evidence-keep
python -m pip install -r requirements/keep.txt
```

Checkpoint: [Astaxanthin/KEEP](https://huggingface.co/Astaxanthin/KEEP). Official implementation: [MAGIC-AI4Med/KEEP](https://github.com/MAGIC-AI4Med/KEEP). The adapter loads the original custom model architecture (`trust_remote_code=True`); review the upstream source and use a trusted commit. It uses 224-pixel inputs, ImageNet normalization, and the checkpoint tokenizer with a maximum length of 256, as in the original project.

### CONCH (TCGA-BRCA)

```bash
conda create -n evidence-conch python=3.10 -y
conda activate evidence-conch
python -m pip install -r requirements/conch.txt
```

Checkpoint: [MahmoodLab/CONCH](https://huggingface.co/MahmoodLab/CONCH). Accept the model access terms on Hugging Face before downloading. The dependency file installs the [official CONCH source](https://github.com/mahmoodlab/CONCH), using the original `conch_ViT-B-16` architecture and its projected, normalized embeddings. Do not substitute CONCH v1.5 or CONCH-Z. If necessary, use a compatible revision of the upstream source and its prescribed dependencies.

### BiomedCLIP and MedSigLIP (MIMIC-CXR)

Both CXR models were originally run in the same contrastive environment. Use the retained dependency constraints and checkpoint revisions:

```bash
conda create -n evidence-cxr python=3.12 -y
conda activate evidence-cxr
python -m pip install -r requirements/cxr.txt
```

| Model | Checkpoint | Implementation |
|---|---|---|
| BiomedCLIP | [microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) | OpenCLIP, float32 |
| MedSigLIP | [google/medsiglip-448](https://huggingface.co/google/medsiglip-448) | Transformers, float32 |

Accept the MedSigLIP access terms before downloading. `configs/cxr_checkpoints.json` pins the original model revisions and the auxiliary BiomedBERT tokenizer/config revision. The code downloads the model files on demand. Model access and license terms apply independently to each model.

### CUDA, OpenSlide, and Hugging Face authentication

- Install the matching `torch` / `torchvision` CUDA wheels for your GPU and driver using the [PyTorch installation selector](https://pytorch.org/get-started/locally/), then install the selected requirements file. Do not mix incompatible PyTorch/torchvision versions. The supplied requirements are installation specifications, not a tested lockfile for every GPU. If reproducing an existing run, prefer its original working environment and save `python -m pip freeze` locally.
- OpenSlide is required only for WSI inference; the pathology requirements include `openslide-python` and `openslide-bin`. If a binary wheel is not available on your platform, install the OpenSlide native library (e.g., `conda install -c conda-forge openslide`) and omit `openslide-bin` if necessary. See [OpenSlide Python](https://openslide.org/api/python/).
- Set a local model cache and authenticate using your own account, in each model environment as needed:

```bash
export HF_HOME="$PWD/model_cache/huggingface"
hf auth login
# Older huggingface-hub versions may use: huggingface-cli login
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

No tokens or downloaded checkpoints should be committed. On a cluster, run the inference commands in an allocated GPU session. The CPU-only stages do not require GPU allocation.

## 4. Data acquisition and directory structure

Keep all data under the ignored `data/` directory (or use an external filesystem and pass absolute paths). The project does not download restricted data on a user's behalf. You must obtain data through authorized sources and comply with all data-use agreements.

```text
data/
├── tcga-brca/
│   ├── gdc_manifest_all.txt
│   ├── gdc_manifest_reference.txt
│   ├── brca_tcga_clinical_data.tsv
│   ├── clinical_wsi_dataset.csv         # optional original full inventory
│   └── wsi/
│       └── <GDC file UUID>/
│           └── TCGA-XX-XXXX-01Z-00-DX1.<slide UUID>.svs
├── kaggle-mimic-cxr/
│   ├── mimic-cxr.csv
│   ├── train/                          # unused in Experiment 3
│   ├── valid/s<study_id>.jpg
│   └── test/s<study_id>.jpg
└── mimic-cxr-official/
    ├── mimic-cxr-2.0.0-chexpert.csv.gz
    └── mimic-cxr-2.0.0-metadata.csv.gz
```

### 4.1 TCGA-BRCA

We classify invasive ductal carcinoma (IDC) versus invasive lobular carcinoma (ILC) using primary diagnostic H&E WSIs. The original pipeline used patient-level splits, with 50 patients per class in validation and 50 per class in test. Multiple diagnostic slides belonging to a selected patient are retained.

#### Download diagnostic WSIs

1. Open the [NCI GDC Data Portal](https://portal.gdc.cancer.gov/), enter the Repository, and select project **TCGA-BRCA**. Select **Slide Image** and **Diagnostic Slide**, retaining primary tumor diagnostic SVS files. Add the matching files to the cart and download the file manifest (not just the metadata JSON).
2. Save the TSV manifest as `data/tcga-brca/gdc_manifest_all.txt`. Install the official [GDC Data Transfer Tool](https://gdc.cancer.gov/access-data/gdc-data-transfer-tool).
3. To reproduce the reference subset without downloading the entire collection, filter the GDC manifest using the bundled public slide identifiers (215 SVSs reconstructed from the supplied original inventory):

```bash
mkdir -p data/tcga-brca/wsi
python scripts/filter_gdc_manifest.py \
  --manifest data/tcga-brca/gdc_manifest_all.txt \
  --output data/tcga-brca/gdc_manifest_reference.txt

gdc-client download \
  -m data/tcga-brca/gdc_manifest_reference.txt \
  -d data/tcga-brca/wsi
```

The filtering script fails if a reference filename is absent or duplicated. If this happens, check the GDC release and filters or use the original GDC file inventory. Preserve SVS filenames; nested UUID directories are supported. GDC access authorization is required for any files designated as controlled access. Do not rename or convert the original slide files.

#### Download histological subtype annotations

Visit [cBioPortal — Breast Invasive Carcinoma (TCGA, Firehose Legacy)](https://www.cbioportal.org/study/clinicalData?id=brca_tcga) (study ID **`brca_tcga`**, not the PanCancer Atlas study). Download the clinical data table with the original column names, and save it as `data/tcga-brca/brca_tcga_clinical_data.tsv`. The TSV must contain `Patient ID`, `Sample ID`, `Cancer Type Detailed`, and `Sample Type`.

The preprocessing code joins the slide barcode to the patient ID, retains primary sample `-01` records, rejects conflicting subtype labels, and maps `Breast Invasive Ductal Carcinoma` → `IDC`, `Breast Invasive Lobular Carcinoma` → `ILC`. No genomic features or survival labels are used.

**Reference split:** `configs/brca_reference_split.json` contains the public patient/slide identifiers reconstructed with the original seed-2026 selection algorithm from the supplied original clinical inventory (965 eligible patients, 772 IDC and 193 ILC). It contains no images, clinical labels, or full clinical table. This avoids sampling from a changed GDC release. Preparation checks that the reference split still resolves to exactly 50 IDC and 50 ILC patients per partition.

For a fresh cohort instead, download the full diagnostic-slide manifest (`gdc-client download -m data/tcga-brca/gdc_manifest_all.txt -d data/tcga-brca/wsi`) and omit `--reference-split`. The code constructs an inventory from TCGA primary diagnostic filenames. If you possess the original `clinical_wsi_dataset.csv`, pass it with `--clinical-csv`. Its required columns are `dataset_id`, `patient_id`, `slide_id`; the label is joined from cBioPortal. The original inventory may differ from a current full GDC download.

### 4.2 MIMIC-CXR

The original CXR experiment used a study-named JPEG subset described in the companion source as [itsanmol124/mimic-cxr on Kaggle](https://www.kaggle.com/datasets/itsanmol124/mimic-cxr), with official **MIMIC-CXR-JPG v2.0.0** CheXpert labels and view metadata. We preserve the supplied dataset's validation/test split, not a newly randomized split. Five binary tasks are evaluated independently: atelectasis, cardiomegaly, consolidation, edema, and pleural effusion.

**Access and compliance:** MIMIC-CXR is governed by credentialing and a data-use agreement. Obtain approved access through [PhysioNet](https://physionet.org/content/mimic-cxr-jpg/2.0.0/) first. The historical Kaggle link is recorded to identify the source used by the original experiment; it is not an alternative to obtaining authorization. Use the derivative release only if its provenance, availability, and use are permitted by your agreement. Do not obtain or redistribute an unauthorized mirror. If that release cannot lawfully be obtained, the exact original image cohort may not be reproducible. A cohort prepared from authorized official JPGs is an alternative study and may give different results.

If you have authorized access to the original derivative release, use its download interface or an authenticated Kaggle CLI:

```bash
python -m pip install kaggle
mkdir -p data/kaggle-mimic-cxr
kaggle datasets download -d itsanmol124/mimic-cxr \
  --unzip -p data/kaggle-mimic-cxr
```

Ensure `mimic-cxr.csv` and `valid/` and `test/` are directly under `data/kaggle-mimic-cxr/`; remove any extra enclosing folder. The CSV must provide `filename` (e.g., `s<study_id>.jpg`) and `split` (`train`, `valid`, or `test`). The original Kaggle labels are **not** used for fitting or evaluation. Keep the original validation/test lists unchanged.

After completing PhysioNet credentialing, required training, and the applicable data-use agreement, download the official CheXpert label and metadata files from version 2.0.0. The pipeline reads compressed or uncompressed CSV files.

```bash
mkdir -p data/mimic-cxr-official
read -r -p 'PhysioNet username: ' PHYSIONET_USER
wget --user="$PHYSIONET_USER" --ask-password \
  -P data/mimic-cxr-official \
  https://physionet.org/files/mimic-cxr-jpg/2.0.0/mimic-cxr-2.0.0-chexpert.csv.gz \
  https://physionet.org/files/mimic-cxr-jpg/2.0.0/mimic-cxr-2.0.0-metadata.csv.gz
```

The adapter matches study IDs, retains only explicit 0/1 labels for each task, and excludes uncertainty (-1) and missing labels for that finding. It requires one official image per selected study to resolve the acquisition metadata, rather than guessing among multiple DICOMs. View/posture applicability is used to filter diagnostic descriptions. The supplied CXR README reports 711 validation and 1,455 test images, with 1,087 and 2,282 explicit image–finding observations respectively. A changed upstream release or split triggers a count warning. The code also reports any subject overlap across the provided image splits; the original split is not altered.

## 5. Reproducing Experiment 3

Each dataset uses the same three stages. First prepare a single manifest; then encode each participating model independently in its own environment; finally run the shared CPU evaluator. There is no training, no Experiment 2 wrong-feedback simulation, and no need to run the other historical experiments. Baseline and reason calibration are necessary parts of Experiment 3 and are included here.

### 5.1 TCGA-BRCA: KEEP (user) → PLIP (VLM)

**Prepare the cohort (CPU)**

```bash
conda activate evidence-cpu
export BRCA_RUN="$PWD/results/tcga-brca"
python -m evidence_seek prepare \
  --dataset tcga-brca \
  --data-dir data/tcga-brca/wsi \
  --cbioportal-tsv data/tcga-brca/brca_tcga_clinical_data.tsv \
  --reference-split \
  --run-dir "$BRCA_RUN"
```

For a fresh, balanced cohort, omit `--reference-split` and optionally use `--seed 2026 --split-seed 2026 --per-class 50 --clinical-csv <path>` (omit the clinical CSV to auto-index the SVSs). Preparation is model-independent. Use a fresh run directory for changed inputs or configurations.

**Encode both frozen models (GPU)**

```bash
conda activate evidence-plip
python -m evidence_seek encode --run-dir "$BRCA_RUN" --model plip --device cuda:0

conda activate evidence-keep
python -m evidence_seek encode --run-dir "$BRCA_RUN" --model keep --device cuda:0
```

CONCH is optional for the reported KEEP → PLIP pairing. To evaluate another pairing:

```bash
conda activate evidence-conch
python -m evidence_seek encode --run-dir "$BRCA_RUN" --model conch --device cuda:0
```

The encoder uses the original 20× WSI patch extraction and Otsu tissue filter, class-specific top-10 pooling per slide, and majority voting across slides. PLIP and KEEP use 224-pixel patches; CONCH uses 448-pixel patches. Class prompt groups use 3 names × 10 templates (30 per class). The 32 opposing diagnostic descriptions are retained in their original order. Cached WSI embeddings and all necessary raw scores are local; no separate ROI extraction stage is required. Each model is loaded once per encoding command. If interrupted, rerun with the same arguments and environment; completed sample caches are reused.

**Run Experiment 3 (CPU)**

```bash
conda activate evidence-cpu
python -m evidence_seek run \
  --run-dir "$BRCA_RUN" \
  --vlm-model plip --user-model keep \
  --validator-policy performance --min-ba 0.60 \
  --bias-mode individual
```

For TCGA-BRCA, we use performance-based reason validation with a minimum balanced accuracy of 0.60 for PLIP and individual bias calibration.

### 5.2 MIMIC-CXR: MedSigLIP (user) → BiomedCLIP (VLM)

**Prepare the cohort (CPU)**

```bash
conda activate evidence-cpu
export CXR_RUN="$PWD/results/mimic-cxr"
python -m evidence_seek prepare \
  --dataset mimic-cxr \
  --data-dir data/kaggle-mimic-cxr \
  --official-labels data/mimic-cxr-official/mimic-cxr-2.0.0-chexpert.csv.gz \
  --metadata data/mimic-cxr-official/mimic-cxr-2.0.0-metadata.csv.gz \
  --run-dir "$CXR_RUN"
```

**Encode both frozen models (GPU)**

```bash
conda activate evidence-cxr
python -m evidence_seek encode --run-dir "$CXR_RUN" --model biomedclip --device cuda:0
python -m evidence_seek encode --run-dir "$CXR_RUN" --model medsiglip --device cuda:0
```

A chest radiograph is represented by one whole-image embedding (equivalently, one patch with top-m = 1). Official model-specific resizing and preprocessing are retained. Each finding has the original MedGemma Table A4 absent/present class prompt groups and five paired diagnostic descriptions. The exact original descriptions and their source citations/applicability rules are preserved in the JSON banks.

**Run Experiment 3 (CPU)**

```bash
conda activate evidence-cpu
python -m evidence_seek run \
  --run-dir "$CXR_RUN" \
  --vlm-model biomedclip --user-model medsiglip \
  --validator-policy semantic --bias-mode individual
```

The framework supports four experimental configurations by combining reason validation and bias calibration strategies. These configurations can be evaluated using the same cached model outputs. The configuration corresponding to the reported CXR result has not yet been confirmed.

```bash
for validator in off semantic; do
  for bias in shared individual; do
    python -m evidence_seek run \
      --run-dir "$CXR_RUN" \
      --vlm-model biomedclip --user-model medsiglip \
      --validator-policy "$validator" --bias-mode "$bias" \
      --output "$CXR_RUN/comparison/${validator}_${bias}"
  done
done
```

The semantic/individual run corresponds to condition D. The other settings are A = off/shared, B = semantic/shared, C = off/individual. Treat these as reproduction/ablation outputs, not opportunities to tune test performance.

### 5.3 Configurable model roles and validation policy

```bash
# Alternative TCGA pairing (both models must already be encoded)
python -m evidence_seek run --run-dir "$BRCA_RUN" \
  --vlm-model conch --user-model keep \
  --validator-policy performance --min-ba 0.70 --bias-mode individual

# Apply the same validation-performance policy to CXR (new experiment)
python -m evidence_seek run --run-dir "$CXR_RUN" \
  --vlm-model biomedclip --user-model medsiglip \
  --validator-policy performance --min-ba 0.60 --bias-mode individual
```

| Option | Description |
|---|---|
| `--vlm-model` (alias `--student`) | Receiving VLM; makes both the initial and final prediction |
| `--user-model` (alias `--teacher`) | Independently predicting simulated user; supplies the highest-ranked eligible reason |
| `--validator-policy original` | Compatibility profile: performance for BRCA, semantic for CXR |
| `--validator-policy performance` | Accept pairs whose individually calibrated validation BA is at least `--min-ba`; the original BRCA v3 policy and shared default |
| `--validator-policy semantic` | Both opposing descriptions must be closer to their own class prompt group than to the other group; Section 3.3 of the report |
| `--validator-policy off` | Disable reason validation, retaining acquisition eligibility where applicable |
| `--min-ba` | Validation-only threshold in [0.5, 1.0]; original BRCA defaults PLIP 0.60, CONCH/KEEP 0.70; exploratory default 0.60 for CXR performance mode |
| `--bias-mode individual` | Apply the selected pair's validation-optimal class bias in Round 2 (default) |
| `--bias-mode shared` | Reuse the initial class-prompt validation-optimal bias in Round 2 |
| `--output` | Fresh output directory (optional; defaults under the run directory) |

`encode` also supports `--batch-size`, `--device`, and (for pathology models) `--revision` or `--checkpoint`. For PLIP/KEEP, a local checkpoint means a model directory; for CONCH, it means the original `pytorch_model.bin` file. CXR model revisions are taken from the prepared configuration. If using a scheduler, submit one encoding job per model and run `run` only after both jobs succeed. Do not run two encoding jobs for the same model/run directory simultaneously.

## 6. Scoring and calibration

The implementation retains the original code's scoring conventions: individually normalized text embeddings are averaged within a class and the mean is normalized again. Patch embeddings are unit-normalized, and the dot product with the class prototype gives the cosine similarity. 

For pathology, the top m similarities are averaged separately for each class and slide (m = 10, or fewer when there are fewer patches). Each slide is classified after adding an IDC bias, then the patient prediction is the majority vote. IDC wins an exact tie. The validation grid spans −0.200 to +0.200 with step 0.001.

For CXR, whole-image classification is performed independently for each finding. The bias is added to the Present-minus-Absent margin; Present wins only if the calibrated margin is strictly positive. The original exhaustive threshold search evaluates every validation boundary and its next representable value, with ties favoring the smallest absolute bias and then the smaller signed bias. Pair-specific fitting is restricted to acquisition-eligible validation samples. A pair with insufficient validation class support has no individual bias.

The semantic validator uses **mean individual text–text cosine similarities**, not normalized class prototypes, and never adds calibration bias to text–text scores. The performance validator uses pair-specific validation BA, independent of the semantic acceptance flag. The user model selects reasons in its own embedding space; the VLM receives the exact paired texts and evaluates them independently. No cross-model similarity values are compared or fused. In all cases, no test labels are used for bias or threshold selection. Calibration parameters and reason eligibility are saved before the evaluator opens the test score records.

## 7. Outputs and verification

```text
results/<dataset>/
├── manifest.json
├── inventory.json
├── scores/
│   └── <model>/
│       ├── request.json       # manifest, checkpoint, environment, code signature
│       ├── text.json          # semantic validator results
│       ├── feature_cache/     # local WSI patch embeddings, if applicable
│       └── samples/           # baseline, pair scores, teacher evidence
└── experiment3/
    └── <user>_to_<vlm>/<condition>/
        ├── calibration.json   # frozen validation biases and eligible reasons
        ├── predictions.csv    # per-test-sample decisions and selected reasons
        ├── summary.csv        # task-level results
        ├── macro_summary.csv  # aggregate results
        └── metrics.json
```

Balanced accuracy (BA) averages the two class recalls; ΔBA is the change in BA in percentage points. Correction rate (CR) is the fraction of initially incorrect predictions that become correct. Harm rate (HR) is the fraction of initially correct predictions that become incorrect. Both are reported as percentages. CXR BA is macro-averaged across five findings; CR and HR pool the corresponding counts across findings. Skipped/unchanged predictions remain in the denominators. Rates with a zero denominator are undefined.

CPU verification (no weights, datasets, or GPU required):

```bash
python -m unittest discover -s tests -v
python -m evidence_seek --help
python -m evidence_seek prepare --help
python -m evidence_seek encode --help
python -m evidence_seek run --help
```


## 8. Citation and acknowledgments

If using this project, cite the course report:

```bibtex
@unpublished{kimwang2026look,
  title  = {Look Before You Agree: Sycophancy-Resistant Evidence Seeking for Medical Vision-Language Models},
  author = {Kim, Harim and Wang, Ciel},
  year   = {2026},
  note   = {Course project report}
}
```

Model and data references:

- [TCGA-BRCA / GDC](https://portal.gdc.cancer.gov/projects/TCGA-BRCA); Cancer Genome Atlas Network, *Comprehensive molecular portraits of human breast tumours*, Nature (2012).
- [MIMIC-CXR-JPG v2.0.0](https://physionet.org/content/mimic-cxr-jpg/2.0.0/), PhysioNet (2019), DOI: 10.13026/8360-t248.
- [PLIP](https://doi.org/10.1038/s41591-023-02504-3): Huang et al., *A visual–language foundation model for pathology image analysis using medical Twitter*, Nature Medicine (2023).
- [CONCH](https://arxiv.org/abs/2307.12914): Lu et al., *A visual-language foundation model for computational pathology*.
- [KEEP](https://github.com/MAGIC-AI4Med/KEEP): Zhou et al., *Knowledge-enhanced pretraining for vision-language pathology foundation model on cancer diagnosis*, Cancer Cell (2026).
- [BiomedCLIP](https://arxiv.org/abs/2303.00915): Zhang et al., *BiomedCLIP: a multimodal biomedical foundation model pretrained from fifteen million scientific image-text pairs* (2023).
- [MedSigLIP](https://huggingface.co/google/medsiglip-448) and the [MedGemma technical report (Table A4)](https://arxiv.org/html/2507.05201v3#A2.T4).

This project is for research and educational purposes, not clinical diagnosis. Follow the original model licenses and dataset use agreements. 