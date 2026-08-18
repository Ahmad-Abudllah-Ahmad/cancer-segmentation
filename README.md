# Cancer Segmentation & Virtual Multiplex Immunofluorescence Platform

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?style=for-the-badge&logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688.svg?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg?style=for-the-badge&logo=pytorch)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-Apache--2.0-green.svg?style=for-the-badge)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-macOS%20%7C%20Linux%20%7C%20Windows-lightgrey.svg?style=for-the-badge)]()

---

## Executive Overview

The **Cancer Segmentation & Virtual Multiplex Immunofluorescence (mIF) Platform** is an enterprise-grade computational pathology and deep learning intelligence framework designed to translate routine, low-cost **Hematoxylin and Eosin (H&E)** stained whole-slide pathology images directly into high-dimensional, **23-channel multiplexed immunofluorescence biomarker profiles**.

By bridging standard clinical histology with spatial single-cell proteomic characterization, this system unlocks unprecedented spatial immune profiling, tumor microenvironment (TME) dissection, and quantitative immune checkpoint scoring at routine clinical scale without requiring destructive, expensive multi-cycle antibody assays.

---

## Architectural & Algorithmic Diagrams

```mermaid
graph TD
    A[Routine Patient Biopsy] --> B[Standard H&E Slide Preparation]
    B --> C[High-Throughput Digital Slide Scanning]
    C --> D[Whole Slide Image WSI 20x/40x]
    D --> E[Cancer Segmentation Deep Learning Engine]
    E --> F[Virtual 23-Channel mIF Spatial Profiles]
    F --> G[Tumor Microenvironment TME Characterization]
    F --> H[Quantitative Immune Infiltration & Checkpoint Scoring]
    G --> I[Computational Oncology Clinical Decision Support]
    H --> I
```

---

### 1. End-to-End System Pipeline

```mermaid
flowchart LR
    subgraph INPUT ["1. Ingestion & Preprocessing"]
        A1[H&E Tissue Patch] --> A2[Color Normalization & QC]
        A2 --> A3[Adaptive Window Tiling]
    end

    subgraph INFERENCE ["2. Deep Neural Translation"]
        A3 --> B1[Multiscale Feature Encoder]
        B1 --> B2[Latent Spatial Representation]
        B2 --> B3[23-Channel Dense Decoder]
    end

    subgraph POST ["3. Biomarker Profiling"]
        B3 --> C1[Continuous Expression Maps]
        C1 --> C2[Dynamic Positivity Thresholding]
        C2 --> C3[23 Discrete Phenotypic Masks]
    end

    subgraph ANALYTICS ["4. Quantitative Oncology Engine"]
        C3 --> D1[Tumor Proliferation Ki67/CK]
        C3 --> D2[CD8+/CD4+ Infiltration Ratio]
        C3 --> D3[Immune Checkpoint PD-1/PD-L1]
        C3 --> D4[Apoptosis/Mitosis Ratio]
    end
```

---

### 2. Whole Slide Imaging (WSI) Preprocessing & Tiling Workflow

```mermaid
flowchart TD
    WSI[Gigapixel Whole Slide Image] --> QC{Tissue QC Check}
    QC -- Artifacts / Pen Marks --> DROP[Filter Out Background Artifacts]
    QC -- Valid Tissue Area --> SEG[Otsu Foreground Masking]
    SEG --> GRID[Grid Decomposition: 512x512 with 50% Overlap]
    GRID --> STAIN[Macenko H&E Optical Density Normalization]
    STAIN --> TENSOR[Batch Tensor Construction: B x 3 x 512 x 512]
    TENSOR --> ENGINE[Inference Pipeline]
```

---

### 3. Deep Feature Extraction & Dense Representation Encoder

```mermaid
flowchart TD
    subgraph ENCODER ["Hierarchical Spatial Feature Extraction"]
        IN[Normalized H&E Patch 512x512x3] --> STEM[Convolutional Stem & Patch Embedding]
        STEM --> S1[Stage 1: Local Cellular Textures - Res 256x256]
        S1 --> S2[Stage 2: Nuclear Morphology - Res 128x128]
        S2 --> S3[Stage 3: Glandular & Stroma Architecture - Res 64x64]
        S3 --> S4[Stage 4: Global Tissue Context & Topology - Res 32x32]
    end

    S4 --> BOTTLENECK[Multi-Head Spatial Self-Attention Bottleneck]
    BOTTLENECK --> LATENT[Context-Aware Latent Feature Representation]
```

---

### 4. Multi-Resolution Feature Pyramid & Channel Expansion Decoder

```mermaid
flowchart TD
    LATENT[Bottleneck Latent Vector] --> D4[Decoder Level 4: Upsample 32 to 64]
    S3[Stage 3 Skip Connection] -.-> D4
    D4 --> D3[Decoder Level 3: Upsample 64 to 128]
    S2[Stage 2 Skip Connection] -.-> D3
    D3 --> D2[Decoder Level 2: Upsample 128 to 256]
    S1[Stage 1 Skip Connection] -.-> D2
    D2 --> D1[Decoder Level 1: Upsample 256 to 512]
    D1 --> HEAD[1x1 Conv Biomarker Projection Head]
    HEAD --> OUT[23-Channel Proteomic Activation Tensor: 512x512x23]
```

---

### 5. 23-Biomarker Categorical & Phenotypic Hierarchy

```mermaid
graph TD
    MIF[23 Virtual mIF Biomarkers] --> TCELLS[T-Lymphocytes]
    MIF --> MYELOID[Myeloid Lineage]
    MIF --> BCELLS[B-Lymphocytes]
    MIF --> TUMOR[Tumor & Dynamics]
    MIF --> STROMA[Stroma & Endothelium]
    MIF --> CHECKPOINTS[Immune Checkpoints]

    TCELLS --> CD3[CD3: Total T-Cells]
    TCELLS --> CD4[CD4: Helper T-Cells]
    TCELLS --> CD8[CD8: Cytotoxic T-Cells]
    TCELLS --> TBET[T-bet: Th1 Factor]
    TCELLS --> FOXP3[FoxP3: Regulatory T-Cells]

    MYELOID --> CD14[CD14: Monocytes & Macrophages]
    MYELOID --> CD68[CD68: TAMs]
    MYELOID --> CD16[CD16: NK & Fc-Gamma]
    MYELOID --> CD11c[CD11c: Dendritic Cells]

    BCELLS --> CD20[CD20: B-Cells]
    BCELLS --> CD138[CD138: Plasma Cells]

    TUMOR --> CK[CK: Cytokeratin Epithelium]
    TUMOR --> KI67[Ki67: Proliferation]
    TUMOR --> CASP3[Caspase-3: Apoptosis]
    TUMOR --> PHH3[PHH3: Mitosis]

    STROMA --> SMA[Actin-D / SMA: Smooth Muscle]
    STROMA --> CD34[CD34: Vascular Endothelium]
    STROMA --> TRYPTASE[Tryptase: Mast Cells]

    CHECKPOINTS --> PD1[PD-1: Exhausted T-Cells]
    CHECKPOINTS --> PDL1[PD-L1: Checkpoint Ligand]
```

---

### 6. Spatial Tumor-Immune Interaction Analysis

```mermaid
flowchart TD
    CK_MASK[CK+ Tumor Epithelial Region] --> DIST[Euclidean Spatial Distance Mapping]
    CD8_MASK[CD8+ Cytotoxic T-Cell Coordinates] --> OVERLAY[Spatial Co-Localization Engine]
    DIST & OVERLAY --> INTERFACE[Tumor Margin & Invasive Front Demarcation]
    INTERFACE --> TME1[Intra-Tumoral Infiltration Index]
    INTERFACE --> TME2[Stroma-Excluded Immune Pattern]
    INTERFACE --> TME3[Immune Desert Topology Classification]
```

---

### 7. Positivity Quantification & Dynamic Calibration Engine

```mermaid
flowchart LR
    RAW_CH[Raw Continuous Channel Prediction] --> NORM[Sigmoidal Range Normalization 0.0 - 1.0]
    NORM --> SLIDER[Adaptive User Threshold Slider: τ]
    SLIDER --> BINARY{Intensity >= τ}
    BINARY -- Yes --> POS[Positive Pixel Mask: Expression Active]
    BINARY -- No --> NEG[Negative Pixel Mask: Expression Suppressed]
    POS --> AREA[Compute Positive Tissue Area %]
    AREA --> STATS[Channel Positivity Index & Mean Intensity]
```

---

### 8. Deep Learning Model Training & Multi-Task Objective Loss

```mermaid
flowchart TD
    HE_IN[Input H&E Patch: 3 Channels] --> MODEL[Cancer Segmentation Neural Network]
    MODEL --> PRED[Predicted 23-Channel Virtual mIF Profile]
    GT_IN[Real Ground-Truth COMET mIF 23-Channels] --> LOSS_ENG

    PRED --> LOSS_ENG[Multi-Objective Loss Computation]
    LOSS_ENG --> L1[Pixel-Level L1 Loss: Direct Intensity Calibration]
    LOSS_ENG --> DICE[Soft Generalized Dice Loss: Boundary Segmentation]
    LOSS_ENG --> STRUCT[Structural SSIM Loss: Fine Spatial Textures]
    LOSS_ENG --> COS[Feature Cosine Similarity: Spatial Channel Correlation]

    L1 & DICE & STRUCT & COS --> TOTAL_LOSS[Total Weighted Loss Optimization]
    TOTAL_LOSS --> BACKWARD[Backpropagation & AdamW Optimization]
```

---

### 9. Sliding Window Inference & Seamless Overlap Stitching

```mermaid
flowchart TD
    LARGE_IMG[Large-Scale Biopsy Slide Patch] --> TILE[Sliding Window Tiling: 128 / 256 / 512 px]
    TILE --> BATCH[GPU Batched Inference Queue]
    BATCH --> INFER[Deep Model Prediction]
    INFER --> GAUSS[2D Gaussian Distance Weighting Kernel]
    GAUSS --> BLEND[Weighted Overlap Linear Blending]
    BLEND --> SEAMLESS[Seamless High-Resolution 23-Channel Whole Patch Profile]
```

---

### 10. Quantitative Biomarker Analytics Pipeline

```mermaid
flowchart LR
    subgraph CHANNELS ["Predicted Target Channels"]
        C_KI67[Ki67+] & C_CK[CK+] --> CALC1[Tumor Proliferation Index = Ki67 / CK]
        C_CD8[CD8+] & C_CD4[CD4+] --> CALC2[T-Cell Ratio = CD8 / CD4]
        C_PD1[PD-1] & C_PDL1[PD-L1] --> CALC3[Immune Checkpoint Index = Avg PD-1, PD-L1]
        C_CASP[Caspase-3] & C_PHH3[PHH3] --> CALC4[Apoptosis / Mitosis Index = Casp3 / PHH3]
    end

    CALC1 & CALC2 & CALC3 & CALC4 --> DASHBOARD[Live Dashboard Analytics Metrics]
```

---

### 11. Interactive Studio Platform Architecture (UI/UX)

```mermaid
graph TD
    subgraph CLIENT ["Client Single-Page Studio Application (Vanilla HTML5 / CSS3 / ES6)"]
        NAV[Top Navigation Bar: Publication Header]
        
        subgraph LEFT ["Left Sidebar (280px)"]
            P1[Sample Paired Dataset Explorer]
            P2[Vertical Scrollable Patch Cards]
            P3[In-Card Interactive Sliders: τ Threshold & Tiling Size]
            P4[Generate Virtual mIF Profiles Button]
        end

        subgraph CENTER ["Center Main Workspace (Flex: 1)"]
            M1[Tumor Analytics Summary Index Cards]
            M2[Input H&E Slide Preview: Interactive Zoom & Pan]
            M3[Multiplexed Virtual mIF Composite Preview]
            M4[On-Screen Navigation Controls: Zoom In, Zoom Out, Fit]
        end

        subgraph RIGHT ["Right Sidebar (400px)"]
            R1[Biomarker Channels Header & Counter]
            R2[Category Filter Chips: T-Cells, Myeloid, Tumor, Checkpoints]
            R3[Scrollable 23 Biomarker Channel Cards]
            R4[Single-Click High-Resolution Modal Zoom]
        end
    end

    LEFT & CENTER & RIGHT --> API_LAYER[Asynchronous RESTful API Engine]
```

---

### 12. Deployment & Runtime Lifecycle

```mermaid
flowchart TD
    DEV[Source Repository] --> ENV{Deployment Environment}
    
    ENV -- Local Workstation --> RUN_LOCAL[Local Virtualenv: Python 3.10+ / MPS / CUDA]
    RUN_LOCAL --> FASTAPI_LOCAL[FastAPI Local Server: http://127.0.0.1:7860]

    ENV -- Serverless Cloud / Vercel --> VERCEL_BUILD[Vercel Serverless Python Engine]
    VERCEL_BUILD --> VERCEL_ENTRY[api/index.py ASGI Bridge]
    VERCEL_ENTRY --> VERCEL_EDGE[Edge-Distributed Zero-Config Web App]

    ENV -- Containerized Enterprise Cloud --> DOCKER[Docker Container Image]
    DOCKER --> CLOUD_RUN[Google Cloud Run / AWS ECS / GPU Clusters]
```

---

### 13. Clinical Workflow Integration & Oncology Decision Support

```mermaid
flowchart TD
    PATIENT[Patient Presents with Suspected Malignancy] --> BIOPSY[Tissue Biopsy & Core Needle Sampling]
    BIOPSY --> HISTO[Standard H&E Histopathology Staining]
    HISTO --> DIGITAL[Digital Slide Scanner]
    DIGITAL --> AI_PLATFORM[Cancer Segmentation Virtual mIF AI Engine]
    
    AI_PLATFORM --> REPORT[Comprehensive Computational Pathology Profile]
    REPORT --> METRIC1[Immunophenotypic Infiltration Score]
    REPORT --> METRIC2[Immune Checkpoint Response Likelihood]
    REPORT --> METRIC3[Tumor Proliferative Aggressiveness Index]
    
    METRIC1 & METRIC2 & METRIC3 --> TUMOR_BOARD[Multidisciplinary Molecular Tumor Board]
    TUMOR_BOARD --> THERAPY[Targeted Immunotherapy & Chemotherapy Protocol Selection]
```

---

## 23 Biomarker Target Specifications

| Channel | Marker Name | Molecular Target | Clinical Relevance & Cell Type |
| :---: | :---: | :---: | :---: |
| **0** | **DAPI** | 4',6-diamidino-2-phenylindole | Nuclear DNA counterstain for cell segmentation |
| **1** | **TRITC** | Autofluorescence Channel | Optical background and tissue autofluorescence subtraction |
| **2** | **Cy5** | Far-Red Autofluorescence | Non-specific baseline spectral calibration |
| **3** | **PD-1** | Programmed Cell Death Protein 1 | Exhausted T-cell immune checkpoint marker |
| **4** | **CD14** | Monocyte Differentiation Antigen | Monocytes, macrophages, and inflammatory infiltrate |
| **5** | **CD4** | T-Cell Surface Glycoprotein CD4 | Helper T-lymphocytes (Th1, Th2, Th17) |
| **6** | **T-bet** | T-box Transcription Factor TBX21 | Th1 lineage transcription factor & cell-mediated immunity |
| **7** | **CD34** | Hematopoietic Progenitor Antigen | Microvascular endothelium & tumor angiogenesis |
| **8** | **CD68** | Macrosialin Glycoprotein | Tumor-associated macrophages (TAMs) & phagocytes |
| **9** | **CD16** | Fc Gamma Receptor III | Natural Killer (NK) cells, neutrophils, and monocytes |
| **10** | **CD11c** | Integrin Alpha X | Dendritic cells and antigen-presenting cells |
| **11** | **CD138** | Syndecan-1 Proteoglycan | Plasma cells, multiple myeloma cells, epithelial integrity |
| **12** | **CD20** | B-Lymphocyte Antigen CD20 | Mature B-cells and tertiary lymphoid structures |
| **13** | **CD3** | T-Cell Co-Receptor Complex | Pan-T lymphocyte lineage identification |
| **14** | **CD8** | T-Cell Coreceptor Alpha Chain | Cytotoxic killer T-lymphocytes |
| **15** | **PD-L1** | Programmed Death-Ligand 1 | Immunosuppressive tumor & myeloid checkpoint ligand |
| **16** | **CK** | Pan-Cytokeratin | Epithelial tumor cells and carcinoma boundaries |
| **17** | **Ki67** | Cellular Marker for Proliferation | Actively proliferating tumor and immune nuclei |
| **18** | **Tryptase** | Mast Cell Tryptase | Granulocytic mast cells and microenvironmental remodeling |
| **19** | **Actin-D / SMA** | Smooth Muscle Alpha-Actin | Cancer-associated fibroblasts (CAFs) and vascular stroma |
| **20** | **Caspase3-D** | Cleaved Caspase-3 | Executioner caspase for programmed apoptotic cell death |
| **21** | **FoxP3** | Forkhead Box P3 | Immunosuppressive Regulatory T-cells (Tregs) |
| **22** | **PHH3-B** | Phospho-Histone H3 | Specific marker for cells in active mitotic M-phase |

---

## Installation & Setup

### Prerequisites
- Python 3.10 or higher
- Git
- Modern web browser (Chrome, Safari, Firefox, Edge)

### 1. Clone Repository
```bash
git clone https://github.com/Ahmad-Abudllah-Ahmad/cancer-segmentation.git
cd cancer-segmentation
```

### 2. Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Launch Local Studio Server
```bash
python custom_ui_server.py
```
Open your browser and navigate to:
```
http://127.0.0.1:7860
```

---

## Deployment Instructions

### Deploy to Vercel
This repository is pre-configured with `vercel.json` and `api/index.py` for immediate zero-config serverless deployment.

```bash
npm i -g vercel
vercel
```

---

## License

This project is distributed under the **Apache 2.0 License**. See [`LICENSE`](LICENSE) for complete terms and conditions.
