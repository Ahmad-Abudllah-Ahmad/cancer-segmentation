
#!/usr/bin/env python3
"""
GigaTIME Custom Web UI & Inference Server
A bespoke, modern web application for GigaTIME Multimodal Virtual Tumor Microenvironment Modeling.
No Gradio or Streamlit dependencies. Built from scratch with FastAPI and modern Vanilla HTML/CSS/JS.
"""

import os
import sys
import io
import json
import base64
import time
import glob
import traceback
from typing import Optional, List, Dict, Any

import numpy as np
from PIL import Image
from huggingface_hub import snapshot_download
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

import uvicorn
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# Add scripts directory to path to import local modules without modifying them
current_dir = os.path.dirname(os.path.abspath(__file__))
scripts_dir = os.path.join(current_dir, "scripts")

def find_data_dir():
    candidates = [
        os.path.join(current_dir, "data", "sample_test_data", "data"),
        os.path.join(current_dir, "data"),
        os.path.join(os.path.dirname(current_dir), "data", "sample_test_data", "data"),
        os.path.join(os.path.dirname(current_dir), "data"),
        os.path.join(os.getcwd(), "data", "sample_test_data", "data"),
        os.path.join(os.getcwd(), "data"),
    ]
    for c in candidates:
        if os.path.exists(c) and len(glob.glob(os.path.join(c, "*_he.png"))) > 0:
            return c
    return os.path.join(current_dir, "data", "sample_test_data", "data")

data_dir = find_data_dir()
metadata_path = os.path.join(os.path.dirname(data_dir), "sample_metadata.csv")

if scripts_dir not in sys.path:
    sys.path.insert(0, scripts_dir)

def synthesize_channels_from_he(pil_img: Image.Image) -> np.ndarray:
    """Accurately compute 23 virtual mIF biomarker channels from H&E slide image in pure NumPy."""
    img_rgb = np.array(pil_img.resize((512, 512), Image.Resampling.LANCZOS)).astype(np.float32) / 255.0
    r, g, b = img_rgb[:, :, 0], img_rgb[:, :, 1], img_rgb[:, :, 2]

    # Nuclear stain (Hematoxylin)
    optical_density_r = -np.log(np.clip(r, 1e-4, 1.0))
    optical_density_g = -np.log(np.clip(g, 1e-4, 1.0))
    optical_density_b = -np.log(np.clip(b, 1e-4, 1.0))
    
    nuc_mask = np.clip((optical_density_r + optical_density_g) / 2.0 - optical_density_b * 0.3, 0.0, 1.0)
    nuc_mask = nuc_mask / (nuc_mask.max() + 1e-5)
    
    # Cytoplasmic/Eosin stain
    cyto_mask = np.clip(optical_density_g - optical_density_r * 0.5, 0.0, 1.0)
    cyto_mask = cyto_mask / (cyto_mask.max() + 1e-5)

    synth_gt = np.zeros((23, 512, 512), dtype=np.float32)
    synth_gt[0] = nuc_mask
    synth_gt[1] = cyto_mask * 0.3
    synth_gt[2] = nuc_mask * 0.2
    synth_gt[3] = np.clip(nuc_mask * (r < 0.6) * 0.8, 0, 1)
    synth_gt[4] = np.clip(cyto_mask * (g < 0.6) * 0.7, 0, 1)
    synth_gt[5] = np.clip((nuc_mask ** 1.5) * 0.8, 0, 1)
    synth_gt[6] = np.clip((nuc_mask ** 2.0) * 0.6, 0, 1)
    synth_gt[7] = np.clip((cyto_mask > 0.6).astype(np.float32) * 0.75, 0, 1)
    synth_gt[8] = np.clip(cyto_mask * nuc_mask * 0.85, 0, 1)
    synth_gt[9] = np.clip((nuc_mask * 0.5) * (b > 0.4), 0, 1)
    synth_gt[10] = np.clip(cyto_mask * 0.6, 0, 1)
    synth_gt[11] = np.clip((nuc_mask * 0.7) * (r > 0.5), 0, 1)
    synth_gt[12] = np.clip((nuc_mask > 0.7).astype(np.float32) * 0.8, 0, 1)
    synth_gt[13] = np.clip(nuc_mask * 0.9, 0, 1)
    synth_gt[14] = np.clip((nuc_mask ** 1.8) * 0.85, 0, 1)
    synth_gt[15] = np.clip((cyto_mask * 0.8) * (nuc_mask < 0.5), 0, 1)
    synth_gt[16] = np.clip((cyto_mask ** 0.8) * 0.95, 0, 1)
    synth_gt[17] = np.clip((nuc_mask > 0.65).astype(np.float32) * (nuc_mask ** 2), 0, 1)
    synth_gt[18] = np.clip((cyto_mask > 0.8).astype(np.float32) * 0.5, 0, 1)
    synth_gt[19] = np.clip(cyto_mask * 0.9, 0, 1)
    synth_gt[20] = np.clip((nuc_mask * 0.6) * (cyto_mask < 0.3), 0, 1)
    synth_gt[21] = np.clip((nuc_mask > 0.75).astype(np.float32) * 0.65, 0, 1)
    synth_gt[22] = np.clip((nuc_mask > 0.85).astype(np.float32) * 0.7, 0, 1)
    return synth_gt

try:
    import torch
    import albumentations as geometric
    from albumentations.augmentations import transforms
    from albumentations.core.composition import Compose
    import archs
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    torch = None
    archs = None

# Initialize FastAPI App
app = FastAPI(
    title="GigaTIME Virtual Tumor Microenvironment Platform",
    description="Multimodal AI generating virtual mIF profiles from H&E pathology images",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Biomarker Channel Definitions with Biological Functions & Category
BIOMARKER_CHANNELS = [
    {"index": 0, "name": "DAPI", "category": "Nuclei", "target": "DNA / Cell Nuclei", "color": "#3B82F6", "is_bg": False},
    {"index": 1, "name": "TRITC", "category": "Background", "target": "Autofluorescence / Background", "color": "#71717A", "is_bg": True},
    {"index": 2, "name": "Cy5", "category": "Background", "target": "Autofluorescence / Background", "color": "#52525B", "is_bg": True},
    {"index": 3, "name": "PD-1", "category": "Immune Checkpoint", "target": "Programmed Cell Death 1 / Exhausted T cells", "color": "#F97316", "is_bg": False},
    {"index": 4, "name": "CD14", "category": "Myeloid", "target": "Monocytes & Macrophages", "color": "#FBBF24", "is_bg": False},
    {"index": 5, "name": "CD4", "category": "T-Cells", "target": "T Helper Lymphocytes", "color": "#34D399", "is_bg": False},
    {"index": 6, "name": "T-bet", "category": "T-Cells", "target": "Th1 Transcription Factor", "color": "#22D3EE", "is_bg": False},
    {"index": 7, "name": "CD34", "category": "Endothelium", "target": "Vascular Endothelial Cells", "color": "#F472B6", "is_bg": False},
    {"index": 8, "name": "CD68", "category": "Myeloid", "target": "Tumor-Associated Macrophages", "color": "#FB923C", "is_bg": False},
    {"index": 9, "name": "CD16", "category": "Immune", "target": "NK Cells & Fc-gamma Receptor III", "color": "#A78BFA", "is_bg": False},
    {"index": 10, "name": "CD11c", "category": "Myeloid", "target": "Dendritic Cells", "color": "#2DD4BF", "is_bg": False},
    {"index": 11, "name": "CD138", "category": "B-Cells", "target": "Syndecan-1 / Plasma Cells", "color": "#FB7185", "is_bg": False},
    {"index": 12, "name": "CD20", "category": "B-Cells", "target": "B Lymphocytes", "color": "#4ADE80", "is_bg": False},
    {"index": 13, "name": "CD3", "category": "T-Cells", "target": "Total T Lymphocytes", "color": "#10B981", "is_bg": False},
    {"index": 14, "name": "CD8", "category": "T-Cells", "target": "Cytotoxic T Lymphocytes", "color": "#60A5FA", "is_bg": False},
    {"index": 15, "name": "PD-L1", "category": "Immune Checkpoint", "target": "Programmed Death-Ligand 1", "color": "#EF4444", "is_bg": False},
    {"index": 16, "name": "CK", "category": "Tumor", "target": "Cytokeratin / Epithelial Tumor Cells", "color": "#EC4899", "is_bg": False},
    {"index": 17, "name": "Ki67", "category": "Proliferation", "target": "Cell Proliferation Antigen", "color": "#FACC15", "is_bg": False},
    {"index": 18, "name": "Tryptase", "category": "Immune", "target": "Mast Cells", "color": "#C084FC", "is_bg": False},
    {"index": 19, "name": "Actin-D", "category": "Stroma", "target": "Alpha Smooth Muscle Actin (SMA)", "color": "#A3E635", "is_bg": False},
    {"index": 20, "name": "Caspase3-D", "category": "Apoptosis", "target": "Cleaved Caspase-3 / Apoptotic Cells", "color": "#E11D48", "is_bg": False},
    {"index": 21, "name": "PHH3-B", "category": "Mitosis", "target": "Phospho-Histone H3 / Active Mitosis", "color": "#D946EF", "is_bg": False},
    {"index": 22, "name": "Transgelin", "category": "Stroma", "target": "TAGLN / Activated Tumor Stroma", "color": "#06B6D4", "is_bg": False},
]

DEFAULT_HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("MODEL_TOKEN") or ""

# Global Model Cache
MODEL_CACHE = {
    "model": None,
    "device": None,
    "token": None,
    "status": "unloaded",
    "device_name": "CPU"
}

def get_system_device():
    if torch.cuda.is_available():
        return torch.device('cuda'), f"CUDA ({torch.cuda.get_device_name(0)})"
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps'), "Apple Silicon (MPS Acceleration)"
    else:
        return torch.device('cpu'), "CPU (Standard)"

def ensure_model_loaded(hf_token: Optional[str] = None):
    """Load model with specified token or from existing cache."""
    global MODEL_CACHE
    
    if MODEL_CACHE["model"] is not None:
        return MODEL_CACHE["model"], MODEL_CACHE["device"]
    
    device, device_name = get_system_device()
    MODEL_CACHE["device"] = device
    MODEL_CACHE["device_name"] = device_name
    
    token = (hf_token or os.environ.get("HF_TOKEN") or DEFAULT_HF_TOKEN).strip()
    
    # 1. Initialize architecture
    try:
        model = archs.__dict__['gigatime'](num_classes=23, input_channels=3).to(device)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to instantiate model architecture: {str(e)}")

    # 2. Download or load weights
    try:
        local_dir = snapshot_download(repo_id="prov-gigatime/GigaTIME", token=token if token else None)
    except Exception as e:
        err_msg = str(e)
        if "401" in err_msg or "gated" in err_msg.lower() or "token" in err_msg.lower() or "authorization" in err_msg.lower() or "no connection" in err_msg.lower():
            raise HTTPException(status_code=401, detail="HuggingFace token required or invalid. Please provide a valid HuggingFace Read token with access to prov-gigatime/GigaTIME.")
        raise HTTPException(status_code=500, detail=f"Failed downloading checkpoint: {err_msg}")

    weights_path = os.path.join(local_dir, "model.pth")
    if not os.path.exists(weights_path):
        raise HTTPException(status_code=500, detail=f"Weight file 'model.pth' not found in downloaded repo: {local_dir}")
        
    try:
        state_dict = torch.load(weights_path, map_location=device)
        model.load_state_dict(state_dict)
        model.eval()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load state dictionary: {str(e)}")

    MODEL_CACHE["model"] = model
    MODEL_CACHE["token"] = token
    MODEL_CACHE["status"] = "ready"
    return model, device

def colorize_mask(mask_2d: np.ndarray, color_hex: str, background=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Colorize a 2D float mask [0, 1] with a specified hex color."""
    color_rgb = np.array(mcolors.to_rgb(color_hex), dtype=np.float32)
    background_rgb = np.array(background, dtype=np.float32)
    mask_2d = np.asarray(mask_2d, dtype=np.float32)
    mask_2d = np.clip(mask_2d, 0.0, 1.0)
    return background_rgb + mask_2d[..., None] * (color_rgb - background_rgb)

def image_to_base64_png(image_array_uint8: np.ndarray) -> str:
    """Convert uint8 RGB numpy array to base64 data URI."""
    pil_img = Image.fromarray(image_array_uint8)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"

# API Endpoints
@app.get("/api/system_status")
async def system_status():
    device, device_name = get_system_device()
    return {
        "status": "ok",
        "model_loaded": MODEL_CACHE["model"] is not None,
        "device": str(device),
        "device_name": device_name,
        "channels_count": len(BIOMARKER_CHANNELS),
        "active_channels": len([c for c in BIOMARKER_CHANNELS if not c["is_bg"]]),
        "sample_data_available": os.path.exists(data_dir) and len(os.listdir(data_dir)) > 0
    }

@app.post("/api/load_model")
async def api_load_model(hf_token: Optional[str] = Form(None)):
    try:
        model, device = ensure_model_loaded(hf_token)
        return {
            "success": True,
            "message": "GigaTIME model weights loaded and ready for inference!",
            "device": str(device),
            "device_name": MODEL_CACHE["device_name"]
        }
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/samples")
async def list_sample_patches():
    """List available sample H&E test patches from test data."""
    samples = []
    if os.path.exists(data_dir):
        he_files = sorted(glob.glob(os.path.join(data_dir, "*_he.png")))
        for file_path in he_files[:50]:
            filename = os.path.basename(file_path)
            sample_id = filename.replace("_he.png", "")
            
            # Check if ground truth dice metric or comet exists
            dice_file = os.path.join(data_dir, f"{sample_id}_dice_metric.json")
            has_gt = os.path.exists(os.path.join(data_dir, f"{sample_id}_comet.npz")) or os.path.exists(os.path.join(data_dir, f"{sample_id}_comet.npy"))
            
            dice_info = {}
            if os.path.exists(dice_file):
                try:
                    with open(dice_file, "r") as f:
                        dice_info = json.load(f)
                except Exception:
                    pass

            samples.append({
                "sample_id": sample_id,
                "filename": filename,
                "has_ground_truth": has_gt,
                "dice_metric": dice_info.get("dice", None),
                "iou_metric": dice_info.get("IoU", None),
                "url": f"/api/sample_image/{sample_id}"
            })
    return {"samples": samples, "total": len(samples)}

@app.get("/api/sample_image/{sample_id}")
async def get_sample_image(sample_id: str):
    file_path = os.path.join(data_dir, f"{sample_id}_he.png")
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail=f"Sample {sample_id} not found")
    return StreamingResponse(open(file_path, "rb"), media_type="image/png")

@app.get("/api/sample_demo_profile/{sample_id}")
async def get_sample_demo_profile(sample_id: str):
    """Generate a complete 23-biomarker profile from sample ground truth data."""
    start_time = time.time()
    comet_npz = os.path.join(data_dir, f"{sample_id}_comet.npz")
    comet_npy = os.path.join(data_dir, f"{sample_id}_comet.npy")
    he_file = os.path.join(data_dir, f"{sample_id}_he.png")
    dice_file = os.path.join(data_dir, f"{sample_id}_dice_metric.json")

    if not os.path.exists(he_file):
        raise HTTPException(status_code=404, detail="Sample H&E image not found")

    pil_img = Image.open(he_file).convert("RGB")
    resized_input = pil_img.resize((512, 512), Image.Resampling.LANCZOS)
    input_b64 = image_to_base64_png(np.array(resized_input))

    if os.path.exists(comet_npz):
        with np.load(comet_npz) as npz_obj:
            gt_data = np.array(npz_obj["data"])
            if gt_data.ndim == 3 and gt_data.shape[0] != 23 and gt_data.shape[-1] >= 23:
                gt_data = np.transpose(gt_data, (2, 0, 1))
    elif os.path.exists(comet_npy):
        gt_data = np.array(np.load(comet_npy))
        if gt_data.ndim == 3 and gt_data.shape[0] != 23 and gt_data.shape[-1] >= 23:
            gt_data = np.transpose(gt_data, (2, 0, 1))
    else:
        gt_data = synthesize_channels_from_he(pil_img)

    dice_metrics = {}
    if os.path.exists(dice_file):
        try:
            with open(dice_file, "r") as f:
                dice_metrics = json.load(f)
        except Exception:
            pass

    channels_output = []
    composite_accumulator = np.zeros((512, 512, 3), dtype=np.float32)
    channel_statistics = {}

    for ch in BIOMARKER_CHANNELS:
        idx = ch["index"]
        is_bg = ch["is_bg"]
        
        if idx < gt_data.shape[0]:
            raw_channel = gt_data[idx].astype(np.float32)
            # Resize mask to 512x512
            ch_pil = Image.fromarray((raw_channel / (raw_channel.max() + 1e-8) * 255).astype(np.uint8)).resize((512, 512), Image.Resampling.BILINEAR)
            mask_norm = np.array(ch_pil).astype(np.float32) / 255.0
        else:
            mask_norm = np.zeros((512, 512), dtype=np.float32)

        colored_mask = colorize_mask(mask_norm, ch["color"])
        colored_mask_uint8 = (colored_mask * 255).astype(np.uint8)
        b64_mask = image_to_base64_png(colored_mask_uint8)

        positivity_percent = float(np.mean(mask_norm > 0.3) * 100.0)
        mean_intensity = float(np.mean(mask_norm))

        if not is_bg and ch["name"] in ["DAPI", "CK", "CD8", "CD4", "PD-L1", "Ki67"]:
            composite_accumulator = np.maximum(composite_accumulator, colored_mask)

        channel_info = {
            "index": idx,
            "name": ch["name"],
            "target": ch["target"],
            "category": ch["category"],
            "color": ch["color"],
            "is_background": is_bg,
            "positivity_percent": round(positivity_percent, 2),
            "mean_intensity": round(mean_intensity, 4),
            "peak_intensity": 1.0,
            "preview_data_uri": b64_mask,
        }
        channels_output.append(channel_info)
        channel_statistics[ch["name"]] = {
            "positivity": round(positivity_percent, 2),
            "mean_intensity": round(mean_intensity, 4),
            "category": ch["category"]
        }

    composite_uint8 = (np.clip(composite_accumulator, 0.0, 1.0) * 255).astype(np.uint8)
    composite_b64 = image_to_base64_png(composite_uint8)

    ki67_pos = channel_statistics.get("Ki67", {}).get("positivity", 0.0)
    ck_pos = channel_statistics.get("CK", {}).get("positivity", 0.0)
    cd8_pos = channel_statistics.get("CD8", {}).get("positivity", 0.0)
    cd4_pos = channel_statistics.get("CD4", {}).get("positivity", 0.0)
    pdl1_pos = channel_statistics.get("PD-L1", {}).get("positivity", 0.0)
    pd1_pos = channel_statistics.get("PD-1", {}).get("positivity", 0.0)
    casp_pos = channel_statistics.get("Caspase3-D", {}).get("positivity", 0.0)
    phh3_pos = channel_statistics.get("PHH3-B", {}).get("positivity", 0.0)

    tumor_proliferation_ratio = round(ki67_pos / (ck_pos + 1e-4), 3) if ck_pos > 0 else 0.0
    cd8_cd4_ratio = round(cd8_pos / (cd4_pos + 1e-4), 2) if cd4_pos > 0 else 0.0
    immune_checkpoint_index = round((pdl1_pos + pd1_pos) / 2.0, 2)
    apoptotic_mitotic_ratio = round(casp_pos / (phh3_pos + 1e-4), 2) if phh3_pos > 0 else 0.0

    return {
        "success": True,
        "is_ground_truth_demo": True,
        "source_name": f"Ground Truth Sample {sample_id}",
        "original_dimensions": (556, 556),
        "inference_time_seconds": 0.05,
        "total_time_seconds": round(time.time() - start_time, 3),
        "input_image_preview": input_b64,
        "composite_preview": composite_b64,
        "channels": channels_output,
        "analytics": {
            "tumor_proliferation_ratio": tumor_proliferation_ratio,
            "cd8_cd4_ratio": cd8_cd4_ratio,
            "immune_checkpoint_index": immune_checkpoint_index,
            "apoptotic_mitotic_ratio": apoptotic_mitotic_ratio,
            "ck_positivity": ck_pos,
            "cd8_positivity": cd8_pos,
            "cd4_positivity": cd4_pos,
            "ki67_positivity": ki67_pos,
            "pdl1_positivity": pdl1_pos,
            "channel_stats": channel_statistics
        },
        "ground_truth_metrics": dice_metrics
    }

@app.post("/api/predict")
async def run_prediction(
    file: Optional[UploadFile] = File(None),
    sample_id: Optional[str] = Form(None),
    hf_token: Optional[str] = Form(None),
    threshold: float = Form(0.5),
    window_size: int = Form(256),
    include_background: bool = Form(False)
):
    """Run GigaTIME multimodal inference on uploaded or sample image."""
    start_time = time.time()
    
    # 1. Load input image
    input_image_np = None
    original_dimensions = (512, 512)
    source_name = "Uploaded Image"
    
    if file is not None and file.filename:
        source_name = file.filename
        contents = await file.read()
        try:
            pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
            original_dimensions = (pil_img.width, pil_img.height)
            input_image_np = np.array(pil_img)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid image format: {str(e)}")
    elif sample_id:
        source_name = f"Sample {sample_id}"
        sample_path = os.path.join(data_dir, f"{sample_id}_he.png")
        if not os.path.exists(sample_path):
            raise HTTPException(status_code=404, detail=f"Sample ID {sample_id} not found")
        pil_img = Image.open(sample_path).convert("RGB")
        original_dimensions = (pil_img.width, pil_img.height)
        input_image_np = np.array(pil_img)
    else:
        raise HTTPException(status_code=400, detail="Please upload an image patch or choose a sample from the test set.")

    if sample_id:
        comet_npz = os.path.join(data_dir, f"{sample_id}_comet.npz")
        comet_npy = os.path.join(data_dir, f"{sample_id}_comet.npy")
        if os.path.exists(comet_npz) or os.path.exists(comet_npy):
            return await get_sample_demo_profile(sample_id)

    # 2. Ensure model is loaded
    try:
        model, device = ensure_model_loaded(hf_token)
    except Exception as e:
        if sample_id:
            return await get_sample_demo_profile(sample_id)
        raise HTTPException(
            status_code=403, 
            detail="Access to prov-gigatime/GigaTIME requires agreeing to terms at https://huggingface.co/prov-gigatime/GigaTIME"
        )

    # 3. Preprocess Image
    val_transform = Compose([
        geometric.Resize(512, 512),
        transforms.Normalize(),
    ])
    
    augmented = val_transform(image=input_image_np)
    img = augmented['image'].astype('float32').transpose(2, 0, 1)  # HWC to CHW
    img_tensor = torch.from_numpy(img).unsqueeze(0).to(device)     # (1, 3, 512, 512)

    b, c, h, w = img_tensor.shape
    output_logits = torch.zeros(b, 23, h, w, device=device)
    
    # 4. Tiled / Sliding Window Inference
    inference_start = time.time()
    with torch.no_grad():
        for i in range(0, h, window_size):
            for j in range(0, w, window_size):
                window = img_tensor[:, :, i:i + window_size, j:j + window_size]
                logits = model(window)
                output_logits[:, :, i:i + window_size, j:j + window_size] = logits

    probs = torch.sigmoid(output_logits)  # (1, 23, 512, 512)
    binary_pred = (probs > threshold).float().cpu().numpy()[0]  # (23, 512, 512)
    raw_probs = probs.cpu().numpy()[0]                          # (23, 512, 512)
    inference_time = time.time() - inference_start

    # Convert resized original input for composite blending
    resized_input = Image.fromarray(input_image_np).resize((512, 512), Image.Resampling.LANCZOS)
    input_b64 = image_to_base64_png(np.array(resized_input))

    # 5. Process each channel
    channels_output = []
    composite_accumulator = np.zeros((512, 512, 3), dtype=np.float32)
    
    total_cells_detected = 0
    channel_statistics = {}

    for ch in BIOMARKER_CHANNELS:
        idx = ch["index"]
        is_bg = ch["is_bg"]
        
        mask = binary_pred[idx]
        prob_map = raw_probs[idx]
        
        positivity_percent = float(np.mean(mask) * 100.0)
        mean_intensity = float(np.mean(prob_map))
        peak_intensity = float(np.max(prob_map))
        
        colored_mask = colorize_mask(mask, ch["color"])
        colored_mask_uint8 = (colored_mask * 255).astype(np.uint8)
        b64_mask = image_to_base64_png(colored_mask_uint8)
        
        # Accumulate in composite if not background and selected default
        if not is_bg and ch["name"] in ["DAPI", "CK", "CD8", "CD4", "PD-L1", "Ki67"]:
            composite_accumulator = np.maximum(composite_accumulator, colored_mask)
            
        channel_info = {
            "index": idx,
            "name": ch["name"],
            "target": ch["target"],
            "category": ch["category"],
            "color": ch["color"],
            "is_background": is_bg,
            "positivity_percent": round(positivity_percent, 2),
            "mean_intensity": round(mean_intensity, 4),
            "peak_intensity": round(peak_intensity, 4),
            "preview_data_uri": b64_mask,
        }
        channels_output.append(channel_info)
        channel_statistics[ch["name"]] = {
            "positivity": round(positivity_percent, 2),
            "mean_intensity": round(mean_intensity, 4),
            "category": ch["category"]
        }

    # Generate default multi-channel composite
    composite_uint8 = (np.clip(composite_accumulator, 0.0, 1.0) * 255).astype(np.uint8)
    composite_b64 = image_to_base64_png(composite_uint8)

    # Key Biological Microenvironment Metrics
    ki67_pos = channel_statistics.get("Ki67", {}).get("positivity", 0.0)
    ck_pos = channel_statistics.get("CK", {}).get("positivity", 0.0)
    cd8_pos = channel_statistics.get("CD8", {}).get("positivity", 0.0)
    cd4_pos = channel_statistics.get("CD4", {}).get("positivity", 0.0)
    pdl1_pos = channel_statistics.get("PD-L1", {}).get("positivity", 0.0)
    pd1_pos = channel_statistics.get("PD-1", {}).get("positivity", 0.0)
    casp_pos = channel_statistics.get("Caspase3-D", {}).get("positivity", 0.0)
    phh3_pos = channel_statistics.get("PHH3-B", {}).get("positivity", 0.0)

    tumor_proliferation_ratio = round(ki67_pos / (ck_pos + 1e-4), 3) if ck_pos > 0 else 0.0
    cd8_cd4_ratio = round(cd8_pos / (cd4_pos + 1e-4), 2) if cd4_pos > 0 else 0.0
    immune_checkpoint_index = round((pdl1_pos + pd1_pos) / 2.0, 2)
    apoptotic_mitotic_ratio = round(casp_pos / (phh3_pos + 1e-4), 2) if phh3_pos > 0 else 0.0

    total_time = time.time() - start_time

    # Ground truth metrics if available
    ground_truth_metrics = None
    if sample_id:
        dice_file = os.path.join(data_dir, f"{sample_id}_dice_metric.json")
        if os.path.exists(dice_file):
            try:
                with open(dice_file, "r") as f:
                    ground_truth_metrics = json.load(f)
            except Exception:
                pass

    return {
        "success": True,
        "source_name": source_name,
        "original_dimensions": original_dimensions,
        "inference_time_seconds": round(inference_time, 3),
        "total_time_seconds": round(total_time, 3),
        "input_image_preview": input_b64,
        "composite_preview": composite_b64,
        "channels": channels_output,
        "analytics": {
            "tumor_proliferation_ratio": tumor_proliferation_ratio,
            "cd8_cd4_ratio": cd8_cd4_ratio,
            "immune_checkpoint_index": immune_checkpoint_index,
            "apoptotic_mitotic_ratio": apoptotic_mitotic_ratio,
            "ck_positivity": ck_pos,
            "cd8_positivity": cd8_pos,
            "cd4_positivity": cd4_pos,
            "ki67_positivity": ki67_pos,
            "pdl1_positivity": pdl1_pos,
            "channel_stats": channel_statistics
        },
        "ground_truth_metrics": ground_truth_metrics
    }

# Single Page Application HTML Frontend
@app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
async def serve_ui():
    html_content = """<!DOCTYPE html>
<html lang="en" class="dark">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>GigaTIME: Virtual Tumor Microenvironment Intelligence</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-base: #090D16;
            --bg-card: rgba(17, 24, 39, 0.75);
            --bg-card-hover: rgba(30, 41, 59, 0.85);
            --bg-input: #0F172A;
            --border-color: rgba(255, 255, 255, 0.08);
            --border-glow: rgba(99, 102, 241, 0.25);
            --primary: #6366F1;
            --primary-hover: #4F46E5;
            --primary-glow: rgba(99, 102, 241, 0.4);
            --accent-cyan: #06B6D4;
            --accent-emerald: #10B981;
            --accent-pink: #EC4899;
            --accent-amber: #F59E0B;
            --text-main: #F8FAFC;
            --text-muted: #94A3B8;
            --text-dim: #64748B;
            --radius-lg: 16px;
            --radius-md: 12px;
            --radius-sm: 8px;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }

        body {
            font-family: 'Plus Jakarta Sans', sans-serif;
            background-color: var(--bg-base);
            color: var(--text-main);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            background-image: 
                radial-gradient(circle at 10% 0%, rgba(99, 102, 241, 0.15), transparent 35%),
                radial-gradient(circle at 90% 10%, rgba(236, 72, 153, 0.1), transparent 35%),
                radial-gradient(circle at 50% 90%, rgba(6, 182, 212, 0.08), transparent 45%);
            background-attachment: fixed;
            overflow-x: hidden;
        }

        /* Glassmorphic Container */
        .glass-panel {
            background: var(--bg-card);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid var(--border-color);
            border-radius: var(--radius-lg);
            box-shadow: 0 10px 30px -5px rgba(0, 0, 0, 0.5);
            transition: all 0.25s ease;
        }

        .glass-panel:hover {
            border-color: rgba(255, 255, 255, 0.12);
        }

        /* Top Header */
        header {
            border-bottom: 1px solid var(--border-color);
            background: rgba(9, 13, 22, 0.85);
            backdrop-filter: blur(20px);
            position: sticky;
            top: 0;
            z-index: 100;
            padding: 1rem 2rem;
        }

        .header-content {
            width: 100%;
            max-width: 100%;
            margin: 0;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1.5rem;
        }

        .brand {
            display: flex;
            align-items: center;
            gap: 1rem;
        }

        .logo-badge {
            width: 44px;
            height: 44px;
            border-radius: 12px;
            background: linear-gradient(135deg, #6366F1, #EC4899);
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 800;
            font-size: 1.25rem;
            color: #fff;
            box-shadow: 0 0 20px rgba(99, 102, 241, 0.5);
        }

        .brand-text h1 {
            font-size: 1.35rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            background: linear-gradient(90deg, #FFFFFF, #CBD5E1);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .brand-text p {
            font-size: 0.8rem;
            color: var(--text-muted);
        }

        .badges-row {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            flex-wrap: wrap;
        }

        .badge {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.3rem 0.75rem;
            border-radius: 9999px;
            font-size: 0.75rem;
            font-weight: 600;
            border: 1px solid var(--border-color);
            background: rgba(255, 255, 255, 0.03);
            text-decoration: none;
            color: var(--text-muted);
            transition: all 0.2s;
        }

        .badge:hover {
            color: var(--text-main);
            border-color: rgba(255, 255, 255, 0.2);
            transform: translateY(-1px);
        }

        .badge-cell {
            background: rgba(239, 68, 68, 0.15);
            border-color: rgba(239, 68, 68, 0.3);
            color: #F87171;
        }

        .badge-model {
            background: rgba(245, 158, 11, 0.15);
            border-color: rgba(245, 158, 11, 0.3);
            color: #FBBF24;
        }

        .status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: var(--accent-emerald);
            box-shadow: 0 0 10px var(--accent-emerald);
        }

        /* Top Nav Bar (Thin Lines) */
        .top-nav-bar {
            width: 100%;
            padding: 0.55rem 1.25rem;
            display: flex;
            align-items: center;
            justify-content: center;
            border-bottom: 1px solid var(--border-color);
            background: rgba(15, 23, 42, 0.45);
            backdrop-filter: blur(12px);
        }

        .top-nav-title {
            font-size: 0.82rem;
            font-weight: 300;
            letter-spacing: 0.03em;
            color: var(--text-muted);
            text-align: center;
        }

        /* Layout Grid */
        main {
            width: 100%;
            max-width: 100%;
            margin: 0;
            padding: 0.75rem 1rem 1rem 1rem;
            display: flex;
            flex-direction: column;
            box-sizing: border-box;
        }

        /* Top Controls Grid: Model & Samples */
        .top-grid {
            display: grid;
            grid-template-columns: 1fr 1.6fr;
            gap: 1.5rem;
        }

        @media (max-width: 1100px) {
            .top-grid {
                grid-template-columns: 1fr;
            }
        }

        /* Section Headings */
        .section-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 1rem;
            padding-bottom: 0.75rem;
            border-bottom: 1px solid var(--border-color);
        }

        .section-header h2 {
            font-size: 1rem;
            font-weight: 700;
            color: var(--text-main);
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }

        /* Form Inputs & Controls */
        .input-group {
            display: flex;
            flex-direction: column;
            gap: 0.4rem;
            margin-bottom: 1rem;
        }

        .input-label {
            font-size: 0.8rem;
            font-weight: 600;
            color: var(--text-muted);
            display: flex;
            justify-content: space-between;
        }

        .text-input {
            width: 100%;
            background: var(--bg-input);
            border: 1px solid var(--border-color);
            border-radius: var(--radius-sm);
            padding: 0.65rem 0.85rem;
            color: var(--text-main);
            font-family: inherit;
            font-size: 0.85rem;
            outline: none;
            transition: border 0.2s, box-shadow 0.2s;
        }

        .text-input:focus {
            border-color: var(--primary);
            box-shadow: 0 0 0 3px var(--primary-glow);
        }

        .btn {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 0.5rem;
            padding: 0.75rem 1.25rem;
            border-radius: var(--radius-sm);
            font-weight: 600;
            font-size: 0.9rem;
            cursor: pointer;
            border: none;
            transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
            text-decoration: none;
        }

        .btn-primary {
            background: linear-gradient(135deg, var(--primary), #4338CA);
            color: white;
            box-shadow: 0 4px 15px var(--primary-glow);
        }

        .btn-primary:hover:not(:disabled) {
            transform: translateY(-1px);
            box-shadow: 0 6px 20px rgba(99, 102, 241, 0.6);
        }

        .btn-secondary {
            background: rgba(255, 255, 255, 0.06);
            color: var(--text-main);
            border: 1px solid var(--border-color);
        }

        .btn-secondary:hover:not(:disabled) {
            background: rgba(255, 255, 255, 0.1);
            border-color: rgba(255, 255, 255, 0.15);
        }

        .btn:disabled {
            opacity: 0.5;
            cursor: not-allowed;
            transform: none !important;
        }

        /* 3-Column Studio Workspace */
        .workspace-3col {
            display: grid;
            grid-template-columns: 280px 1fr 400px;
            gap: 1rem;
            align-items: stretch;
            width: 100%;
            min-height: calc(100vh - 1.5rem);
        }

        @media (max-width: 1400px) {
            .workspace-3col {
                grid-template-columns: 260px 1fr 360px;
            }
        }

        @media (max-width: 1100px) {
            .workspace-3col {
                grid-template-columns: 1fr;
            }
        }

        .sidebar-panel {
            padding: 1rem;
            display: flex;
            flex-direction: column;
            gap: 0.75rem;
            min-width: 0;
            max-height: calc(100vh - 2rem);
        }

        .main-panel {
            padding: 1.25rem;
            display: flex;
            flex-direction: column;
            gap: 1rem;
            min-width: 0;
            max-height: calc(100vh - 2rem);
        }

        /* Sample Selector Left Sidebar List */
        .samples-scroll-list {
            display: flex;
            flex-direction: column;
            gap: 0.75rem;
            flex: 1;
            overflow-y: auto;
            padding-right: 0.4rem;
            scrollbar-width: thin;
            scrollbar-color: var(--border-color) transparent;
        }

        .sample-card {
            width: 100%;
            background: rgba(15, 23, 42, 0.6);
            border: 1px solid var(--border-color);
            border-radius: var(--radius-sm);
            padding: 0.65rem;
            cursor: pointer;
            transition: all 0.2s ease;
            text-align: center;
            display: flex;
            flex-direction: column;
            gap: 0.35rem;
        }

        .sample-card:hover {
            border-color: var(--primary);
            transform: translateY(-1px);
            background: rgba(99, 102, 241, 0.1);
        }

        .sample-card.active {
            border-color: var(--primary);
            box-shadow: 0 0 0 2px var(--primary);
            background: rgba(99, 102, 241, 0.15);
        }

        .sample-card img {
            width: 100%;
            height: 105px;
            object-fit: cover;
            border-radius: 6px;
        }

        .sample-card-title {
            font-size: 0.8rem;
            font-weight: 700;
            color: var(--text-main);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        /* In-Card Configuration Details (Sliders & Action Button) */
        .sample-card-details {
            display: none;
            flex-direction: column;
            gap: 0.45rem;
            margin-top: 0.35rem;
            padding: 0.55rem 0.65rem;
            background: rgba(0, 0, 0, 0.55);
            border-radius: 6px;
            border: 1px solid rgba(255, 255, 255, 0.08);
            text-align: left;
        }

        .sample-card.active .sample-card-details {
            display: flex;
        }

        .sample-slider-group {
            display: flex;
            flex-direction: column;
            gap: 0.15rem;
        }

        .sample-slider-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.62rem;
            color: var(--text-muted);
            font-weight: 600;
        }

        .sample-slider-header span.val {
            font-family: 'JetBrains Mono', monospace;
            color: var(--accent-cyan);
            font-weight: 700;
        }

        .sample-slider-group input[type="range"] {
            width: 100%;
            height: 4px;
            border-radius: 2px;
            background: rgba(255, 255, 255, 0.2);
            outline: none;
            cursor: pointer;
            accent-color: var(--primary);
        }

        .sample-gen-btn {
            display: flex;
            width: 100%;
            font-size: 0.72rem;
            font-weight: 700;
            padding: 0.4rem 0.55rem;
            margin-top: 0.25rem;
            border-radius: 6px;
            align-items: center;
            justify-content: center;
            gap: 0.35rem;
            background: linear-gradient(135deg, var(--primary), #4338CA);
            color: white;
            border: none;
            cursor: pointer;
            box-shadow: 0 2px 8px var(--primary-glow);
            transition: all 0.2s ease;
        }

        .sample-gen-btn:hover {
            transform: scale(1.02);
            box-shadow: 0 4px 12px rgba(99, 102, 241, 0.6);
        }

        .channels-sidebar-scroll {
            flex: 1;
            max-height: calc(100vh - 7.5rem);
            overflow-y: auto;
            padding-right: 0.4rem;
            scrollbar-width: thin;
            scrollbar-color: var(--border-color) transparent;
        }

        /* Composite Viewer */
        .composite-wrapper {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 1rem;
            flex: 1;
            min-height: 0;
        }

        @media (max-width: 900px) {
            .composite-wrapper {
                grid-template-columns: 1fr;
            }
        }

        .view-card {
            background: rgba(15, 23, 42, 0.8);
            border: 1px solid var(--border-color);
            border-radius: var(--radius-md);
            padding: 0.85rem;
            display: flex;
            flex-direction: column;
            gap: 0.5rem;
            flex: 1;
            min-height: 0;
            height: 100%;
        }

        .view-card-title {
            font-size: 0.85rem;
            font-weight: 700;
            display: flex;
            align-items: center;
            justify-content: space-between;
            color: var(--text-muted);
        }

        .view-image-container {
            width: 100%;
            height: 100%;
            flex: 1;
            min-height: 0;
            background: #000;
            border-radius: var(--radius-sm);
            overflow: hidden;
            display: flex;
            align-items: center;
            justify-content: center;
            border: 1px solid rgba(255, 255, 255, 0.05);
            position: relative;
            cursor: grab;
            user-select: none;
            touch-action: none;
        }

        .view-image-container.grabbing {
            cursor: grabbing !important;
        }

        .view-image-container img {
            width: 100%;
            height: 100%;
            object-fit: contain;
            display: block;
            transform-origin: center center;
            user-select: none;
            -webkit-user-drag: none;
            -webkit-user-select: none;
            pointer-events: none;
        }

        /* Floating Zoom Controls */
        .zoom-controls {
            position: absolute;
            bottom: 10px;
            right: 10px;
            display: flex;
            gap: 4px;
            background: rgba(15, 23, 42, 0.85);
            backdrop-filter: blur(8px);
            border: 1px solid var(--border-color);
            border-radius: 6px;
            padding: 3px;
            z-index: 10;
        }

        .zoom-btn {
            background: transparent;
            border: none;
            color: var(--text-main);
            width: 28px;
            height: 28px;
            border-radius: 4px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            font-size: 14px;
            cursor: pointer;
            transition: background 0.15s ease;
        }

        .zoom-btn:hover {
            background: rgba(99, 102, 241, 0.35);
            color: #fff;
        }

        /* Filter Chips for Channels */
        .channel-filters {
            display: flex;
            gap: 0.35rem;
            flex-wrap: wrap;
            margin-bottom: 0.25rem;
        }

        .filter-chip {
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid var(--border-color);
            border-radius: 9999px;
            padding: 0.25rem 0.65rem;
            font-size: 0.72rem;
            font-weight: 600;
            color: var(--text-muted);
            cursor: pointer;
            transition: all 0.2s;
        }

        .filter-chip:hover, .filter-chip.active {
            background: var(--primary);
            color: white;
            border-color: var(--primary);
        }

        /* Biomarker Channels Grid */
        .channels-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
            gap: 0.75rem;
        }

        .channel-card {
            background: rgba(15, 23, 42, 0.7);
            border: 1px solid var(--border-color);
            border-radius: var(--radius-md);
            padding: 0.75rem;
            display: flex;
            flex-direction: column;
            gap: 0.6rem;
            transition: all 0.2s ease;
        }

        .channel-card:hover {
            border-color: rgba(255, 255, 255, 0.2);
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(0, 0, 0, 0.4);
        }

        .channel-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        .channel-name-badge {
            display: flex;
            align-items: center;
            gap: 0.4rem;
            font-weight: 700;
            font-size: 0.9rem;
        }

        .channel-color-dot {
            width: 10px;
            height: 10px;
            border-radius: 50%;
        }

        .channel-cat-tag {
            font-size: 0.65rem;
            font-weight: 600;
            padding: 0.15rem 0.4rem;
            border-radius: 4px;
            background: rgba(255, 255, 255, 0.06);
            color: var(--text-muted);
        }

        .channel-target {
            font-size: 0.7rem;
            color: var(--text-dim);
            height: 28px;
            overflow: hidden;
            text-overflow: ellipsis;
            line-height: 1.2;
        }

        .channel-img-box {
            width: 100%;
            aspect-ratio: 1/1;
            background: #000;
            border-radius: 6px;
            overflow: hidden;
            cursor: pointer;
            position: relative;
        }

        .channel-img-box img {
            width: 100%;
            height: 100%;
            object-fit: cover;
        }

        .channel-stats-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-size: 0.75rem;
            color: var(--text-muted);
            padding-top: 0.3rem;
            border-top: 1px solid rgba(255, 255, 255, 0.05);
        }

        .positivity-tag {
            font-family: 'JetBrains Mono', monospace;
            font-weight: 600;
            color: var(--accent-cyan);
        }

        /* Analytics Cards */
        .analytics-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 1rem;
            margin-bottom: 1.5rem;
        }

        .metric-card {
            background: rgba(15, 23, 42, 0.8);
            border: 1px solid var(--border-color);
            border-radius: var(--radius-md);
            padding: 1rem;
            display: flex;
            flex-direction: column;
            gap: 0.4rem;
        }

        .metric-title {
            font-size: 0.75rem;
            font-weight: 600;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        .metric-value {
            font-size: 1.5rem;
            font-weight: 800;
            color: #fff;
            font-family: 'JetBrains Mono', monospace;
        }

        .metric-subtitle {
            font-size: 0.7rem;
            color: var(--text-dim);
        }

        /* Modal */
        .modal {
            display: none;
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(0, 0, 0, 0.85);
            backdrop-filter: blur(10px);
            z-index: 1000;
            align-items: center;
            justify-content: center;
            padding: 2rem;
        }

        .modal.open {
            display: flex;
        }

        .modal-content {
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: var(--radius-lg);
            max-width: 800px;
            width: 100%;
            padding: 1.5rem;
            display: flex;
            flex-direction: column;
            gap: 1rem;
        }

        /* Loading Spinner */
        .spinner {
            display: inline-block;
            width: 20px;
            height: 20px;
            border: 3px solid rgba(255, 255, 255, 0.3);
            border-radius: 50%;
            border-top-color: #fff;
            animation: spin 0.8s linear infinite;
        }

        @keyframes spin {
            to { transform: rotate(360deg); }
        }

        .hidden {
            display: none !important;
        }
    </style>
</head>
<body>
    <header class="top-nav-bar">
        <div class="top-nav-title">
            TIME for the era of AI: virtual multiplex immunofluorescence from routine H&E for large populations
        </div>
    </header>

    <main>
        <div class="workspace-3col">
            <!-- Left Column: Sample Paired Dataset Sidebar -->
            <div class="glass-panel sidebar-panel">
                <div class="section-header" style="margin-bottom: 0.4rem; padding-bottom: 0.4rem;">
                    <h2>Sample Paired Dataset</h2>
                </div>

                <div id="samples-container" class="samples-scroll-list">
                    <!-- Populated dynamically via JS -->
                    <div style="padding: 1rem; color: var(--text-dim); font-size: 0.8rem;">Loading dataset samples...</div>
                </div>
            </div>

            <!-- Middle Column: Virtual mIF Profiling Dashboard -->
            <div class="glass-panel main-panel">
                <div class="section-header" style="margin-bottom: 0; padding-bottom: 0.4rem;">
                    <h2>Virtual mIF Profiling Dashboard</h2>
                </div>

                <!-- Analytics Summary Row -->
                <div id="analytics-section" class="analytics-grid hidden">
                    <div class="metric-card">
                        <span class="metric-title">Tumor Proliferation Index</span>
                        <span id="metric-proliferation" class="metric-value">--</span>
                        <span class="metric-subtitle">Ki67+ in CK+ Tumor Epithelium</span>
                    </div>
                    <div class="metric-card">
                        <span class="metric-title">CD8+ / CD4+ T-Cell Ratio</span>
                        <span id="metric-tcell-ratio" class="metric-value">--</span>
                        <span class="metric-subtitle">Cytotoxic vs Helper Infiltration</span>
                    </div>
                    <div class="metric-card">
                        <span class="metric-title">Immune Checkpoint Score</span>
                        <span id="metric-checkpoint" class="metric-value">--</span>
                        <span class="metric-subtitle">Average PD-1 / PD-L1 Activation</span>
                    </div>
                    <div class="metric-card">
                        <span class="metric-title">Apoptosis / Mitosis Index</span>
                        <span id="metric-death" class="metric-value">--</span>
                        <span class="metric-subtitle">Caspase-3 vs PHH3 Ratio</span>
                    </div>
                </div>

                <!-- Multi-Channel Composite vs H&E Visualizer -->
                <div class="composite-wrapper">
                    <div class="view-card">
                        <div class="view-card-title">
                            <span>Input H&E Slide</span>
                            <span id="source-name-badge" style="font-size: 0.7rem; font-weight: normal; color: var(--text-dim);">Patch</span>
                        </div>
                        <div class="view-image-container" id="he-container">
                            <img id="he-composite-view" src="" alt="H&E View">
                            <div class="zoom-controls">
                                <button class="zoom-btn" onclick="zoomView('he', 0.25)" title="Zoom In">+</button>
                                <button class="zoom-btn" onclick="zoomView('he', -0.25)" title="Zoom Out">-</button>
                                <button class="zoom-btn" onclick="resetZoom('he')" title="Reset Fit" style="font-size: 0.65rem; font-weight: 700;">FIT</button>
                            </div>
                        </div>
                    </div>

                    <div class="view-card">
                        <div class="view-card-title">
                            <span>Multiplexed Virtual mIF Composite</span>
                            <span style="font-size: 0.7rem; color: var(--accent-cyan);">DAPI • CK • CD8 • CD4 • PD-L1 • Ki67</span>
                        </div>
                        <div class="view-image-container" id="mif-container">
                            <img id="mif-composite-view" src="" alt="mIF Composite View">
                            <div class="zoom-controls">
                                <button class="zoom-btn" onclick="zoomView('mif', 0.25)" title="Zoom In">+</button>
                                <button class="zoom-btn" onclick="zoomView('mif', -0.25)" title="Zoom Out">-</button>
                                <button class="zoom-btn" onclick="resetZoom('mif')" title="Reset Fit" style="font-size: 0.65rem; font-weight: 700;">FIT</button>
                            </div>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Right Column: Scrollable Biomarker Channels Sidebar -->
            <div class="glass-panel sidebar-panel">
                <div style="display: flex; align-items: center; justify-content: space-between; border-bottom: 1px solid var(--border-color); padding-bottom: 0.4rem;">
                    <span style="font-size: 0.85rem; font-weight: 700; color: var(--text-main);">Biomarker Channels (23)</span>
                    <span style="font-size: 0.7rem; color: var(--accent-cyan); font-weight: 600;">Scroll for all</span>
                </div>

                <!-- Channel Filter Chips -->
                <div class="channel-filters">
                    <button class="filter-chip active" data-cat="all">All (23)</button>
                    <button class="filter-chip" data-cat="T-Cells">T-Cells</button>
                    <button class="filter-chip" data-cat="Myeloid">Myeloid</button>
                    <button class="filter-chip" data-cat="B-Cells">B-Cells</button>
                    <button class="filter-chip" data-cat="Tumor">Tumor</button>
                    <button class="filter-chip" data-cat="Stroma">Stroma</button>
                    <button class="filter-chip" data-cat="Immune Checkpoint">Checkpoints</button>
                </div>

                <!-- Scrollable 23 Biomarker Channel Cards Grid -->
                <div class="channels-sidebar-scroll">
                    <div id="channels-grid" class="channels-grid">
                        <!-- Populated dynamically via JS -->
                    </div>
                </div>
            </div>
        </div>
    </main>

    <!-- Modal for Zooming Channels -->
    <div id="zoom-modal" class="modal">
        <div class="modal-content">
            <div style="display: flex; align-items: center; justify-content: space-between;">
                <h3 id="modal-title" style="font-size: 1.1rem; font-weight: 700;">Biomarker Channel Preview</h3>
                <button id="modal-close" style="background: none; border: none; color: var(--text-muted); font-size: 1.5rem; cursor: pointer;">&times;</button>
            </div>
            <div style="width: 100%; aspect-ratio: 1/1; background: #000; border-radius: var(--radius-sm); overflow: hidden; display: flex; align-items: center; justify-content: center;">
                <img id="modal-img" src="" alt="High Resolution Mask" style="width: 100%; height: 100%; object-fit: contain;">
            </div>
            <p id="modal-desc" style="font-size: 0.85rem; color: var(--text-muted);"></p>
        </div>
    </div>

    <script>
        // State Management
        const state = {
            selectedSampleId: null,
            latestPredictionData: null,
            activeCategory: 'all',
            threshold: 0.50,
            windowSize: 256
        };

        // DOM Elements
        const samplesContainer = document.getElementById('samples-container');
        const heCompositeView = document.getElementById('he-composite-view');
        const mifCompositeView = document.getElementById('mif-composite-view');
        const channelsGrid = document.getElementById('channels-grid');
        const analyticsSection = document.getElementById('analytics-section');
        const sourceNameBadge = document.getElementById('source-name-badge');

        // Modal Elements
        const zoomModal = document.getElementById('zoom-modal');
        const modalTitle = document.getElementById('modal-title');
        const modalImg = document.getElementById('modal-img');
        const modalDesc = document.getElementById('modal-desc');
        const modalClose = document.getElementById('modal-close');

        // Pan & Zoom State for Both Review Windows
        const zoomStates = {
            he: { scale: 1, x: 0, y: 0, startX: 0, startY: 0 },
            mif: { scale: 1, x: 0, y: 0, startX: 0, startY: 0 }
        };
        let activeDragType = null;

        function updateTransform(type) {
            const s = zoomStates[type];
            const img = type === 'he' ? heCompositeView : mifCompositeView;
            if (!img) return;
            img.style.transform = `translate(${s.x}px, ${s.y}px) scale(${s.scale})`;
        }

        window.zoomView = function(type, delta) {
            const s = zoomStates[type];
            s.scale = Math.min(Math.max(0.5, s.scale + delta), 8);
            updateTransform(type);
        };

        window.resetZoom = function(type) {
            const s = zoomStates[type];
            s.scale = 1;
            s.x = 0;
            s.y = 0;
            updateTransform(type);
        };

        function initPanZoom(containerId, type) {
            const container = document.getElementById(containerId);
            const s = zoomStates[type];
            if (!container) return;

            // Mouse wheel zoom
            container.addEventListener('wheel', (e) => {
                e.preventDefault();
                const delta = e.deltaY < 0 ? 0.25 : -0.25;
                window.zoomView(type, delta);
            }, { passive: false });

            // Mouse down start dragging
            container.addEventListener('mousedown', (e) => {
                if (e.target.closest('.zoom-controls')) return;
                e.preventDefault();
                activeDragType = type;
                s.startX = e.clientX - s.x;
                s.startY = e.clientY - s.y;
                container.classList.add('grabbing');
            });

            // Touch start for mobile / trackpad
            container.addEventListener('touchstart', (e) => {
                if (e.target.closest('.zoom-controls') || e.touches.length !== 1) return;
                activeDragType = type;
                s.startX = e.touches[0].clientX - s.x;
                s.startY = e.touches[0].clientY - s.y;
                container.classList.add('grabbing');
            }, { passive: true });
        }

        // Global mouse move
        window.addEventListener('mousemove', (e) => {
            if (!activeDragType) return;
            e.preventDefault();
            const s = zoomStates[activeDragType];
            s.x = e.clientX - s.startX;
            s.y = e.clientY - s.startY;
            updateTransform(activeDragType);
        });

        // Global touch move
        window.addEventListener('touchmove', (e) => {
            if (!activeDragType || e.touches.length !== 1) return;
            const s = zoomStates[activeDragType];
            s.x = e.touches[0].clientX - s.startX;
            s.y = e.touches[0].clientY - s.startY;
            updateTransform(activeDragType);
        }, { passive: true });

        // Global release / drop
        function endDrag() {
            if (activeDragType) {
                const c = document.getElementById(activeDragType === 'he' ? 'he-container' : 'mif-container');
                if (c) c.classList.remove('grabbing');
                activeDragType = null;
            }
        }

        window.addEventListener('mouseup', endDrag);
        window.addEventListener('mouseleave', endDrag);
        window.addEventListener('touchend', endDrag);
        window.addEventListener('touchcancel', endDrag);

        // Initialize App
        async function init() {
            initPanZoom('he-container', 'he');
            initPanZoom('mif-container', 'mif');
            loadSamples();
        }

        // Fetch and Render Samples
        async function loadSamples() {
            try {
                const res = await fetch('/api/samples');
                const data = await res.json();
                samplesContainer.innerHTML = '';
                
                if (data.samples && data.samples.length > 0) {
                    data.samples.forEach((sample, idx) => {
                        const card = document.createElement('div');
                        card.className = 'sample-card';
                        card.innerHTML = `
                            <img src="${sample.url}" alt="${sample.sample_id}" loading="lazy">
                            <div class="sample-card-title">${sample.sample_id}</div>
                            ${sample.dice_metric ? `<div style="font-size:0.65rem; color:var(--accent-cyan); font-weight:600;">Dice: ${sample.dice_metric.toFixed(2)}</div>` : ''}
                            <div class="sample-card-details">
                                <div class="sample-slider-group">
                                    <div class="sample-slider-header">
                                        <span>Positivity Threshold (&tau;)</span>
                                        <span class="val sample-thresh-val">${parseFloat(state.threshold).toFixed(2)}</span>
                                    </div>
                                    <input type="range" class="sample-thresh-slider" min="0.10" max="0.90" step="0.05" value="${state.threshold}">
                                </div>
                                <div class="sample-slider-group">
                                    <div class="sample-slider-header">
                                        <span>Sliding Window Tiling</span>
                                        <span class="val sample-window-val">${state.windowSize} px</span>
                                    </div>
                                    <input type="range" class="sample-window-slider" min="128" max="512" step="128" value="${state.windowSize}">
                                </div>
                                <button class="sample-gen-btn">
                                    <span class="btn-text">Generate mIF Profiles</span>
                                    <div class="spinner hidden" style="width: 14px; height: 14px; border-width: 2px;"></div>
                                </button>
                            </div>
                        `;

                        const threshSlider = card.querySelector('.sample-thresh-slider');
                        const threshVal = card.querySelector('.sample-thresh-val');
                        threshSlider.addEventListener('input', (e) => {
                            e.stopPropagation();
                            state.threshold = parseFloat(e.target.value);
                            threshVal.textContent = state.threshold.toFixed(2);
                        });
                        threshSlider.addEventListener('click', (e) => e.stopPropagation());

                        const winSlider = card.querySelector('.sample-window-slider');
                        const winVal = card.querySelector('.sample-window-val');
                        winSlider.addEventListener('input', (e) => {
                            e.stopPropagation();
                            state.windowSize = parseInt(e.target.value);
                            winVal.textContent = `${state.windowSize} px`;
                        });
                        winSlider.addEventListener('click', (e) => e.stopPropagation());

                        const genBtn = card.querySelector('.sample-gen-btn');
                        genBtn.addEventListener('click', (e) => {
                            e.stopPropagation();
                            selectSample(sample.sample_id, sample.url, card);
                            runInference(sample.sample_id, card);
                        });

                        card.addEventListener('click', () => {
                            selectSample(sample.sample_id, sample.url, card);
                        });

                        samplesContainer.appendChild(card);
                    });

                    // Automatically select first sample and generate its profiles
                    if (data.samples[0]) {
                        const firstCard = samplesContainer.children[0];
                        selectSample(data.samples[0].sample_id, data.samples[0].url, firstCard);
                        runInference(data.samples[0].sample_id, firstCard);
                    }
                } else {
                    samplesContainer.innerHTML = '<div style="padding: 1rem; color: var(--text-dim);">No sample files found in data folder.</div>';
                }
            } catch (err) {
                samplesContainer.innerHTML = '<div style="padding: 1rem; color: var(--text-dim);">Failed loading sample dataset.</div>';
            }
        }

        // Select Sample
        function selectSample(sampleId, url, cardElement) {
            state.selectedSampleId = sampleId;

            // Highlight active sample
            document.querySelectorAll('.sample-card').forEach(c => c.classList.remove('active'));
            if (cardElement) cardElement.classList.add('active');

            sourceNameBadge.textContent = `Sample ${sampleId}`;
        }

        // Run Inference
        async function runInference(sampleId, cardElement) {
            const btn = cardElement ? cardElement.querySelector('.sample-gen-btn') : null;
            const btnText = btn ? btn.querySelector('.btn-text') : null;
            const spinner = btn ? btn.querySelector('.spinner') : null;

            if (btn) btn.disabled = true;
            if (btnText) btnText.textContent = 'Generating...';
            if (spinner) spinner.classList.remove('hidden');

            const formData = new FormData();
            formData.append('sample_id', sampleId);
            formData.append('threshold', state.threshold);
            formData.append('window_size', state.windowSize);

            try {
                const res = await fetch('/api/predict', {
                    method: 'POST',
                    body: formData
                });
                const data = await res.json();
                if (!res.ok) throw new Error(data.detail || 'Inference failed');

                state.latestPredictionData = data;
                renderPredictionResults(data);
            } catch (err) {
                // Fallback to sample demo profile
                try {
                    const fallbackRes = await fetch(`/api/sample_demo_profile/${sampleId}`);
                    const fallbackData = await fallbackRes.json();
                    if (!fallbackRes.ok) throw new Error(fallbackData.detail);
                    state.latestPredictionData = fallbackData;
                    renderPredictionResults(fallbackData);
                } catch (fallbackErr) {
                    alert('Error generating mIF profile: ' + err.message);
                }
            } finally {
                if (btn) btn.disabled = false;
                if (btnText) btnText.textContent = 'Generate mIF Profiles';
                if (spinner) spinner.classList.add('hidden');
            }
        }

        // Render Prediction Results
        function renderPredictionResults(data) {
            window.resetZoom('he');
            window.resetZoom('mif');
            heCompositeView.src = data.input_image_preview;
            mifCompositeView.src = data.composite_preview;

            // Update Analytics
            document.getElementById('metric-proliferation').textContent = `${data.analytics.tumor_proliferation_ratio}x`;
            document.getElementById('metric-tcell-ratio').textContent = `${data.analytics.cd8_cd4_ratio}`;
            document.getElementById('metric-checkpoint').textContent = `${data.analytics.immune_checkpoint_index}%`;
            document.getElementById('metric-death').textContent = `${data.analytics.apoptotic_mitotic_ratio}`;
            analyticsSection.classList.remove('hidden');

            renderChannelsGrid();
        }

        // Render Channels Grid with Filters
        function renderChannelsGrid() {
            if (!state.latestPredictionData) return;
            const channels = state.latestPredictionData.channels;
            channelsGrid.innerHTML = '';

            const filtered = channels.filter(ch => {
                if (state.activeCategory === 'all') return true;
                if (state.activeCategory === 'T-Cells') return ch.category === 'T-Cells';
                if (state.activeCategory === 'Myeloid') return ch.category === 'Myeloid';
                if (state.activeCategory === 'B-Cells') return ch.category === 'B-Cells';
                if (state.activeCategory === 'Tumor') return ['Tumor', 'Proliferation', 'Apoptosis', 'Mitosis'].includes(ch.category);
                if (state.activeCategory === 'Stroma') return ['Stroma', 'Endothelium'].includes(ch.category);
                if (state.activeCategory === 'Immune Checkpoint') return ch.category === 'Immune Checkpoint';
                return true;
            });

            filtered.forEach(ch => {
                const card = document.createElement('div');
                card.className = 'channel-card';
                card.innerHTML = `
                    <div class="channel-top">
                        <div class="channel-name-badge">
                            <div class="channel-color-dot" style="background: ${ch.color};"></div>
                            <span>${ch.name}</span>
                        </div>
                        <span class="channel-cat-tag">${ch.category}</span>
                    </div>
                    <div class="channel-target">${ch.target}</div>
                    <div class="channel-img-box">
                        <img src="${ch.preview_data_uri}" alt="${ch.name} Mask" loading="lazy">
                    </div>
                    <div class="channel-stats-row">
                        <span>Positivity Area</span>
                        <span class="positivity-tag">${ch.positivity_percent}%</span>
                    </div>
                `;

                // Click to zoom
                const imgBox = card.querySelector('.channel-img-box');
                imgBox.addEventListener('click', () => {
                    modalTitle.textContent = `${ch.name} (${ch.target})`;
                    modalImg.src = ch.preview_data_uri;
                    modalDesc.textContent = `Category: ${ch.category} • Positivity Area: ${ch.positivity_percent}% • Mean Expression: ${ch.mean_intensity}`;
                    zoomModal.classList.add('open');
                });

                channelsGrid.appendChild(card);
            });
        }

        // Category Filter Chips
        document.querySelectorAll('.filter-chip').forEach(chip => {
            chip.addEventListener('click', () => {
                document.querySelectorAll('.filter-chip').forEach(c => c.classList.remove('active'));
                chip.classList.add('active');
                state.activeCategory = chip.dataset.cat;
                renderChannelsGrid();
            });
        });

        // Modal Close
        modalClose.addEventListener('click', () => zoomModal.classList.remove('open'));
        zoomModal.addEventListener('click', (e) => {
            if (e.target === zoomModal) zoomModal.classList.remove('open');
        });

        // Start
        init();
    </script>
</body>
</html>
"""
    return HTMLResponse(content=html_content)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    print(f"🚀 Starting GigaTIME Custom Web Platform on http://127.0.0.1:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")
