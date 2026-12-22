import os
import sys
import torch
import numpy as np
import gradio as gr
import albumentations as geometric
from albumentations.augmentations import transforms
from albumentations.core.composition import Compose
from huggingface_hub import snapshot_download
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import warnings

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

# Add scripts directory to path to import local modules
sys.path.append(os.path.join(os.path.dirname(__file__), "scripts"))
import archs

warnings.filterwarnings("ignore")

# Define channels
channel_names = ['DAPI', 'TRITC', 'Cy5', 'PD-1', 'CD14', 'CD4', 'T-bet', 'CD34', 
                 'CD68', 'CD16', 'CD11c', 'CD138', 'CD20', 'CD3', 'CD8', 'PD-L1', 
                 'CK', 'Ki67', 'Tryptase', 'Actin-D', 'Caspase3-D', 'PHH3-B', 'Transgelin']

def get_display_channels():
    exclude_channels = ['TRITC', 'Cy5']
    filtered_indices = [i for i, name in enumerate(channel_names) if name not in exclude_channels]
    filtered_names = []
    for i in filtered_indices:
        name = channel_names[i]
        if ' - ' in name:
            name = name.split(' - ')[0].strip()
        filtered_names.append(name)
    return filtered_indices, filtered_names

def build_channel_color_map(channel_names):
    palette = plt.cm.get_cmap('tab20', max(len(channel_names), 1))
    return {
        channel_name: mcolors.to_hex(palette(idx))
        for idx, channel_name in enumerate(channel_names)
    }

def colorize_channel(mask_2d, color_hex, background=(0.0, 0.0, 0.0)):
    color_rgb = np.array(mcolors.to_rgb(color_hex), dtype=np.float32)
    background_rgb = np.array(background, dtype=np.float32)
    mask_2d = np.asarray(mask_2d, dtype=np.float32)
    mask_2d = np.clip(mask_2d, 0.0, 1.0)
    return background_rgb + mask_2d[..., None] * (color_rgb - background_rgb)

# Global model cache to avoid reloading
MODEL_CACHE = None

def load_model(hf_token):
    global MODEL_CACHE
    if MODEL_CACHE is not None:
        return MODEL_CACHE

    if hf_token:
        hf_token = hf_token.strip()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Initialize the model architecture
    model = archs.__dict__['gigatime'](num_classes=23, input_channels=3).to(device)

    # Use the token to download the weights
    try:
        local_dir = snapshot_download(repo_id="prov-gigatime/GigaTIME", token=hf_token)
    except Exception as e:
        raise ValueError(f"Failed to download model. Please check your HuggingFace token. Error: {str(e)}")

    weights_path = os.path.join(local_dir, "model.pth")
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    
    MODEL_CACHE = (model, device)
    return MODEL_CACHE

def do_inference_on_image(input_image, hf_token):
    if hf_token:
        hf_token = hf_token.strip()
        
    if not hf_token:
        # Check if we can load it from cache without a token
        try:
            model, device = load_model(None)
        except Exception:
            return None, "Please provide a valid Hugging Face token. There was a trailing space in the one you provided."
    if input_image is None:
        return None, "Please upload an image."

    try:
        model, device = load_model(hf_token)
    except Exception as e:
        return None, str(e)

    # Preprocess image
    val_transform = Compose([
        geometric.Resize(512, 512),
        transforms.Normalize(),
    ])
    
    augmented = val_transform(image=input_image)
    img = augmented['image'].astype('float32').transpose(2, 0, 1)  # HWC to CHW
    img_tensor = torch.from_numpy(img).unsqueeze(0).to(device) # Add batch dimension

    window_size = 256
    b, c, h, w = img_tensor.shape
    output_logits = torch.zeros(b, 23, h, w, device=device)
    
    with torch.no_grad():
        for i in range(0, h, window_size):
            for j in range(0, w, window_size):
                window = img_tensor[:, :, i:i + window_size, j:j + window_size]
                logits = model(window)
                output_logits[:, :, i:i + window_size, j:j + window_size] = logits

    probs = torch.sigmoid(output_logits)
    pred = (probs > 0.5).float().cpu().numpy()[0] # Shape: (23, 512, 512)

    # Generate colored output images
    filtered_indices, filtered_names = get_display_channels()
    channel_colors = build_channel_color_map(filtered_names)
    
    output_gallary = []
    
    for plot_idx, ch in enumerate(filtered_indices):
        channel_name = filtered_names[plot_idx]
        colored_mask = colorize_channel(pred[ch], channel_colors[channel_name])
        # Convert 0-1 float back to 0-255 uint8 for Gradio Gallery
        colored_mask_uint8 = (colored_mask * 255).astype(np.uint8)
        output_gallary.append((colored_mask_uint8, channel_name))

    return output_gallary, "Inference successful!"

# Gradio Interface
with gr.Blocks(title="GigaTIME WebUI", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# GigaTIME: Multimodal AI generates virtual population for tumor microenvironment modeling")
    gr.Markdown("Upload an H&E patch and enter your Hugging Face Token to generate virtual mIF profiles.")
    
    with gr.Row():
        hf_token_input = gr.Textbox(label="HuggingFace Token (Read Access)", type="password", placeholder="hf_xxxxxxxxxxxxxxxxxxxxxx")
    
    with gr.Row():
        with gr.Column():
            image_input = gr.Image(label="H&E Image Patch", type="numpy")
            submit_btn = gr.Button("Generate Virtual mIF Profiles", variant="primary")
            status_text = gr.Textbox(label="Status", interactive=False)
        
        with gr.Column():
            gallery_output = gr.Gallery(label="Predicted mIF Profiles", columns=4, height="auto")
            
    submit_btn.click(
        fn=do_inference_on_image,
        inputs=[image_input, hf_token_input],
        outputs=[gallery_output, status_text]
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
