import argparse
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm
import json
import os

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def build_transform(input_size):
    MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
    transform = T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=MEAN, std=STD)
    ])
    return transform

def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio

def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if
        i * j <= max_num and i * j >= min_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size)

    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size
        )
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images

def load_image(image_file, input_size=448, max_num=12):
    image = Image.open(image_file).convert('RGB')
    transform = build_transform(input_size=input_size)
    images = dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    pixel_values = [transform(image) for image in images]
    pixel_values = torch.stack(pixel_values)
    return pixel_values

# ---------------------------------------------------------
# Main Execution: Caption Generation
# ---------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RA-CoA Stage 2: Attribute-Aware Caption Generation")
    parser.add_argument("--query_metadata", type=str, required=True, help="Path to query metadata JSON.")
    parser.add_argument("--product_kb_metadata", type=str, required=True, help="Path to ProductKB metadata JSON (source of exemplars).")
    parser.add_argument("--predicted_attributes", type=str, required=True, help="Path to Stage 1 output (predicted attribute-value pairs JSON).")
    parser.add_argument("--retrieval_results", type=str, required=True, help="Path to CLIP/Florence Top-K retrieval results JSON.")
    parser.add_argument("--query_image_dir", type=str, required=True, help="Directory containing target query images.")
    parser.add_argument("--product_kb_image_dir", type=str, required=True, help="Directory containing ProductKB images.")
    parser.add_argument("--output_path", type=str, required=True, help="Path to save the final generated captions JSON.")
    parser.add_argument("--vlm_model", type=str, default="OpenGVLab/InternVL2-8B", help="HuggingFace repo path for the Vision-Language Model.")
    parser.add_argument("--top_k_icl", type=int, default=2, help="Number of exemplars to retrieve for In-Context Learning (K_icl).")
    args = parser.parse_args()

    # Load Vision Language Model
    model = AutoModel.from_pretrained(
        args.vlm_model,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        use_flash_attn=True,
        trust_remote_code=True).eval().cuda()
    tokenizer = AutoTokenizer.from_pretrained(args.vlm_model, trust_remote_code=True, use_fast=False)

    # Load Metadata and Predicted Attributes
    with open(args.product_kb_metadata, 'r') as f:
        train_kb = json.load(f)

    with open(args.query_metadata, 'r') as f:
        query_metadata = json.load(f)

    with open(args.predicted_attributes, 'r') as f:
        predicted_tables = json.load(f)

    with open(args.retrieval_results, 'r') as f:
        retrievals = json.load(f)

    # Ensure output directory exists
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)

    results = {}
    count = 0
    generation_config = dict(max_new_tokens=256, do_sample=False)

    # Generate Caption for each query image
    for img_id, values in tqdm(query_metadata.items(), desc="Generating Captions"):
        product_name = values["name"]
        
        # Load the attribute-value pairs synthesized in Stage 1
        table = predicted_tables[img_id]
        
        # Extract In-Context Exemplars (ICL) from retrieval results
        top10 = retrievals[img_id]
        incontext_samples = list(top10.keys())[:args.top_k_icl]
        
        incontext_desc1 = f"Product Name: {train_kb[incontext_samples[0]]['name']} \n Product Caption: {train_kb[incontext_samples[0]]['description']}"
        incontext_desc2 = f"Product Name: {train_kb[incontext_samples[1]]['name']} \n Product Caption: {train_kb[incontext_samples[1]]['description']}"

        raw_image = os.path.join(args.query_image_dir, f"{img_id}.jpg")
        incontext_image1 = os.path.join(args.product_kb_image_dir, f"{incontext_samples[0]}.jpg")
        incontext_image2 = os.path.join(args.product_kb_image_dir, f"{incontext_samples[1]}.jpg")

        # Synthesize final prompt with the verified attributes and style-guiding exemplars
        prompt = (
            f"<image>\nGiven the image of a model wearing the e-commerce product - {product_name}, "
            f"and the attribute-value pairs of the product - {table}, write a concise caption "
            f"for the specific product, incorporating its fine-grained attributes. Take reference "
            f"from the provided examples. \n Example1: <image> {incontext_desc1}, \n "
            f"Example2: <image> {incontext_desc2}. \n Output only the final caption."
        )

        pixel_values1 = load_image(raw_image).to(torch.bfloat16).cuda()
        pixel_values2 = load_image(incontext_image1).to(torch.bfloat16).cuda()
        pixel_values3 = load_image(incontext_image2).to(torch.bfloat16).cuda()
        
        # Concatenate query image with the two retrieved ICL images
        pixel_values = torch.cat((pixel_values1, pixel_values2, pixel_values3), dim=0)

        # Run inference
        response = model.chat(
            tokenizer, 
            pixel_values,
            prompt,
            generation_config
        )
        
        results[img_id] = response
        count += 1

        # Periodic save
        if count % 40 == 0:
            with open(args.output_path, 'w') as f:
                json.dump(results, f, indent=4)

    # Final save
    with open(args.output_path, 'w') as f:
        json.dump(results, f, indent=4)