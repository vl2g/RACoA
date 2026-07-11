import argparse
import json
import os
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, CLIPProcessor, CLIPModel
from modeling_florence2 import Florence2ForConditionalGeneration
from torchvision import transforms

# ---------------------------------------------------------
# Phase 1: Product-Aware Cropping (Florence-2)
# ---------------------------------------------------------
def get_florence_crop(image, product_name, model, processor, device):
    """
    Leverages Florence-2 to ground the product name in the image 
    and crops the target product region.
    """
    task_prompt = "<CAPTION_TO_PHRASE_GROUNDING>"
    prompt = task_prompt + product_name
    
    inputs = processor(text=prompt, images=image, return_tensors="pt").to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            num_beams=3,
            output_hidden_states=False,
            return_dict_in_generate=True
        )
    
    generated_text = processor.batch_decode(outputs.sequences, skip_special_tokens=False)[0]
    parsed_answer = processor.post_process_generation(
        generated_text, task=task_prompt, image_size=(image.width, image.height)
    )
    
    try:
        bboxes = parsed_answer["<CAPTION_TO_PHRASE_GROUNDING>"]["bboxes"]
    except KeyError:
        return image # Return original image if grounding fails

    if not bboxes:
        return image
    
    # Extract the region corresponding to the smallest bounding box
    smallest_bbox = min(bboxes, key=lambda bbox: (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
    x1, y1, x2, y2 = smallest_bbox
    
    try:
        return image.crop((x1, y1, x2, y2))
    except Exception as e:
        print(f"Cropping failed: {e}. Returning original image.")
        return image


# ---------------------------------------------------------
# Phase 2: Visual Embedding (CLIP)
# ---------------------------------------------------------
def get_clip_embedding(image, model, processor, device):
    """
    Computes the L2-normalized visual embedding of the cropped 
    product image using CLIP.
    """
    imagenet_normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], 
        std=[0.229, 0.224, 0.225]
    )
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        imagenet_normalize,
    ])
    
    image_tensor = preprocess(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        image_features = model.get_image_features(pixel_values=image_tensor)
    
    # L2 Normalization for Cosine Similarity
    image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
    return image_features.cpu()


# ---------------------------------------------------------
# Helper: Process Dataset (Crop -> Embed)
# ---------------------------------------------------------
def process_dataset_embeddings(metadata, image_dir, florence_model, florence_processor, clip_model, clip_processor, device, desc="Processing"):
    """
    Iterates through a dataset, crops the images dynamically, computes embeddings, 
    and returns a dictionary of image features. Does NOT save crops to disk.
    """
    embeddings = {}
    for img_id, values in tqdm(metadata.items(), desc=desc):
        image_path = os.path.join(image_dir, f"{img_id}.jpg")
        
        try:
            raw_image = Image.open(image_path).convert('RGB')
            product_name = values["name"]
            
            # Step 1: Crop
            cropped_img = get_florence_crop(raw_image, product_name, florence_model, florence_processor, device)
            
            # Step 2: Embed
            emb = get_clip_embedding(cropped_img, clip_model, clip_processor, device)
            embeddings[img_id] = {'image': emb}
            
        except Exception as e:
            print(f"Error processing image {img_id}: {e}")
            
    return embeddings


# ---------------------------------------------------------
# Main Pipeline Execution
# ---------------------------------------------------------
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("\n--- Initializing Models (Florence-2 & CLIP) ---")
    florence_model = Florence2ForConditionalGeneration.from_pretrained("microsoft/Florence-2-large", trust_remote_code=True).eval().to(device)
    florence_processor = AutoProcessor.from_pretrained("microsoft/Florence-2-large", trust_remote_code=True)
    
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").eval().to(device)
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

    # =================================================================
    # Step 1: Compute or Load ProductKB Embeddings
    # =================================================================
    if os.path.exists(args.kb_embeddings_save_path):
        print(f"\n--- Loading pre-computed ProductKB Embeddings from {args.kb_embeddings_save_path} ---")
        kb_embeddings = torch.load(args.kb_embeddings_save_path)
    else:
        print("\n--- Computing ProductKB Embeddings (from raw training data) ---")
        with open(args.product_kb_metadata, 'r') as f:
            kb_metadata = json.load(f)
            
        kb_embeddings = process_dataset_embeddings(
            metadata=kb_metadata,
            image_dir=args.product_kb_image_dir,
            florence_model=florence_model,
            florence_processor=florence_processor,
            clip_model=clip_model,
            clip_processor=clip_processor,
            device=device,
            desc="Embedding ProductKB"
        )
        # Save so it doesn't have to be recalculated on future runs
        torch.save(kb_embeddings, args.kb_embeddings_save_path)
        print(f"Saved ProductKB embeddings to {args.kb_embeddings_save_path}")

    # =================================================================
    # Step 2: Compute Query Embeddings
    # =================================================================
    print("\n--- Computing Query Embeddings ---")
    with open(args.query_metadata, 'r') as f:
        query_metadata = json.load(f)
        
    query_embeddings = process_dataset_embeddings(
        metadata=query_metadata,
        image_dir=args.query_image_dir,
        florence_model=florence_model,
        florence_processor=florence_processor,
        clip_model=clip_model,
        clip_processor=clip_processor,
        device=device,
        desc="Embedding Queries"
    )

    # Free VRAM as models are no longer needed
    del florence_model, florence_processor, clip_model, clip_processor
    torch.cuda.empty_cache()

    # =================================================================
    # Step 3: Compute Similarity & Retrieve Top-K
    # =================================================================
    print("\n--- Computing Top-K Retrievals ---")
    kb_ids = list(kb_embeddings.keys())
    
    # Concatenate KB embeddings into a single tensor [N, Feature_Dim] for fast vectorized similarity
    kb_tensor = torch.cat([kb_embeddings[k_id]['image'] for k_id in kb_ids], dim=0)
    
    top_k_results = {}
    
    for query_id, q_data in tqdm(query_embeddings.items(), desc="Calculating Similarities"):
        q_feat = q_data['image']
        
        # Vectorized cosine similarity: instantly compares [1, 768] with [N, 768]
        similarities = F.cosine_similarity(q_feat, kb_tensor)
        
        # Get Top-K values and indices
        top_k_vals, top_k_idx = torch.topk(similarities, k=args.top_k)
        
        # Map indices back to ProductKB IDs
        retrieved_dict = {
            kb_ids[idx]: val.item() 
            for val, idx in zip(top_k_vals, top_k_idx)
        }
        
        top_k_results[query_id] = retrieved_dict

    # =================================================================
    # Step 4: Save Final Retrieval Output
    # =================================================================
    os.makedirs(os.path.dirname(args.output_retrieval_path), exist_ok=True)
    with open(args.output_retrieval_path, 'w') as f:
        json.dump(top_k_results, f, indent=4)
    
    print(f"\nPipeline complete! Results saved to {args.output_retrieval_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RA-CoA End-to-End Retrieval Pipeline")
    
    # ProductKB (Train) Arguments
    parser.add_argument("--product_kb_metadata", type=str, required=True, help="Path to ProductKB metadata JSON (training set).") # train_tables
    parser.add_argument("--product_kb_image_dir", type=str, required=True, help="Directory containing raw ProductKB images.") # image source
    parser.add_argument("--kb_embeddings_save_path", type=str, required=True, help="Path to save/load the computed ProductKB .pt file.")
    
    # Query (Validation/Test) Arguments
    parser.add_argument("--query_metadata", type=str, required=True, help="Path to query JSON metadata.")
    parser.add_argument("--query_image_dir", type=str, required=True, help="Directory containing raw query images.")
    
    # Output Arguments
    parser.add_argument("--output_retrieval_path", type=str, required=True, help="Path to save the retrieved Top-K JSON.")
    parser.add_argument("--top_k", type=int, default=10, help="Number of similar items to retrieve from the ProductKB.")
    
    args = parser.parse_args()
    main(args)
