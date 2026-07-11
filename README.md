# RA-CoA

![Views](https://api.visitorbadge.io/api/visitors?path=RA-CoA-TMLR&label=views&countColor=%23263759)

Official implementation of our TMLR paper, **RA-CoA: Training-free Fashion Image Captioning via Retrieval-Augmented Chain-of-Attributes**.

RA-CoA is a training-free framework for fine-grained fashion image captioning. It retrieves visually similar products from a product knowledge base (ProductKB), obtains relevant attribute names from the retrieved products, predicts the corresponding values for a query image, and generates an attribute-grounded caption using retrieved examples.

## Pipeline

RA-CoA consists of four steps:

1. **ProductKB construction**: convert training-set product descriptions into structured attribute-value tables.
2. **Product retrieval**: crop the target product with Florence-2, encode it with CLIP, and retrieve visually similar ProductKB items.
3. **Chain-of-Attributes prediction**: use the retrieved attribute keys to predict query-specific attribute values with a vision-language model.
4. **Caption generation**: combine the predicted attributes with retrieved in-context examples to generate the final caption.

## Repository structure

```text
.
├── table_create.py       # Construct structured ProductKB attribute tables
├── RACoA_retrieval.py    # Product-aware cropping and visual retrieval
├── RACoA_stage1.py       # Chain-of-Attributes value prediction
├── RACoA_stage2.py       # Attribute-aware caption generation
└── README.md
```

## Data preparation

Download the [FashionGen](https://arxiv.org/abs/1806.08317) dataset and organize its training split as the ProductKB and its test split as the query set.

All metadata files must be JSON dictionaries keyed by product/image ID. Images must use the same IDs as their filenames:

```text
data/
├── train_metadata.json
├── train_tables.json
├── train_fault_tables.json
├── test_metadata.json
├── product_kb_images/
│   ├── <product_id>.jpg
│   └── ...
└── query_images/
    ├── <query_id>.jpg
    └── ...
```

The ProductKB source metadata used by `table_create.py` must contain `name` and `description`. Other FashionGen fields are preserved in the source metadata but are not required for table construction:

```json
{
  "86510": {
    "brand": "Diesel",
    "category": "SWEATERS",
    "composition": "100% cotton.",
    "concat_description": "Long sleeve sweatshirt in heather grey. Band collar. Zip closure and vertical zippered welt pockets at front. Peplum detail at waist. Fleecy interior. Fully lined. Tonal stitching. Zippered sleeve cuffs.",
    "department": "CLOTHING",
    "description": "Long sleeve sweatshirt in heather grey. Band collar. Zip closure and vertical zippered welt pockets at front. Peplum detail at waist. Fleecy interior. Fully lined. Tonal stitching. Zippered sleeve cuffs.",
    "gender": "Women",
    "msrpUSD": 315.0,
    "name": "Heather Grey Zipped F-Pal-A Sweatshirt",
    "pose": "id_gridfs_4",
    "season": "SS2014",
    "subcategory": "HOODIES & ZIPUPS"
  }
}
```

`table_create.py` generates structured records with the following form:

```json
{
  "86510": {
    "name": "Heather Grey Zipped F-Pal-A Sweatshirt",
    "features": [
      "Long sleeve sweatshirt in heather grey",
      " Band collar",
      " Zip closure and vertical zippered welt pockets at front",
      " Peplum detail at waist",
      " Fleecy interior",
      " Fully lined",
      " Tonal stitching",
      " Zippered sleeve cuffs"
    ],
    "table": {
      "product type": "sweatshirt",
      "color": "heather grey",
      "sleeve length": "long",
      "collar": "band",
      "closure": "zip",
      "pockets": "vertical zippered welt",
      "waist detail": "peplum",
      "interior": "fleecy",
      "lining": "fully lined",
      "stitching": "tonal",
      "cuffs": "zippered"
    }
  }
}
```


The `train_metadata.json` file supplied to Stage 2 for retrieved exemplars must contain `name` and `description` for every ProductKB ID.

## Environment

The pipeline uses the following models:

- [Llama 3.2 11B Vision Instruct](https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct) for ProductKB construction
- [Florence-2 Large](https://huggingface.co/microsoft/Florence-2-large) for product-aware cropping
- [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14) for visual retrieval
- [InternVL2-8B](https://huggingface.co/OpenGVLab/InternVL2-8B) for attribute prediction and caption generation

Install the required Python packages in an environment with a CUDA-compatible PyTorch installation:

```bash
pip install torch torchvision transformers pillow tqdm numpy flash-attn
```

Access to gated Hugging Face models may require accepting their licenses and logging in with the Hugging Face CLI.

## Running RA-CoA

### 1. Construct ProductKB attribute tables

Set `metadata_pth` in `table_create.py` to the path of the FashionGen training metadata, then run:

```bash
python table_create.py
```

This produces:

- `train_tables.json`: structured ProductKB records
- `train_fault_tables.json`: IDs for which the model response could not be parsed as a table

Use the generated `train_tables.json` directly in the retrieval and Chain-of-Attributes commands.

### 2. Retrieve visually similar products

```bash
python RACoA_retrieval.py \
  --product_kb_metadata data/train_tables.json \
  --product_kb_image_dir data/product_kb_images \
  --kb_embeddings_save_path outputs/product_kb_embeddings.pt \
  --query_metadata data/test_metadata.json \
  --query_image_dir data/query_images \
  --output_retrieval_path outputs/retrieval_top10.json \
  --top_k 10
```

If the ProductKB embedding file already exists, it is loaded. Otherwise, embeddings are computed and saved to the specified path. The retrieval output maps each query ID to ranked ProductKB IDs and their similarity scores.

### 3. Predict query attributes

```bash
python RACoA_stage1.py \
  --query_metadata data/test_metadata.json \
  --product_kb_attributes data/train_tables.json \
  --retrieval_results outputs/retrieval_top10.json \
  --query_image_dir data/query_images \
  --output_path outputs/predicted_attributes.json
```

This stage obtains candidate attribute keys from the retrieved ProductKB record and predicts each attribute value directly from the query image.

To use a different supported vision-language model, pass its Hugging Face identifier with `--vlm_model`.

### 4. Generate captions

```bash
python RACoA_stage2.py \
  --query_metadata data/test_metadata.json \
  --product_kb_metadata data/train_metadata.json \
  --predicted_attributes outputs/predicted_attributes.json \
  --retrieval_results outputs/retrieval_top10.json \
  --query_image_dir data/query_images \
  --product_kb_image_dir data/product_kb_images \
  --output_path outputs/generated_captions.json \
  --top_k_icl 2
```

The final output is a JSON dictionary mapping each query ID to its generated caption.

## Output files

```text
outputs/
├── product_kb_embeddings.pt
├── retrieval_top10.json
├── predicted_attributes.json
└── generated_captions.json
```

## Citation

If you use this work, please cite:

```bibtex
@article{penamakuri2026racoa,
  title={RA-CoA: Training-free Fashion Image Captioning via Retrieval-Augmented Chain-of-Attributes},
  author={Penamakuri, Abhirama Subramanyam and Shukla, Shreya and Mishra, Anand},
  journal={Transactions on Machine Learning Research},
  year={2026},
  url={https://openreview.net/forum?id=PpkOrVUpJ6}
}
```
