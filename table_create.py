from tqdm.auto import tqdm
import torch
from transformers import MllamaForConditionalGeneration, AutoProcessor
import json

model_id = "meta-llama/Llama-3.2-11B-Vision-Instruct"

model = MllamaForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
processor = AutoProcessor.from_pretrained(model_id)

metadata_pth = '/storage/VisTOT++/DATASET_fashiongen/train_metadata.json'
with open(metadata_pth, 'r') as f:
    metadata = json.load(f)

fault_tables = []
tables = {}
for key, value in tqdm(metadata.items()):
    features = value["description"].split('.')[:-1]

    messages = [
        {"role": "user", "content": [
            # {"type": "image"},
            {"type": "text", "text": f"You are given features for an e-commerce product, identify the keys for these features and output it in json format. Keys should be very short, precise and specific, such that if given only the key and product image, its feature value can be predicted. Keys should cover all the features of the product. Break down the features into multiple key-value pairs where appropriate. Do not create sub-keys or sub-values. Both key and value should be str datatype. Strictly output only the json.\n{features}"}
        ]}
    ]

    input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(
        # image,
        text = input_text,
        add_special_tokens=False,
        return_tensors="pt"
    ).to(model.device)
    
    output = model.generate(**inputs, max_new_tokens=1024, temperature=0.01)

    try:
        table = eval(processor.decode(output[0]).split('assistant<|end_header_id|>')[1].split('<|eot_id|>')[0])
    except:
        table = processor.decode(output[0]).split('assistant<|end_header_id|>')[1].split('<|eot_id|>')[0]
        fault_tables.append(key)
    
    tables[key] = {
        'name': value['name'],
        'features': features,
        'table': table
        }

with open('train_tables.json', 'w') as f:
    json.dump(tables, f, indent=2)

with open('train_fault_tables.json', 'w') as f:
    json.dump(fault_tables, f, indent=2)
