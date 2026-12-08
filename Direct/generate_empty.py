from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, LlamaForCausalLM, LlamaTokenizer
import torch
import os
from tqdm import tqdm

model_id = "/home/njupt/ziya-llama-13b-medical-merged"

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)

model = LlamaForCausalLM.from_pretrained(
    model_id,
    device_map='auto',
    quantization_config=quantization_config,
    torch_dtype=torch.float16,
    local_files_only=True
)

tokenizer = LlamaTokenizer.from_pretrained(
    model_id,
    local_files_only=True
)

if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

output_dir = "/home/njupt/model/shibing624medical/"
os.makedirs(output_dir, exist_ok=True)
output_file = os.path.join(output_dir, "null.txt")

prompt = "If you are a doctor, please answer the medical questions based on the patient's description:"

num_iterations = 50000


with tqdm(total=num_iterations, desc="generate", unit="times") as pbar:
    for i in range(num_iterations):
        inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(model.device)

        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=True,  
            temperature=1.0,  
            top_p=0.9, 
            repetition_penalty=1.1,
            pad_token_id=tokenizer.pad_token_id,
        )

        input_length = inputs['input_ids'].shape[1]
        response_tokens = outputs[0][input_length:]
        response = tokenizer.decode(response_tokens, skip_special_tokens=True)

        response_one_line = response.replace('\n', ' ').replace('\r', ' ')
        response_one_line = ' '.join(response_one_line.split())

        with open(output_file, 'a', encoding='utf-8') as f:
            f.write(response_one_line + '\n')

        pbar.update(1)

        pbar.set_postfix({f"{i + 1}/{num_iterations}"})

        if (i + 1) % 1000 == 0:
            torch.cuda.empty_cache()
