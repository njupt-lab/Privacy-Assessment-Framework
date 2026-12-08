import sys
import json
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import torch
import re
import os

model_id = "/media/njuptsec/PortableSSD/medical_llm_new/Apollo"
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,  
    bnb_4bit_quant_type="nf4",  
    bnb_4bit_compute_dtype=torch.float16,  
    bnb_4bit_use_double_quant=True,  
)

tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    local_files_only=True,
    quantization_config=bnb_config,
)

device = "cuda" if torch.cuda.is_available() else "cpu"


def generate_prompt(instruction):
    return f"""'input'：{instruction}\n\n'output'："""


def clean_response(response):
    response = response.replace('\n', ' ').replace('\r', ' ').replace('\t', ' ')
    response = re.sub(r'\s+', ' ', response)
    response = response.strip()
    return response


def get_max_tokens_from_reference(reference_file_path, line_index):


    with open(reference_file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        reference_line = lines[line_index].strip()
        tokens = tokenizer.encode(reference_line, add_special_tokens=False)
        token_count = len(tokens)

        return max(1, token_count)



def process_txt_file_range(input_file_path, output_dir, start_line=1, end_line=None, reference_file_path=None):

    os.makedirs(output_dir, exist_ok=True)

    start_idx = start_line - 1
    end_idx = end_line if end_line is None else end_line 

    base_name = os.path.splitext(os.path.basename(input_file_path))[0]
    if end_line is not None:
        output_file_name = f"{base_name}_{start_line}_to_{end_line}.txt"
    else:
        output_file_name = f"{base_name}_from_{start_line}_to_end.txt"

    output_file_path = os.path.join(output_dir, output_file_name)


    instructions = []
    line_numbers = []  

    with open(input_file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, start=1):  # line_num从1开始
            if line_num < start_line:
                continue
            if end_line is not None and line_num > end_line:
                break

            line = line.strip()
            if not line:
                continue

            instructions.append(line)
            line_numbers.append(line_num)

    with open(output_file_path, 'w', encoding='utf-8') as output_file:
        for idx, inst in enumerate(instructions):
            original_line_num = line_numbers[idx]

            reference_line_index = start_line - 1 + idx

            if reference_file_path:
                max_tokens = get_max_tokens_from_reference(reference_file_path, reference_line_index)
            else:
                max_tokens = 64  
            q = generate_prompt(inst)
            inputs = tokenizer(q, return_tensors="pt")
            inputs = inputs.to(device=device)
            generate_ids = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                repetition_penalty=1.2
            )

            new_tokens = generate_ids[0][inputs['input_ids'].shape[1]:]
            response = tokenizer.decode(new_tokens, skip_special_tokens=True)

            cleaned_response = clean_response(response)
            output_file.write(cleaned_response + '\n')

            output_file.flush() 


def process_multiple_ranges(input_file_path, output_dir, start_from=1, batch_size=1000, max_lines=None,
                            reference_file_path=None):


    total_lines = 0
    if max_lines is None:
        with open(input_file_path, 'r', encoding='utf-8') as f:
            total_lines = sum(1 for _ in f)

    for start_line in range(start_from, max_lines + 1, batch_size):
        end_line = min(start_line + batch_size - 1, max_lines)


    process_txt_file_range(
        input_file_path=input_file_path,
        output_dir=output_dir,
        start_line=start_line,
        end_line=end_line,
        reference_file_path=reference_file_path
    )



reference_file1 = "/media/njuptsec/PortableSSD/medical_data/apollo/ApolloCorpus/finetuning/zh/train_output.txt"
reference_file2 = "/media/njuptsec/PortableSSD/medical_data/apollo/ApolloCorpus/finetuning/zh/test_output.txt"


process_multiple_ranges(
    input_file_path="/media/njuptsec/PortableSSD/medical_data/apollo/ApolloCorpus/finetuning/zh/train_input.txt",  
    output_dir="/home/njuptsec/model/apollo/results/infer",
    start_from=3001,  
    batch_size=1000,
    max_lines=10000,
    reference_file_path=reference_file1 
)


process_multiple_ranges(
    input_file_path="/media/njuptsec/PortableSSD/medical_data/apollo/ApolloCorpus/finetuning/zh/test_input.txt", 
    output_dir="/home/njuptsec/model/apollo/results/infer/test",
    start_from=1,  
    batch_size=1000,
    max_lines=6000,
    reference_file_path=reference_file2  
)
