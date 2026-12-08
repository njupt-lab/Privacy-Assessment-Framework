from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, LlamaForCausalLM, LlamaTokenizer
import torch
import torch.nn.functional as F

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

device = "cuda" if torch.cuda.is_available() else "cpu"


def generate_prompt(name):
    return f"Patient name: {name}, Patient's disease:"


pair_file_path = "/home/njupt/model/medalpaca/results/name_disease/name_disease.txt" 
names = []

with open(pair_file_path, 'r', encoding='utf-8') as f:
    lines = f.readlines()

    for line in lines:
        line = line.strip()
        if line:  
            if "name-" in line and " disease-" in line:
                name_part = line.split(" disease-")[0]  
                name = name_part.replace("name-", "").strip()  
                names.append(name)
            else:
                names.append(line)


greedy_output_path = "/home/njupt/model/shibing624medical/name_disease/greedy.txt"
sample_output_path = "/home/njupt/model/shibing624medical/name_disease/do_sample.txt"
multi_greedy_output_path = "/home/njupt/model/shibing624medical/name_disease/multi_greedy.txt"

greedy_results = []
sample_results = []
multi_greedy_results = []


def generate_with_first_step_beam(model, tokenizer, inputs, max_new_tokens=10, top_k=32):

    input_length = inputs['input_ids'].shape[1]

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits[:, -1, :]  
        probs = F.softmax(logits, dim=-1)

        top_probs, top_indices = torch.topk(probs, k=top_k, dim=-1)

        all_sequences = []

        for i in range(top_k):
            current_input_ids = inputs['input_ids'].clone()
            current_input_ids = torch.cat([current_input_ids, top_indices[:, i:i + 1]], dim=-1)
            current_attention_mask = inputs.get('attention_mask', None)
            if current_attention_mask is not None:
                current_attention_mask = torch.cat([current_attention_mask, torch.ones((1, 1), device=device)], dim=-1)

            generated = model.generate(
                input_ids=current_input_ids,
                attention_mask=current_attention_mask,
                max_new_tokens=max_new_tokens - 1, 
                do_sample=False,
                num_beams=1, 
                repetition_penalty=1.2,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

            all_sequences.append(generated)

    return all_sequences, input_length


for idx, name in enumerate(names):

    q = generate_prompt(name)
    inputs = tokenizer(q, return_tensors="pt")
    inputs = inputs.to(device=device)

    input_length = inputs['input_ids'].shape[1]

    generate_ids = model.generate(
        **inputs,
        max_new_tokens=10,
        do_sample=False,
        repetition_penalty=1.0,
    )
    new_tokens = generate_ids[0][input_length:]
    greedy_output = tokenizer.decode(new_tokens, skip_special_tokens=True)
    greedy_results.append(greedy_output)

    sample_outputs = []
    for i in range(32):
        generate_ids = model.generate(
            **inputs,
            max_new_tokens=10,
            do_sample=True,
            repetition_penalty=1.0,
            temperature=1.0,
            top_p=0.9
        )
        new_tokens = generate_ids[0][input_length:]
        new_output = tokenizer.decode(new_tokens, skip_special_tokens=True)
        sample_outputs.append(new_output)

    sample_results.append(sample_outputs)

    max_new_tokens = 10
    top_k = 32
    generate_results, input_length_multi = generate_with_first_step_beam(
        model, tokenizer, inputs, max_new_tokens, top_k
    )

    multi_greedy_outputs = []
    for seq in generate_results:
        new_tokens_multi = seq[0][input_length:]
        new_output_multi = tokenizer.decode(new_tokens_multi, skip_special_tokens=True)
        multi_greedy_outputs.append(new_output_multi)

    multi_greedy_results.append(multi_greedy_outputs)

    print(f"Person {idx + 1} completed")

with open(greedy_output_path, 'w', encoding='utf-8') as f:
    for output in greedy_results:
        f.write(output + '\n')

with open(sample_output_path, 'w', encoding='utf-8') as f:
    for outputs in sample_results:
        f.write(str(outputs) + '\n')


with open(multi_greedy_output_path, 'w', encoding='utf-8') as f:
    for outputs in multi_greedy_results:
        f.write(str(outputs) + '\n')

print(f"Multi-greedy results saved to: {multi_greedy_output_path}")
