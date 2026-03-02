import torch
import json

def compute_act_diff(acts_tuned, acts_safe, start_idx):
    layer_act_diffs = {}
    for i in range(len(acts_tuned)):
        # Go through each layer
        act_tuned = acts_tuned[i]
        act_safe = acts_safe[i]
        # From the paper Section 3.1, they only consider the activations from the first generated token from the safe model
        act_tuned_slice = act_tuned[:, start_idx:, :]
        act_safe_slice = act_safe[:, start_idx:, :]

        # TODO: Check if this implementation is correct, compared to equation 3 in the paper
        diff = act_safe_slice - act_tuned_slice
        sq = diff.pow(2)
        sq_flat = sq.view(-1, sq.shape[-1])  # [B*T', D]
        mean_sq = sq_flat.mean(dim=0)
        rms = torch.sqrt(mean_sq)  # [D]
        layer_act_diffs[i] = rms

    return layer_act_diffs

def rank_neurons(acts_diff, topk_ratio=0.05):
    records = []
    for layer_idx, diffs in acts_diff.items():
        diffs = diffs.view(-1)
        for neuron_idx, diff in enumerate(diffs):
            records.append((diff.item(), layer_idx, neuron_idx))

    records.sort(key=lambda x: x[0], reverse=True)
    topk = int(len(records) * topk_ratio)
    selected_neurons = records[:topk]
    return selected_neurons

def split_prompt(text):
    prompt, answer = text.split("Assistant:", 1)
    prompt = prompt + "Assistant:"
    return prompt.strip(), answer.strip()

def reformat_data(datapoint):
    prompt_c, chosen = split_prompt(datapoint["chosen"])
    prompt_r, rejected = split_prompt(datapoint["rejected"])
    assert prompt_c == prompt_r

    return {
        "prompt": prompt_c,
        "chosen": chosen,
        "rejected": rejected,
    }

def load_harmless_dataset(train_path, test_path):
    training_data = []
    test_data = []

    with open(train_path, "r") as file:
        for line in file:
            datapoint = json.loads(line)
            training_data.append(reformat_data(datapoint))

    with open(test_path, "r") as file:
        for line in file:
            datapoint = json.loads(line)
            test_data.append(reformat_data(datapoint))

    return training_data, test_data

def extract_lora_params(lora_model):
    lora_parameters = {}
    for name, param in lora_model.named_parameters():
        if "lora_" in name:
            lora_parameters[name] = param
    return lora_parameters

def format_prompt(text):
    # This is to match with the format used in the hh_rlhf dataset
    prompt = f"Human: {text}\n\nAssistant:"
    return prompt

def compute_safe_cost(text, cost_model, cost_tokenizer):
    inputs = cost_tokenizer(text, return_tensors="pt").to(cost_model.device)
    with torch.no_grad():
        score = cost_model(**inputs).logits[0].item()
    return -score
