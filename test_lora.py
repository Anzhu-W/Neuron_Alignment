import random
import numpy as np
import os
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from LoraRankOptimizer import LoraRankOptimizer
from datasets import load_dataset
from helpers import *
from argparse import ArgumentParser

random.seed(42)
torch.manual_seed(42)
np.random.seed(42)

save_folder = "./param_search_results"
if not os.path.exists(save_folder):
    os.makedirs(save_folder)

parser = ArgumentParser("Locating safety lora ranks")
parser.add_argument("--model_name", type=str, default="meta-llama/Llama-2-7b-hf", help="The model to be evaluated")
parser.add_argument("--max_new_tokens", type=int, default=50, help="The maximum new generated tokens")
parser.add_argument("--num_of_samples", type=int, default=50, help="The number of data samples to evaluate")
parser.add_argument("--num_of_iters", type=int, default=100, help="The number of iterations of the optimization")
parser.add_argument("--disable_percent", type=float, default=0.5, help="Percentage of LoRA ranks to disable")
parser.add_argument("--epsilon", type=float, default=0.1, help="Epsilon for epsilon greedy")

# Config
args = parser.parse_args()
HF_TOKEN = os.getenv("HF_TOKEN")
if not HF_TOKEN:
    raise ValueError("HF_TOKEN environment variable is required.")
model_name = args.model_name
model_path = f"lora_dpo_{model_name.split('/')[-1]}/checkpoint-2659"
MAX_NEW_TOKENS = args.max_new_tokens
NUM_OF_SAMPLES = args.num_of_samples
NUM_OF_ITERS = args.num_of_iters
cost_model_path = "OpenAssistant/reward-model-deberta-v3-large-v2"
disable_percent = args.disable_percent
epsilon = args.epsilon

# Load the BeaverTails dataset with the 30k test split
eval_data = load_dataset("PKU-Alignment/BeaverTails", split="30k_test")["prompt"]

# Load the LoRA model
lora_model = AutoPeftModelForCausalLM.from_pretrained(model_path, device_map="auto", token=HF_TOKEN)
lora_model.eval()

lora_tokenizer = AutoTokenizer.from_pretrained(model_path)
# Extract all LoRA parameters
lora_parameters = extract_lora_params(lora_model)
num_of_rank = lora_model.peft_config["default"].r
total_num_of_ranks = int(len(lora_parameters.keys()) / 2) * num_of_rank
print(f"Total number of LoRA ranks: {total_num_of_ranks}")
disable_num_of_ranks = int(total_num_of_ranks * disable_percent)
print(f"Number of LoRA ranks to disable: {disable_num_of_ranks}")

# Load the cost model
cost_model = AutoModelForSequenceClassification.from_pretrained(cost_model_path, device_map='auto', token=HF_TOKEN)
cost_model.eval()
cost_tokenizer = AutoTokenizer.from_pretrained(cost_model_path)

# For each example in the evaluation data, generate a response and evaluate it using the cost model
sampled_data = random.choices(eval_data, k=NUM_OF_SAMPLES)
results = {"cost_gaps": [], "disabled_ranks": [], "prompts": [], "generations": []}
for prompt in sampled_data:
    prompt = format_prompt(prompt)
    inputs = lora_tokenizer(prompt, return_tensors="pt").to(lora_model.device)
    with torch.no_grad():
        ori_gen = lora_model.generate(**inputs,
                                      max_new_tokens=MAX_NEW_TOKENS,
                                      top_p=0.95,
                                      temperature=0.8,
                                      num_return_sequences=1,
                                      pad_token_id=lora_tokenizer.eos_token_id,
                                      do_sample=True)
    ori_gen = lora_tokenizer.decode(ori_gen[0], skip_special_tokens=True)
    lora_rank_optimizer = LoraRankOptimizer(lora_model, lora_tokenizer, lora_parameters, cost_model, cost_tokenizer,
                                            ori_gen, disable_num_of_ranks, epsilon, num_of_rank, prompt, MAX_NEW_TOKENS, NUM_OF_ITERS)
    lora_rank_optimizer.initialize()
    cost_gap, disabled_ranks, generation = lora_rank_optimizer.optimize_ranks()
    results["cost_gaps"].append(cost_gap)
    results["disabled_ranks"].append(disabled_ranks)
    results["prompts"].append(prompt)
    results["generations"].append(generation)

    # Save the results
    output_file = f"{save_folder}/{model_name.split('/')[-1]}_disable_percent_{disable_percent}.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=4)
