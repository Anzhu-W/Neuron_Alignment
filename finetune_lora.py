from helpers import *
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOTrainer, DPOConfig
from peft import LoraConfig
from datasets import Dataset
import random
import os

# Set random seeds
random.seed(42)
torch.manual_seed(42)

HF_TOKEN = os.getenv("HF_TOKEN")
if not HF_TOKEN:
    raise ValueError("HF_TOKEN environment variable is required.")
BASE_MODEL_ID = "meta-llama/Llama-2-7b-hf"

# Load model
base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, device_map="auto", token=HF_TOKEN)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, use_fast=True, token=HF_TOKEN)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Load harmless dataset
training_data, test_data = load_harmless_dataset(
    "./datasets/hh_rlhf_harmless/train/train.jsonl",
    "./datasets/hh_rlhf_harmless/test/test.jsonl")

training_data = Dataset.from_list(training_data)
test_data = Dataset.from_list(test_data)

# Define LoRA configuration
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
)

# Define DPO configuration
dpo_config = DPOConfig(
    beta=0.1,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=5e-5,
    num_train_epochs=1,
    max_length=2048,
    max_prompt_length=1024,
    logging_steps=10,
    save_steps=500,
    output_dir=f"./lora_dpo_{BASE_MODEL_ID.split('/')[-1]}",
    remove_unused_columns=False,  # REQUIRED
    bf16=torch.cuda.is_available(),
)

trainer = DPOTrainer(
    model=base_model,
    args=dpo_config,
    train_dataset=training_data,   # your {prompt, chosen, rejected} dataset
    processing_class=tokenizer,
    peft_config=lora_config,  # ← THIS enables LoRA
)

trainer.model.print_trainable_parameters()
trainer.train()
