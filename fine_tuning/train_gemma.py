import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    pipeline
)
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

def train_gemma():
    model_id = "google/gemma-3-270m" 
    dataset_path = "/Users/hnai/Downloads/rag-and-fine-tuning-with-profile-of-ruthran-raghavan/fine_tuning/training_data.json"

    # 1. Load Dataset
    dataset = load_dataset("json", data_files=dataset_path, split="train")

    # 2. Load Tokenizer & Model optimized for Apple Silicon (MPS)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token

    # Optimized for M4 Pro with 128GB Unified Memory:
    # We use bfloat16 and 'mps' device directly
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16 if torch.backends.mps.is_available() else torch.float32,
        device_map="auto" 
    )

    # 3. LoRA Configuration
    lora_config = LoraConfig(
        r=16, 
        lora_alpha=32,
        target_modules=["q_proj", "o_proj", "k_proj", "v_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
        bias="none"
    )

    # 4. SFT Configuration optimized for Apple Silicon
    sft_config = SFTConfig(
        output_dir="./gemma_finetuned",
        per_device_train_batch_size=4, 
        gradient_accumulation_steps=2,
        learning_rate=1e-4,
        max_steps=100,
        logging_steps=10,
        save_steps=50,
        bf16=True if torch.backends.mps.is_available() else False,
        optim="adamw_torch",
        gradient_checkpointing=True,
        max_length=512, # In newer trl SFTConfig uses max_length
        dataset_text_field="text", 
    )

    # 5. SFT Trainer
    def formatting_prompts_func(example):
        return f"### Instruction: {example['instruction']}\n### Context: {example['context']}\n### Response: {example['response']}"

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=lora_config,
        formatting_func=formatting_prompts_func,
        args=sft_config,
        processing_class=tokenizer, 
    )

    print("Starting fine-tuning...")
    trainer.train()
    trainer.save_model("./gemma_finetuned_final")
    print("Fine-tuning complete. Model saved to ./gemma_finetuned_final")

if __name__ == "__main__":
    train_gemma()
