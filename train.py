import os
import argparse
from datasets import load_dataset
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig




def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="mistralai/Mistral-7B-v0.1")
    p.add_argument("--dataset", type=str, default="HuggingFaceH4/ultrachat_200k")
    p.add_argument("--split", type=str, default="train_sft")
    p.add_argument("--max_samples", type=int, default=60000)   # keep it fast
    p.add_argument("--max_seq_len", type=int, default=1024)
    p.add_argument("--out", type=str, default="./mistral7b-ultrachat-qlora")
    return p.parse_args()

def ultrachat_to_text(example, tokenizer):
    # 1) find messages
    msgs = None
    for k in ["messages", "conversations", "conversation"]:
        if k in example:
            msgs = example[k]
            break
    if msgs is None:
        if "prompt" in example and "response" in example:
            msgs = [{"role": "user", "content": example["prompt"]},
                    {"role": "assistant", "content": example["response"]}]
        else:
            raise ValueError(f"Can't find messages in keys: {list(example.keys())}")

    # 2) normalize roles + content
    norm = []
    for m in msgs:
        role = m.get("role") or m.get("from") or m.get("speaker")
        content = m.get("content") or m.get("value") or m.get("text")
        if role is None or content is None:
            continue
        if role in ["human", "user"]:
            role = "user"
        elif role in ["gpt", "assistant", "bot"]:
            role = "assistant"
        norm.append({"role": role, "content": content.strip()})

    # 3) build Mistral Instruct-style text:
    # <s>[INST] user [/INST] assistant</s> repeated for each turn pair
    # We only keep complete user->assistant pairs.
    pieces = []
    i = 0
    while i < len(norm) - 1:
        if norm[i]["role"] != "user":
            i += 1
            continue
        if norm[i+1]["role"] != "assistant":
            i += 1
            continue

        user = norm[i]["content"]
        assistant = norm[i+1]["content"]

        pieces.append(f"<s>[INST] {user} [/INST] {assistant}</s>")
        i += 2

    # If nothing usable, return empty string (dataset.map will keep it; you can filter later)
    return {"text": "\n".join(pieces)}

def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    # 4-bit quant config (QLoRA)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    # Mistral often has no pad token; set it to eos for batching
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_config,
        device_map={"": local_rank},
        torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False  # important for training

    # Prepare for k-bit + add LoRA
    model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora)
    ds = load_dataset(args.dataset, split=args.split) 
    if args.max_samples and args.max_samples < len(ds): 
        ds = ds.shuffle(seed=42).select(range(args.max_samples))
    # Map to "text" column
    ds = ds.map(lambda ex: ultrachat_to_text(ex, tokenizer), remove_columns=ds.column_names)
    ds = ds.filter(lambda ex: ex["text"] is not None and len(ex["text"]) > 0)

    
    sft_args = SFTConfig(
        output_dir=args.out,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=32,
        num_train_epochs=1,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=20,
        save_steps=500,
        save_total_limit=2,
        fp16=False,
        bf16=True,
        optim="paged_adamw_8bit",
        max_length=args.max_seq_len,   # NOTE: max_length (not max_seq_length)
        packing=True,
        report_to="none",
        ddp_find_unused_parameters=False,
    )
    
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=ds,
        args=sft_args
    )

    trainer.train()
    trainer.model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)

    print(f"\nSaved LoRA adapters to: {args.out}\n")

if __name__ == "__main__":
    main()

