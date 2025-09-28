import os, json, typer, yaml
from dataclasses import dataclass
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig
from utils.seed import set_seed

app = typer.Typer()

@dataclass
class TrainCfg:
    model_id: str
    seq_len: int
    packing: bool
    lora: dict
    quant: dict
    train: dict

def load_jsonl(path):
    return load_dataset("json", data_files=path, split="train")

@app.command()
def main(
    config: str = typer.Option(..., help="YAML config"),
    data_dir: str = typer.Option(..., help="dir with train.jsonl/val.jsonl"),
    output_dir: str = typer.Option(..., help="where to save adapters")
):
    with open(config) as f:
        cfg = TrainCfg(**yaml.safe_load(f))
    set_seed(cfg.train.get("seed", 42))

    tok = AutoTokenizer.from_pretrained(cfg.model_id, use_fast=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token

    bnb = BitsAndBytesConfig(
        load_in_4bit=cfg.quant["load_in_4bit"],
        bnb_4bit_quant_type=cfg.quant["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=cfg.quant["bnb_4bit_use_double_quant"],
        bnb_4bit_compute_dtype=cfg.quant["bnb_4bit_compute_dtype"]
    )
    base = AutoModelForCausalLM.from_pretrained(cfg.model_id, quantization_config=bnb, device_map="auto")

    lcfg = LoraConfig(
        r=cfg.lora["r"], lora_alpha=cfg.lora["alpha"], lora_dropout=cfg.lora["dropout"],
        target_modules=cfg.lora["target_modules"], task_type="CAUSAL_LM"
    )
    model = get_peft_model(base, lcfg)

    train_ds = load_jsonl(os.path.join(data_dir, "train.jsonl"))
    val_ds   = load_jsonl(os.path.join(data_dir, "val.jsonl"))
    for d in (train_ds, val_ds):
        assert "text" in d.column_names, "Missing 'text' field in dataset."

    sft_args = SFTConfig(
        output_dir=output_dir,
        max_seq_length=cfg.seq_len,
        packing=cfg.packing,
        per_device_train_batch_size=cfg.train["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg.train["gradient_accumulation_steps"],
        learning_rate=cfg.train["learning_rate"],
        lr_scheduler_type=cfg.train["lr_scheduler_type"],
        warmup_ratio=cfg.train["warmup_ratio"],
        num_train_epochs=cfg.train["num_train_epochs"],
        logging_steps=cfg.train["logging_steps"],
        save_steps=cfg.train["save_steps"],
        eval_strategy="steps",
        eval_steps=cfg.train["save_steps"],
        seed=cfg.train["seed"],
        bf16=True
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tok,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=sft_args,
        dataset_text_field="text",
    )
    trainer.train()
    trainer.save_model(output_dir)
    tok.save_pretrained(output_dir)
    with open(os.path.join(output_dir, "train_config_snapshot.json"), "w") as f:
        json.dump(cfg.__dict__, f, indent=2)

if __name__ == "__main__":
    app()
