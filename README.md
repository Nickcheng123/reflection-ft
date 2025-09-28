# Reflection Fine-Tuning (TRL + PEFT on RunPod)

This repo fine-tunes an 8B instruct model with **QLoRA** on reflection datasets:
- `dvilasuero/reflection-v1-openai-o-mini-judge`
- `mahiatlinux/Reflection-Dataset-v2`
- `TAUR-dev/SIE_EVAL__Countdown3arg_6-24-25_CoUCF__sft__samples__bf_evaluated`

It creates three variants for ablation:
1) **full**: keep `<reflection>` + final answer
2) **noref**: strip reflective text; keep only final answer
3) **reflonly**: keep reflection; append instruction to produce the final answer

## 0) Pod setup (RunPod)
- Launch a **Pod** with ≥24 GB VRAM (A10, L4, 3090, A5000, A40, A100, etc.)
- Choose a PyTorch + CUDA image (e.g., RunPod PyTorch 2.2 + CUDA 12)
- In the pod terminal:
```bash
cd /workspace
git clone https://github.com/<your-username>/reflection-ft.git
cd reflection-ft
pip install -r requirements.txt
```

## 1) Prepare data
```bash
python scripts/prepare_data.py --variant full     --out_dir /workspace/data/full     --val_ratio 0.05
python scripts/prepare_data.py --variant noref    --out_dir /workspace/data/noref    --val_ratio 0.05
python scripts/prepare_data.py --variant reflonly --out_dir /workspace/data/reflonly --val_ratio 0.05
```

## 2) Train
Pick a config by VRAM:
- 24 GB: `configs/train_8b_24gb.yaml`
- 48 GB: `configs/train_8b_48gb.yaml`

```bash
python scripts/train.py --config configs/train_8b_24gb.yaml --data_dir /workspace/data/full --output_dir /workspace/outputs/full_llama31_8b_qlora
python scripts/train.py --config configs/train_8b_24gb.yaml --data_dir /workspace/data/noref --output_dir /workspace/outputs/noref_llama31_8b_qlora
python scripts/train.py --config configs/train_8b_24gb.yaml --data_dir /workspace/data/reflonly --output_dir /workspace/outputs/reflonly_llama31_8b_qlora
```

## 3) Inference
```bash
python scripts/infer.py --model /workspace/outputs/full_llama31_8b_qlora --prompt_file prompts/sft_input.txt
```

## 4) Pairwise Judge Evaluation
```bash
python scripts/eval_pairwise_judge.py   --cand_a /workspace/outputs/full_llama31_8b_qlora   --cand_b /workspace/outputs/noref_llama31_8b_qlora   --eval_split /workspace/data/full/val.jsonl   --out /workspace/eval/full_vs_noref.json
```

## Repro in paper
- Base: `meta-llama/Meta-Llama-3.1-8B-Instruct`
- QLoRA: 4-bit nf4 + double quant; LoRA r=16, α=32, dropout=0.05; targets q/k/v/o + up/down/gate
- Seq Len 4096, packing on; LR 2e-4; cosine; warmup 3%; epochs 2; seed 42
- Datasets frozen on retrieval date; SHA of prepared shards saved in `data.json.meta`
- Prompting format in `utils/formatting.py`, judge rubric in `prompts/judge_rubric.md`
