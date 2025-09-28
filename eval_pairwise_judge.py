import json, os, argparse, re
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from tqdm import tqdm

RUBRIC = \"\"\"You are a strict judge. Score Answer A vs Answer B on:
1) Correctness (factual/logic)
2) Use of reflection (did it identify and fix mistakes?)
3) Finality (gives a clear final answer)

Return only 'A', 'B', or 'TIE'.\"\"\"

PROMPT_TMPL = \"\"\"{rubric}

[Question]
{q}

[Answer A]
{a}

[Answer B]
{b}

Which is better?\"\"\"

def load_adapter(base_id, adapter_dir):
    tok = AutoTokenizer.from_pretrained(base_id, use_fast=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(base_id, device_map="auto")
    return tok, PeftModel.from_pretrained(base, adapter_dir)

def gen(model, tok, prompt, max_new=256):
    inp = tok(prompt, return_tensors="pt").to(model.device)
    out = model.generate(**inp, max_new_tokens=max_new, temperature=0.0, do_sample=False)
    txt = tok.decode(out[0], skip_special_tokens=True)
    return txt[len(prompt):]

def extract_choice(text: str):
    m = re.search(r\"\\b(A|B|TIE)\\b\", text.strip().upper())
    return m.group(1) if m else "TIE"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand_a", required=True)
    ap.add_argument("--cand_b", required=True)
    ap.add_argument("--eval_split", required=True)  # val.jsonl from prepared data
    ap.add_argument("--judge_model", default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base_id = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    tokA, modA = load_adapter(base_id, args.cand_a)
    tokB, modB = load_adapter(base_id, args.cand_b)

    judge_tok = AutoTokenizer.from_pretrained(args.judge_model, use_fast=True)
    judge = AutoModelForCausalLM.from_pretrained(args.judge_model, device_map="auto")

    val = load_dataset("json", data_files=args.eval_split, split="train")

    results = {"wins_A":0,"wins_B":0,"ties":0,"n":0}
    rows = []
    for ex in tqdm(val):
        text = ex["text"]
        # try to extract the 'User: ...' prompt portion robustly
        if "User:" in text and "Assistant:" in text:
            q = text.split("User:",1)[-1].split("Assistant:",1)[0].strip()
        else:
            q = text.strip()

        prompt = f"User: {q}\nAssistant:"
        a_txt = gen(modA, tokA, prompt)
        b_txt = gen(modB, tokB, prompt)

        judge_prompt = PROMPT_TMPL.format(rubric=RUBRIC, q=q, a=a_txt, b=b_txt)
        j_inp = judge_tok(judge_prompt, return_tensors="pt").to(judge.device)
        j_out = judge.generate(**j_inp, max_new_tokens=64, temperature=0.0, do_sample=False)
        j_txt = judge_tok.decode(j_out[0], skip_special_tokens=True)
        choice = extract_choice(j_txt)

        results["n"] += 1
        if choice == "A": results["wins_A"] += 1
        elif choice == "B": results["wins_B"] += 1
        else: results["ties"] += 1

        rows.append({"q": q, "a": a_txt, "b": b_txt, "judge_raw": j_txt, "choice": choice})

    with open(args.out, "w") as f:
        json.dump({"summary": results, "rows": rows}, f, indent=2)

    print(results)

if __name__ == "__main__":
    main()
