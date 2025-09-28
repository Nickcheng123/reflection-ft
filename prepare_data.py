import json, os, hashlib, random, argparse, re
from datasets import load_dataset, concatenate_datasets
from utils.formatting import strip_thinking, keep_or_normalize_reflection, make_sft_sample, REF_OPEN, REF_CLOSE

def sha(s): return __import__("hashlib").sha256(s.encode()).hexdigest()

def map_dvi(ex):
    p = ex.get("prompt") or ex.get("question") or ""
    r = ex.get("response") or ""
    r = keep_or_normalize_reflection(strip_thinking(r))
    return {"prompt": p, "response": r}

def map_mahi(ex):
    p = ex.get("prompt") or ex.get("instruction") or ex.get("input") or ""
    r = ex.get("response") or ex.get("output") or ex.get("text") or ""
    r = keep_or_normalize_reflection(strip_thinking(r))
    return {"prompt": p, "response": r}

def map_taur(ex):
    p = ex.get("prompt") or ex.get("instruction") or ex.get("input") or ""
    r = ex.get("response") or ex.get("output") or ""
    r = keep_or_normalize_reflection(strip_thinking(r))
    return {"prompt": p, "response": r}

def extract_reflection_and_final(resp: str):
    refl = ""
    m = re.search(rf"{REF_OPEN}(.*?){REF_CLOSE}", resp, flags=re.DOTALL)
    if m: refl = m.group(1).strip()
    final = re.sub(rf"{REF_OPEN}.*?{REF_CLOSE}", "", resp, flags=re.DOTALL).strip()
    return refl, final

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["full","noref","reflonly"], required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--val_ratio", type=float, default=0.05)
    ap.add_argument("--shuffle_seed", type=int, default=42)
    args = ap.parse_args()

    d1 = load_dataset("dvilasuero/reflection-v1-openai-o-mini-judge", split="train").map(map_dvi)
    d2 = load_dataset("mahiatlinux/Reflection-Dataset-v2", split="train").map(map_mahi)
    d3 = load_dataset("TAUR-dev/SIE_EVAL__Countdown3arg_6-24-25_CoUCF__sft__samples__bf_evaluated", split="train").map(map_taur)

    ds = concatenate_datasets([d1,d2,d3]).shuffle(seed=args.shuffle_seed)

    seen = set()
    rows = []
    for ex in ds:
        h = sha(ex["prompt"])
        if h in seen: continue
        seen.add(h)
        rows.append(ex)

    out = []
    for ex in rows:
        prompt, resp = ex["prompt"], ex["response"]
        reflection, final = extract_reflection_and_final(resp)
        if args.variant == "full":
            target = resp.strip() if resp.strip() else final
            text = make_sft_sample(prompt, target, include_system=True)
        elif args.variant == "noref":
            target = final if final else resp
            text = make_sft_sample(prompt, target, include_system=True)
        else:
            if not reflection:
                continue
            text = make_sft_sample(prompt, f"{REF_OPEN}{reflection}{REF_CLOSE}\n\nNow provide the final corrected answer:", include_system=True)
        out.append({"text": text})

    random.seed(args.shuffle_seed)
    random.shuffle(out)
    n = len(out)
    n_val = max(1, int(n * args.val_ratio))
    val = out[:n_val]; train = out[n_val:]

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "train.jsonl"), "w") as f:
        for r in train: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out_dir, "val.jsonl"), "w") as f:
        for r in val: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out_dir, "data.json.meta"), "w") as f:
        json.dump({"count_train": len(train), "count_val": len(val)}, f, indent=2)

if __name__ == "__main__":
    main()
