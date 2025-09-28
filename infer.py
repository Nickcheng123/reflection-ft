import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer, BitsAndBytesConfig
from peft import PeftModel

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--prompt_file", required=True)
args = ap.parse_args()

base_id = "meta-llama/Meta-Llama-3.1-8B-Instruct"
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype="bfloat16")
tok = AutoTokenizer.from_pretrained(base_id, use_fast=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token
base = AutoModelForCausalLM.from_pretrained(base_id, quantization_config=bnb, device_map="auto")
model = PeftModel.from_pretrained(base, args.model)

with open(args.prompt_file) as f:
    prompt = f.read().strip()

streamer = TextStreamer(tok)
inp = tok(prompt, return_tensors="pt").to(model.device)
_ = model.generate(**inp, max_new_tokens=512, do_sample=True, temperature=0.7, top_p=0.9, streamer=streamer)
