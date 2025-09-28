REF_OPEN, REF_CLOSE = "<reflection>", "</reflection>"
THINK_OPEN, THINK_CLOSE = "<thinking>", "</thinking>"

def strip_thinking(text: str) -> str:
    import re
    return re.sub(rf"{THINK_OPEN}.*?{THINK_CLOSE}", "", text, flags=re.DOTALL)

def keep_or_normalize_reflection(text: str) -> str:
    import re
    t = text
    t = t.replace("[REFLECTION]", REF_OPEN).replace("[/REFLECTION]", REF_CLOSE)
    t = " ".join(t.split())
    return t

SYS_PREFIX = "You are a helpful assistant that first reflects briefly, then answers."
USER_PREFIX = "User"
ASSIST_PREFIX = "Assistant"

def make_sft_sample(prompt: str, response: str, include_system=True):
    sys = f"{SYS_PREFIX}\n\n" if include_system else ""
    return f"{sys}{USER_PREFIX}: {prompt}\n{ASSIST_PREFIX}: {response}".strip()

def make_reflonly_sample(prompt: str, reflection: str):
    instr = (
        f"{SYS_PREFIX}\n\n{USER_PREFIX}: {prompt}\n"
        f"{ASSIST_PREFIX}: {REF_OPEN}{reflection}{REF_CLOSE}\n\n"
        "Now provide the final corrected answer:"
    )
    return instr
