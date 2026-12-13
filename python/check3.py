import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("tiiuae/Falcon-H1-0.5B-Instruct")
m = AutoModelForCausalLM.from_pretrained(
    "tiiuae/Falcon-H1-0.5B-Instruct", dtype=torch.float32
)
ids = torch.tensor([tok("why is the sky blue?").input_ids])
cap = {}
L = m.model.layers[0]


def attn_hook(mod, args, kwargs, out):
    cap["attn"] = out[0] if isinstance(out, tuple) else out


L.self_attn.register_forward_hook(attn_hook, with_kwargs=True)
L.input_layernorm.register_forward_hook(lambda mod, a, out: cap.__setitem__("h", out))
with torch.no_grad():
    m(ids)
print("h ", cap["h"][0][-1][:5])
print("attn", cap["attn"][0][-1][:5])
