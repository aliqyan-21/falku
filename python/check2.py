import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained("tiiuae/Falcon-H1-0.5B-Instruct")
m = AutoModelForCausalLM.from_pretrained("tiiuae/Falcon-H1-0.5B-Instruct",
dtype=torch.float32)
ids = torch.tensor(tok("why is the sky blue?").input_ids)
L = m.model.layers[0]
x = m.model.embed_tokens(ids) * m.config.embedding_multiplier
h = L.pre_ff_layernorm(x)
print("x", x[0][:5])
print("h", h[0][:5])
print("mlp", L.feed_forward(h)[0][:5])
