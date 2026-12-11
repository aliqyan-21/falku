from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("tiiuae/Falcon-H1-0.5B-Instruct")
m = AutoModelForCausalLM.from_pretrained("tiiuae/Falcon-H1-0.5B-Instruct")
ids = tok("why is the sky blue?").input_ids
print(ids)
print(m.model.embed_tokens.weight[ids[0]][:5])
