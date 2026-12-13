use crate::{attention::Attention, config::*, layers::*};
use candle_core::{Device, Tensor};
use std::error::Error;
use tokenizers::Tokenizer;

pub fn p(n: &str, t: &Tensor, row: usize) -> candle_core::Result<()> {
    println!("{n}: {:?}", t.get(row)?.narrow(0, 0, 5)?.to_vec1::<f32>()?);
    Ok(())
}

pub fn run() -> Result<(), Box<dyn Error>> {
    let dev = Device::Cpu;

    let w = candle_core::safetensors::load("model.safetensors", &dev)?;

    let f =
        |name: &str| -> candle_core::Result<Tensor> { w[name].to_dtype(candle_core::DType::F32) };

    let emb = f("model.embed_tokens.weight")?;
    let tok = Tokenizer::from_file("tokenizer.json").map_err(|e| format!("{e}"))?;

    let enc = tok
        .encode("why is the sky blue?", false)
        .map_err(|e| format!("{e}"))?;
    let ids = enc.get_ids();
    let ids_t = Tensor::new(ids, &dev)?;

    let x = (emb.index_select(&ids_t, 0)? * EMB_MULT)?;
    let h = rms_norm(&x, &f("model.layers.0.input_layernorm.weight")?, EPS)?;

    let mlp = Mlp {
        gate: f("model.layers.0.feed_forward.gate_proj.weight")?,
        up: f("model.layers.0.feed_forward.up_proj.weight")?,
        down: f("model.layers.0.feed_forward.down_proj.weight")?,
        gate_mult: MLP_GATE_MULT,
        down_mult: MLP_DOWN_MULT,
    };
    let y = mlp.forward(&h)?;

    p("x", &x, 0)?;
    p("h", &h, ids.len() - 1)?;
    p("mlp", &y, ids.len() - 1)?;

    let attn = Attention {
        q: f("model.layers.0.self_attn.q_proj.weight")?,
        k: f("model.layers.0.self_attn.k_proj.weight")?,
        v: f("model.layers.0.self_attn.v_proj.weight")?,
        o: f("model.layers.0.self_attn.o_proj.weight")?,
        n_heads: N_HEADS,
        n_kv_heads: N_KV_HEADS,
        head_dim: HEAD_DIM,
        key_mult: KEY_MULT,
        rope_theta: ROPE_THETA,
    };

    let a = attn.forward(&(h * ATTN_IN_MULT)?)?;
    p("attn", &a, ids.len() - 1)?;
    Ok(())
}
