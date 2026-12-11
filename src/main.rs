mod cmd_center;
mod config;
mod fetch;
mod inspect;
mod layers;
mod utils;

use candle_core::{Device, Tensor};
use cmd_center::dispatch_commands;
use std::error::Error;
use tokenizers::Tokenizer;

use crate::{config::*, layers::*};

fn main() -> Result<(), Box<dyn Error>> {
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
    let h = rms_norm(&x, &f("model.layers.0.pre_ff_layernorm.weight")?, EPS)?;

    let mlp = Mlp {
        gate: f("model.layers.0.feed_forward.gate_proj.weight")?,
        up: f("model.layers.0.feed_forward.up_proj.weight")?,
        down: f("model.layers.0.feed_forward.down_proj.weight")?,
        gate_mult: MLP_GATE_MULT,
        down_mult: MLP_DOWN_MULT,
    };
    let y = mlp.forward(&h)?;

    println!("x: {:?}", x.get(0)?.narrow(0, 0, 5)?.to_vec1::<f32>()?);
    println!("h: {:?}", h.get(0)?.narrow(0, 0, 5)?.to_vec1::<f32>()?);
    println!("mlp: {:?}", y.get(0)?.narrow(0, 0, 5)?.to_vec1::<f32>()?);

    dispatch_commands()?;
    Ok(())
}
