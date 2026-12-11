use candle_core::{Device, Tensor, safetensors};
use std::error::Error;
use tokenizers::Tokenizer;

pub fn inspect_safetensor(filepath: &str) -> Result<(), Box<dyn Error>> {
    let device = candle_core::Device::Cpu;
    let st = safetensors::load(filepath, &device)?;

    let mut names: Vec<_> = st.keys().collect();
    names.sort();

    for name in names {
        let t = &st[name];
        println!("{name}: {:?} {:?}", t.shape(), t.dtype());
    }
    Ok(())
}

pub fn inspect_tokenizer(st_path: &str, tk_path: &str) -> Result<(), Box<dyn Error>> {
    let dev = Device::Cpu;

    let w = candle_core::safetensors::load(&st_path, &dev)?;
    let emb = w["model.embed_tokens.weight"].to_dtype(candle_core::DType::F32)?;

    let tok = Tokenizer::from_file(&tk_path).map_err(|e| format!("{e}"))?;
    let enc = tok
        .encode("why is the sky blue?", false)
        .map_err(|e| format!("{e}"))?;
    let ids = enc.get_ids();
    println!("ids: {:?}", ids);
    let dec = tok.decode(&ids, false).map_err(|e| format!("{e}"))?;
    println!("decode ids: {:?}", dec);

    let ids_t = Tensor::new(ids, &dev)?;
    let x = emb.index_select(&ids_t, 0)?;
    println!("shape: {:?}", x.shape());
    println!(
        "row 0, 5 vals: {:?}",
        x.get(0)?.narrow(0, 0, 5)?.to_vec1::<f32>()?
    );
    Ok(())
}
