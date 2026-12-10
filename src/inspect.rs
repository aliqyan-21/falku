use candle_core::safetensors;
use std::error::Error;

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
