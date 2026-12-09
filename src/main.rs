use std::{error::Error, fs, time::Duration};

const LL: &str =
    "https://huggingface.co/tiiuae/Falcon-H1-0.5B-Instruct/resolve/main/model.safetensors";

fn main() -> Result<(), Box<dyn Error>> {
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(300))
        .build()?;

    let bytes = client.get(LL).send()?.error_for_status()?.bytes()?;

    fs::write("model.safetensors", &bytes)?;
    print!("saved {x} bytes in model.safetensors", x = bytes.len());
    Ok(())
}
