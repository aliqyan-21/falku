use std::{error::Error, fs::File, io, time::Duration};

const LL: &str =
    "https://huggingface.co/tiiuae/Falcon-H1-0.5B-Instruct/resolve/main/model.safetensors";

fn main() -> Result<(), Box<dyn Error>> {
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(600))
        .build()?;

    let mut response = client.get(LL).send()?.error_for_status()?;
    let el = response.content_length();

    let mut file = File::create("model.safetensors")?;
    let downloaded = io::copy(&mut response, &mut file)?;

    if let Some(expected) = el {
        if downloaded != expected {
            return Err(
                format!("Incomplete download: got {downloaded}, expected {expected}").into(),
            );
        }
    }
    print!("downloaded {downloaded} bytes in model.safetensors");
    Ok(())
}
