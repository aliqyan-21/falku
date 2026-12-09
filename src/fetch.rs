use std::{
    error::Error,
    fs::File,
    io::{self, Read, Write},
    time::Duration,
};

const MODEL_DIR: &str = "https://huggingface.co/tiiuae/Falcon-H1-0.5B-Instruct/resolve/main/";

pub fn install_file(filename: &str, outpath: &str) -> Result<(), Box<dyn Error>> {
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(600))
        .build()?;
    let mut response = client
        .get(format!("{MODEL_DIR}{filename}"))
        .send()?
        .error_for_status()?;

    let total = response.content_length();
    let mut file: File;
    if outpath.is_empty() {
        file = File::create(filename)?;
    } else {
        file = File::create(outpath)?;
    }
    let mut buf = [0u8; 64 * 1024];
    let mut downloaded: u64 = 0;

    loop {
        let n = response.read(&mut buf)?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        downloaded += n as u64;

        match total {
            Some(t) if t > 0 => {
                let pct = (downloaded as f64 / t as f64) * 100.0;
                print!(
                    "\rDownloading: {:.2} / {:.2} MB ({:.1}%)",
                    downloaded as f64 / 1_048_576.0,
                    t as f64 / 1_048_576.0,
                    pct
                );
            }
            _ => print!("\rDownloading: {:.2} MB", downloaded as f64 / 1_048_576.0),
        }
        io::stdout().flush()?;
    }
    file.flush()?;
    println!("\nDone: {downloaded} bytes");
    Ok(())
}
