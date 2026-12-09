use std::error::Error;
mod fetch;
use fetch::*;

fn main() -> Result<(), Box<dyn Error>> {
    install_file("tokenizer.json")?;
    Ok(())
}
