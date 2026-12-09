use std::error::Error;
mod fetch;
use fetch::*;
mod utils;
use utils::*;

fn main() -> Result<(), Box<dyn Error>> {
    let arg = parse_cli(std::env::args().skip(1))?;
    let prog = std::env::args()
        .next()
        .unwrap_or_else(|| "falku".to_string());

    if !arg.download_file.is_empty() {
        install_file(arg.download_file.as_str(), arg.outpath.as_str())?;
    } else if arg.help {
        usage(&prog);
    }

    Ok(())
}
