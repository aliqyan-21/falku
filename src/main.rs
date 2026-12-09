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

    match arg.command.as_str() {
        "download" => {
            if arg.download_file.is_empty() {
                return Err("missing --file | -f <name> for download".into());
            }
            if !arg.download_file.is_empty() {
                install_file(arg.download_file.as_str(), arg.outpath.as_str())?;
            }
        }
        "help" => usage(&prog),
        "" => return Err("missing command (try help)".into()),
        other => return Err(format!("unknown command: {other} (try help)").into()),
    }

    Ok(())
}
