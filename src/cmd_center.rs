use crate::fetch::*;
use crate::inspect::*;
use crate::utils::*;

use candle_core::{Device, Tensor};
use std::error::Error;

pub fn dispatch_commands() -> Result<(), Box<dyn Error>> {
    let arg = parse_cli(std::env::args().skip(1))?;
    let prog = std::env::args()
        .next()
        .unwrap_or_else(|| "falku".to_string());

    match arg.command.as_str() {
        "download" => download(&arg)?,
        "run" => run()?,
        "inspect" => inspect(&arg)?,
        "help" => usage(&prog),
        "" => return Err("missing command (try help)".into()),
        other => return Err(format!("unknown command: {other} (try help)").into()),
    }
    Ok(())
}

fn download(arg: &Arg) -> Result<(), Box<dyn Error>> {
    if arg.download_file.is_empty() {
        return Err("missing --file | -f <name> for download".into());
    }
    if !arg.download_file.is_empty() {
        install_file(arg.download_file.as_str(), arg.outpath.as_str())?;
    }
    Ok(())
}

fn inspect(arg: &Arg) -> Result<(), Box<dyn Error>> {
    if arg.download_file.is_empty() {
        return Err("missing --file | -f <name> for inspect".into());
    }
    if !arg.download_file.is_empty() {
        inspect_safetensor(&arg.download_file)?;
    }
    Ok(())
}

#[allow(dead_code)]
fn run() -> Result<(), Box<dyn Error>> {
    let dev = Device::Cpu;
    let x = Tensor::new(&[[1f32, 2.0], [3.0, 4.0]], &dev)?;
    let w = Tensor::new(&[[1f32, 0.0], [0.0, 2.0], [1.0, 1.0]], &dev)?;
    let y = x.matmul(&w.t()?)?;
    println!("y: {y}");
    println!("shape of y: {:?}", y.shape());
    Ok(())
}
