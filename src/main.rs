mod cmd_center;
mod config;
mod falcon;
mod fetch;
mod inspect;
mod layers;
mod utils;
mod attention;

use cmd_center::dispatch_commands;
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    dispatch_commands()?;
    Ok(())
}
