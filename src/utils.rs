pub struct Arg {
    pub command: String,       // download, help
    pub download_file: String, // --download | -d <filename>
    pub outpath: String,       // --out | -o
    pub st_path: String,       // safetensor file path
    pub tk_path: String,       // tokenizer json path
}

impl Arg {
    fn new() -> Self {
        Arg {
            command: String::new(),
            download_file: String::new(),
            outpath: String::new(),
            st_path: String::new(),
            tk_path: String::new(),
        }
    }
}

pub fn usage(prog_name: &str) {
    println!("usage: {prog_name} <command> [options] ");
    println!("commands:");
    println!("  1. download : download <file> from model directory from HF");
    println!("      options:");
    println!("          --file | -f <file> : file name you want to download");
    println!("          --out  | -o <path> : path to where downloaded file is to be saved");
    println!("  2. inspect  : inspect files (if just --st given then safetensor file is inspected");
    println!("                if --tk is also given then tokenizer json file is inspected)");
    println!("      options:");
    println!("          --st <file> : safetensor file path you want to inspect");
    println!("          --tk <file> : tokenizer json file path you want to inspect");
    println!("  3. serve    : serve the model");
    println!("  4. help     : show this help");
}

pub fn parse_cli(argv: impl Iterator<Item = String>) -> Result<Arg, String> {
    let mut arg: Arg = Arg::new();
    let mut argv = argv;
    let mut pos: Vec<String> = Vec::new();

    while let Some(token) = argv.next() {
        match token.as_str() {
            "--file" | "-f" => {
                arg.download_file = argv
                    .next()
                    .ok_or_else(|| format!("missing value for {token}"))?;
            }
            "--out" | "-o" => {
                arg.outpath = argv
                    .next()
                    .ok_or_else(|| format!("missing value for {token}"))?;
            }
            "--st" => {
                arg.st_path = argv
                    .next()
                    .ok_or_else(|| format!("missing value for {token}"))?;
            }
            "--tk" => {
                arg.tk_path = argv
                    .next()
                    .ok_or_else(|| format!("missing value for {token}"))?;
            }
            t if t.starts_with('-') && t.len() > 1 => return Err(format!("unkown option: {t}")),
            _ => pos.push(token),
        }
    }

    if let Some(cmd) = pos.into_iter().next() {
        arg.command = cmd;
    }

    Ok(arg)
}
