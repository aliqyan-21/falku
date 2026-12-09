pub struct Arg {
    pub download_file: String, // --download | -d <filename>
    pub help: bool,            // --help | -h
    pub outpath: String,       // --out | -o
}

impl Arg {
    fn new() -> Self {
        Arg {
            download_file: String::new(),
            help: false,
            outpath: String::new(),
        }
    }
}

pub fn usage(prog_name: &str) {
    println!("usage: {prog_name} [options] ");
    println!("options:");
    println!("  --download | -d <file> : download <file> from model directory from HF");
    println!("  --help     | -h        : show this help");
}

pub fn parse_cli(argv: impl Iterator<Item = String>) -> Result<Arg, String> {
    let mut arg: Arg = Arg::new();
    let mut argv = argv;
    let mut pos: Vec<String> = Vec::new();

    while let Some(token) = argv.next() {
        match token.as_str() {
            "--download" | "-d" => {
                arg.download_file = argv
                    .next()
                    .ok_or_else(|| format!("missing value for {token}"))?;
            }
            "--help" | "-h" => {
                arg.help = true;
            }
            "--out" | "-o" => {
                arg.outpath = argv
                    .next()
                    .ok_or_else(|| format!("missing value for {token}"))?;
            }
            t if t.starts_with('-') && t.len() > 1 => return Err(format!("unkown option: {t}")),
            _ => pos.push(token),
        }
    }

    Ok(arg)
}
