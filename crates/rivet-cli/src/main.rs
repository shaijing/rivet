use std::io::IsTerminal;
use std::process::ExitCode;

use clap::Parser;
use rivet_cli::{Cli, use_color};

fn main() -> ExitCode {
    match Cli::parse().run(None, use_color(std::io::stdout().is_terminal())) {
        Ok(output) => {
            print!("{output}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("rivet: {error}");
            ExitCode::FAILURE
        }
    }
}
