#![deny(clippy::unwrap_used)]

use std::io::{self, IsTerminal};
use std::process::ExitCode;

use rivet_cli::Cli;

fn main() -> ExitCode {
    let stdout_terminal = io::stdout().is_terminal();
    let stderr_terminal = io::stderr().is_terminal();
    let cli = match Cli::from_args(std::env::args_os(), stdout_terminal, stderr_terminal) {
        Ok(cli) => cli,
        Err((0, output)) => {
            print!("{output}");
            return ExitCode::SUCCESS;
        }
        Err((status, error)) => {
            eprint!("{error}");
            return ExitCode::from(status as u8);
        }
    };
    match cli.run(None, stdout_terminal) {
        Ok(output) => {
            print!("{output}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprint!("{}", cli.diagnostic(error, stderr_terminal));
            ExitCode::FAILURE
        }
    }
}
