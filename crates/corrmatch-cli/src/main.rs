//! JSON-driven command line for corrmatch.

use clap::Parser;
use corrmatch_cli::{run, Config};
use std::error::Error;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use tracing_subscriber::fmt::format::FmtSpan;
use tracing_subscriber::EnvFilter;

const SCHEMA_JSON: &str = include_str!("../config.schema.json");
const EXAMPLE_JSON: &str = include_str!("../config.example.json");

/// Find a template in an image, as described by a JSON file.
#[derive(Parser, Debug)]
#[command(author, version, about)]
struct Cli {
    /// Path to the JSON configuration file.
    #[arg(short, long, value_name = "FILE", default_value = "config.json")]
    config: PathBuf,
    /// Print the JSON schema of the configuration and exit.
    #[arg(long)]
    print_schema: bool,
    /// Print an example configuration and exit.
    #[arg(long)]
    print_example: bool,
    /// Print the duration of each search stage to standard error.
    #[arg(long)]
    trace: bool,
}

fn main() -> ExitCode {
    match execute(&Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn execute(cli: &Cli) -> Result<(), Box<dyn Error>> {
    if cli.print_schema {
        print!("{SCHEMA_JSON}");
        return Ok(());
    }
    if cli.print_example {
        print!("{EXAMPLE_JSON}");
        return Ok(());
    }
    if cli.trace {
        let filter =
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("corrmatch=trace"));
        tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_target(false)
            .with_writer(std::io::stderr)
            .with_span_events(FmtSpan::CLOSE)
            .init();
    }

    let describe = |error: &dyn Error| format!("{}: {error}", cli.config.display());
    let text = fs::read_to_string(&cli.config).map_err(|e| describe(&e))?;
    let config: Config = serde_json::from_str(&text).map_err(|e| describe(&e))?;
    let mut json = serde_json::to_string_pretty(&run(&config)?)?;
    json.push('\n');
    match &config.output_path {
        Some(path) => fs::write(path, json).map_err(|e| format!("{}: {e}", path.display()))?,
        None => print!("{json}"),
    }
    Ok(())
}
