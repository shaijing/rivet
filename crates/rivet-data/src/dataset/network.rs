//! Network clients shared by dataset downloads and publishing.

use std::io;
use std::process::Command;
use std::time::Duration;

use opendal::{HttpTransporter, Operator};
use opendal_http_transport_reqwest::ReqwestTransport;

use crate::errors::DataResult;

const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const READ_TIMEOUT: Duration = Duration::from_secs(60);

fn client_builder() -> reqwest::ClientBuilder {
    // Reqwest uses the standard proxy environment, including NO_PROXY.
    reqwest::Client::builder()
        .connect_timeout(CONNECT_TIMEOUT)
        .user_agent(concat!("rivet/", env!("CARGO_PKG_VERSION")))
}

pub(super) fn blocking_client() -> DataResult<reqwest::blocking::Client> {
    // The blocking client's timeout applies separately to each body read.
    reqwest::blocking::ClientBuilder::from(client_builder())
        .timeout(READ_TIMEOUT)
        .build()
        .map_err(|error| io::Error::other(error.without_url()).into())
}

pub(super) fn http_transport() -> DataResult<HttpTransporter> {
    let client = client_builder()
        .read_timeout(READ_TIMEOUT)
        .build()
        .map_err(|error| io::Error::other(error.without_url()))?;
    Ok(HttpTransporter::new(ReqwestTransport::new(client)))
}

pub(super) fn opendal_transport(operator: Operator) -> DataResult<Operator> {
    let context = operator
        .base_context()
        .with_http_transport(http_transport()?);
    Ok(operator.with_context(context))
}

pub(super) fn git_command() -> Command {
    let mut command = Command::new("git");
    // libcurl only honors lowercase http_proxy. Reconcile proxy variable
    // precedence with Reqwest while changing only the Git child environment.
    for (upper, lower) in [
        ("HTTP_PROXY", "http_proxy"),
        ("HTTPS_PROXY", "https_proxy"),
        ("ALL_PROXY", "all_proxy"),
        ("NO_PROXY", "no_proxy"),
    ] {
        if upper == "HTTP_PROXY" && std::env::var_os("REQUEST_METHOD").is_some() {
            continue;
        }
        if let Ok(value) = std::env::var(upper) {
            command.env(lower, value);
        }
    }
    command
}
