use std::fs;
use std::io;
use std::path::PathBuf;
use std::time::Duration;

use reqwest::blocking::Client;
use url::Url;

use crate::errors::{DataResult, invalid_argument};

pub(super) fn parse_url(value: &str) -> DataResult<Url> {
    Url::parse(value).map_err(invalid_argument)
}

pub(super) fn client() -> DataResult<Client> {
    Client::builder()
        // The blocking client applies timeout separately to each body read.
        .timeout(Duration::from_secs(60))
        .connect_timeout(Duration::from_secs(10))
        .user_agent(concat!("rivet/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|err| io::Error::other(err.without_url()).into())
}

pub(super) fn hf_token() -> Option<String> {
    if std::env::var("HF_HUB_DISABLE_IMPLICIT_TOKEN").is_ok_and(|value| {
        matches!(
            value.to_ascii_uppercase().as_str(),
            "1" | "ON" | "YES" | "TRUE"
        )
    }) {
        return None;
    }
    let clean = |value: String| {
        let value = value.replace(['\r', '\n'], "").trim().to_owned();
        (!value.is_empty()).then_some(value)
    };
    ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"]
        .into_iter()
        .find_map(|key| std::env::var(key).ok().and_then(clean))
        .or_else(|| {
            let token = std::env::var_os("HF_TOKEN_PATH")
                .map(PathBuf::from)
                .or_else(|| {
                    let home = std::env::var_os("HF_HOME").map(PathBuf::from).or_else(|| {
                        std::env::var_os("XDG_CACHE_HOME")
                            .map(PathBuf::from)
                            .or_else(|| dirs::home_dir().map(|path| path.join(".cache")))
                            .map(|path| path.join("huggingface"))
                    })?;
                    Some(home.join("token"))
                })?;
            fs::read_to_string(token).ok().and_then(clean)
        })
}

pub(super) fn at(endpoint: &Url, parts: &[&str]) -> Url {
    let mut url = endpoint.clone();
    url.path_segments_mut()
        .unwrap()
        .pop_if_empty()
        .extend(parts.iter().copied());
    url
}
