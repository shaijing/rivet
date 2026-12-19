fn main() {
    if std::env::var_os("CARGO_FEATURE_RIVET_BLAS_SYS").is_none() {
        return;
    }
    // Debian packages LAPACKE separately. Other distributions may provide it
    // in OpenBLAS itself or map lapacke.pc to an unrelated BLAS dispatcher.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux")
        && let Ok(lib) = pkg_config::Config::new()
            .cargo_metadata(false)
            .probe("lapacke")
        && lib.libs.iter().any(|name| name == "lapacke")
    {
        for path in lib.link_paths {
            println!("cargo:rustc-link-search=native={}", path.display());
        }
        println!("cargo:rustc-link-lib=lapacke");
    }
}
