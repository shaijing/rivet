fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // Some Linux distributions package LAPACKE separately from OpenBLAS.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        let _ = pkg_config::Config::new().statik(false).probe("lapacke");
    }
}
