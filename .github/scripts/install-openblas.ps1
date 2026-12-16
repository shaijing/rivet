$ErrorActionPreference = "Stop"
# Use the translated C LAPACK sources with MSVC. Keep vcpkg's checkout intact.
$overlay = Join-Path ([IO.Path]::GetTempPath()) ("rivet-openblas-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $overlay | Out-Null
try {
    Copy-Item -Recurse (Join-Path $env:VCPKG_ROOT "ports/openblas") $overlay
    $port = Join-Path $overlay "openblas/portfile.cmake"
    $recipe = Get-Content -LiteralPath $port -Raw
    if (-not $recipe.Contains("-DBUILD_WITHOUT_LAPACK=ON")) {
        throw "OpenBLAS port changed. Review LAPACK options before building."
    }
    $recipe = $recipe.Replace("-DBUILD_WITHOUT_LAPACK=ON",
        "-DBUILD_WITHOUT_LAPACK=OFF -DBUILD_WITHOUT_LAPACKE=OFF -DC_LAPACK=ON")
    Set-Content -LiteralPath $port -Value $recipe -Encoding utf8
    & (Join-Path $env:VCPKG_ROOT "vcpkg.exe") install openblas:x64-windows --classic "--overlay-ports=$overlay"
    if ($LASTEXITCODE -ne 0) { throw "OpenBLAS installation failed" }
} finally {
    Remove-Item -Recurse -Force -LiteralPath $overlay
}
