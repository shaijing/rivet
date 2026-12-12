# The stock vcpkg port disables LAPACK and its C interface.
$ErrorActionPreference = "Stop"
$overlay = Join-Path ([System.IO.Path]::GetTempPath()) ([System.IO.Path]::GetRandomFileName())
New-Item -ItemType Directory -Path $overlay | Out-Null
try {
    Copy-Item (Join-Path $env:VCPKG_ROOT "ports/openblas") $overlay -Recurse
    $port = Join-Path $overlay "openblas/portfile.cmake"
    (Get-Content $port -Raw).Replace("-DBUILD_WITHOUT_LAPACK=ON", "-DBUILD_WITHOUT_LAPACK=OFF") |
        Set-Content $port -Encoding utf8
    & (Join-Path $env:VCPKG_ROOT "vcpkg.exe") install openblas:x64-windows --classic "--overlay-ports=$overlay"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Remove-Item -LiteralPath $overlay -Recurse -Force
}
