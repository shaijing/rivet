# Source from the workspace root with a Python venv containing the NVIDIA
# wheels. System-wide CUDA 13.4 installations need no venv setup.
_rivet_venv="${VIRTUAL_ENV:-$PWD/.venv}"
_rivet_nvidia="$("$_rivet_venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nvidia"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
export CUDARC_CUDA_VERSION="${CUDARC_CUDA_VERSION:-13040}"
for _rivet_dir in "$CUDA_HOME/lib64" "$_rivet_nvidia"/cudnn/lib "$_rivet_nvidia"/nccl/lib "$_rivet_nvidia"/nvshmem/lib "$_rivet_venv/rivet-xla/nvidia/cu13/lib"; do
    if [ -d "$_rivet_dir" ]; then
        export LD_LIBRARY_PATH="$_rivet_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
done
unset _rivet_dir _rivet_nvidia _rivet_venv
