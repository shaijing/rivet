wheel jobs="24" features="":
    @maturin build --release -j {{jobs}} --zig --manylinux 2_28 --features "{{features}}"

# Build the Linux wheel with the same Maturin options as CI.
[script("bash")]
wheel-ci $jobs="24" $features="blas":
    feature_args=()
    if [[ -n "$features" ]]; then
        feature_args=(--features "$features")
    fi

    maturin build --release --locked -j "$jobs" \
        --target x86_64-unknown-linux-gnu --zig --manylinux 2_38 --auditwheel repair \
        --interpreter python3.13 --out dist "${feature_args[@]}"

# Move a release tag and push its new annotated tag object to origin.
[script("bash")]
retag $tag_name $target_ref="HEAD":
    set -euo pipefail

    tag_ref="refs/tags/$tag_name"
    git check-ref-format "$tag_ref"
    commit=$(git rev-parse --verify --end-of-options "$target_ref^{commit}")
    previous_local=$(git rev-parse --verify --quiet "$tag_ref" || true)
    remote_ref=$(git ls-remote --refs origin "$tag_ref")
    previous_remote=${remote_ref%%$'\t'*}

    git tag -fa -m "$tag_name" -- "$tag_name" "$commit"
    new_tag=$(git rev-parse --verify "$tag_ref")
    if [[ "$new_tag" == "$previous_remote" ]]; then
        # Recreate the object even if two tags are generated in the same second.
        git tag -fa -m "$tag_name" -m "Replaces tag object $previous_remote" -- "$tag_name" "$commit"
        new_tag=$(git rev-parse --verify "$tag_ref")
    fi

    if ! git push --force-with-lease="$tag_ref:$previous_remote" origin "$tag_ref"; then
        if [[ -n "$previous_local" ]]; then
            git update-ref "$tag_ref" "$previous_local" "$new_tag"
        else
            git update-ref -d "$tag_ref" "$new_tag"
        fi
        exit 1
    fi

# Refresh the operation literal from the locally built Python extension.
[script("python")]
tensor-op-stub:
    from pathlib import Path
    from rivet import Tensor

    stub = Path("src/rivet/_tensor.pyi")
    source = stub.read_text()
    marker = "type _OpId = Literal[\n"
    start = source.index(marker) + len(marker)
    end = source.index("\n]", start)
    keys = "\n".join(f'    "{name}",' for name in Tensor.op_names())
    stub.write_text(source[:start] + keys + source[end:])
