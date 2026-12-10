from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest
from rivet._rivet import _HAS_LANCE

import rivet
from rivet.vision import download_dataset

requires_lance = pytest.mark.skipif(not _HAS_LANCE, reason="Rivet built without Lance")


@pytest.fixture
def server():
    requests = []
    routes = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            route = routes.get(self.path, (404, {}, b"missing"))
            if callable(route):
                route = route(self.headers)
            status, headers, content = route.pop(0) if isinstance(route, list) else route
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(content)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as http:
        thread = Thread(target=http.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{http.server_port}", routes, requests
        finally:
            http.shutdown()
            thread.join()


def test_http_cache_and_offline(monkeypatch, tmp_path: Path, server) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    endpoint, routes, requests = server
    routes["/train.parquet?download=1"] = (200, {}, b"data")
    source = endpoint + "/train.parquet?download=1"
    with pytest.raises(FileNotFoundError):
        download_dataset(source, offline=True)
    path = download_dataset(source)
    key = hashlib.sha256(json.dumps([source, None, True]).encode()).hexdigest()
    assert (
        path
        == tmp_path / "rivet" / "downloads" / "http" / key / "data" / "train.parquet"
    )
    assert path.read_bytes() == b"data"
    assert download_dataset(source, offline=True) == path
    assert download_dataset(source) == path
    cache = tmp_path / "rivet" / "datasets"
    assert not cache.exists()
    [listed] = rivet.list_datasets()
    assert listed["path"] == path
    legacy_entry = cache / "http" / key
    legacy_entry.parent.mkdir(parents=True)
    path.parent.parent.rename(legacy_entry)
    with pytest.raises(FileNotFoundError):
        download_dataset(source, offline=True)
    assert rivet.list_datasets() == []
    assert requests == ["/train.parquet?download=1"]


def test_http_download_respects_no_proxy(monkeypatch, tmp_path: Path, server) -> None:
    endpoint, routes, requests = server
    monkeypatch.delenv("REQUEST_METHOD", raising=False)
    monkeypatch.setenv("HTTP_PROXY", endpoint)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    routes["/direct.txt"] = (200, {}, b"direct")

    path = rivet.download_dataset(f"{endpoint}/direct.txt", cache_dir=tmp_path)

    assert path.read_bytes() == b"direct"
    assert requests == ["/direct.txt"]


def test_http_redirect_preserves_query_and_decodes_body(tmp_path, server) -> None:
    import gzip

    endpoint, routes, requests = server
    source = "/signed?auth=a%2Bb&auth=c%2Fd"
    redirected = "/files/train.jsonl?token=x%2By&signature=%2F%3D"
    content = b'{"id":1}\n'
    compressed = gzip.compress(content)
    routes[source] = (302, {"Location": redirected}, b"")
    routes[redirected] = (
        200,
        {"Content-Encoding": "gzip", "Content-Length": str(len(compressed))},
        compressed,
    )
    cached = download_dataset(
        endpoint + source,
        sha256=hashlib.sha256(content).hexdigest(),
        cache_dir=tmp_path,
    )
    assert cached.read_bytes() == content
    assert requests == [source, redirected]


def test_http_verification_and_version_refresh(tmp_path: Path, server) -> None:
    endpoint, routes, requests = server
    source = endpoint + "/version.jsonl?secret=hidden"
    route = "/version.jsonl?secret=hidden"
    options = {"cache_dir": tmp_path}
    content = b'{"id":1}\n'
    digest = hashlib.sha256(content).hexdigest()
    routes[route] = (200, {"ETag": '"first"', "Content-Length": str(len(content))}, content)

    with pytest.raises(OSError, match="SHA-256 mismatch"):
        download_dataset(source, sha256="0" * 64, **options)
    assert rivet.list_datasets(tmp_path) == []

    first = download_dataset(source, sha256=digest, **options)
    first_prepared = download_dataset(source, format="arrow", **options)
    [entry] = [entry for entry in rivet.list_datasets(tmp_path) if entry["kind"] == "download"]
    assert entry["source"] == endpoint + "/version.jsonl"
    metadata = json.loads((first.parent.parent / "download.json").read_text())
    assert metadata["etag"] == '"first"'
    assert metadata["sha256"] == digest
    first.write_bytes(b'{"id":0}\n')
    with pytest.raises(OSError, match="SHA-256 mismatch"):
        download_dataset(source, offline=True, verify=True, **options)
    assert download_dataset(source, verify=True, **options) == first
    assert first.read_bytes() == content

    updated = b'{"id":2}\n'
    routes[route] = (200, {"ETag": '"second"'}, updated)
    with pytest.raises(OSError, match="SHA-256 mismatch"):
        download_dataset(source, refresh=True, sha256=digest, **options)
    assert download_dataset(source, offline=True, **options) == first
    second = download_dataset(source, refresh=True, **options)
    assert second != first and second.read_bytes() == updated
    assert first.read_bytes() == content
    assert download_dataset(source, offline=True, verify=True, **options) == second
    second_prepared = download_dataset(source, format="arrow", offline=True, **options)
    assert second_prepared != first_prepared

    routes[route] = (200, {"ETag": '"first"'}, content)
    assert download_dataset(source, refresh=True, **options) == first
    assert download_dataset(source, format="arrow", offline=True, **options) == first_prepared
    assert requests == [route] * 6


def test_damaged_raw_and_prepared_cache(tmp_path: Path, server) -> None:
    endpoint, routes, requests = server
    routes["/rows.jsonl"] = (200, {}, b'{"id":1}\n')
    source = endpoint + "/rows.jsonl"
    options = {"cache_dir": tmp_path}
    raw = download_dataset(source, **options)
    prepared = download_dataset(source, format="arrow", **options)
    raw.unlink()
    with pytest.raises(OSError, match="corrupt dataset cache entry"):
        download_dataset(source, offline=True, **options)
    assert all(entry["path"] != raw for entry in rivet.list_datasets(tmp_path))
    assert download_dataset(source, **options) == raw

    for name in ("train.arrow", "dataset.json"):
        (prepared / name).unlink()
        with pytest.raises(OSError, match="corrupt dataset cache entry"):
            download_dataset(source, format="arrow", offline=True, **options)
        assert all(entry["path"] != prepared for entry in rivet.list_datasets(tmp_path))
        assert download_dataset(source, format="arrow", **options) == prepared

    (prepared / "train.arrow").write_bytes(b"truncated")
    with pytest.raises(OSError, match="recorded size"):
        download_dataset(source, format="arrow", offline=True, **options)
    assert download_dataset(source, format="arrow", **options) == prepared

    marker = raw.parent.parent / "artifact"
    marker.write_text("../outside")
    with pytest.raises(OSError, match="corrupt dataset cache entry"):
        download_dataset(source, offline=True, **options)
    assert download_dataset(source, **options) == raw

    metadata = raw.parent.parent / "download.json"
    metadata.unlink()
    with pytest.raises(OSError, match="missing download.json"):
        download_dataset(source, offline=True, **options)
    assert download_dataset(source, **options) == raw
    assert requests == ["/rows.jsonl"] * 4


def test_http_short_body_leaves_no_completed_cache_entry(tmp_path: Path, server) -> None:
    endpoint, routes, _ = server
    routes["/short.txt"] = (200, {"Content-Length": "128"}, b"short")
    with pytest.raises(OSError):
        download_dataset(endpoint + "/short.txt", cache_dir=tmp_path)
    assert rivet.list_datasets(tmp_path) == []
    assert not list((tmp_path / "downloads" / "http").iterdir())


def test_http_retries_transient_status_and_incomplete_body(tmp_path, server) -> None:
    endpoint, routes, requests = server
    route = "/retry.jsonl?credential=hidden"
    content = b'{"id":1}\n'
    routes[route] = [
        (429, {"Retry-After": "0"}, b"busy"),
        (503, {"Retry-After": "Thu, 01 Jan 1970 00:00:00 GMT"}, b"retry"),
        (200, {"Content-Length": str(len(content) + 20)}, content),
        (200, {"Content-Length": str(len(content))}, content),
    ]
    raw = download_dataset(endpoint + route, cache_dir=tmp_path)
    assert raw.read_bytes() == content
    assert requests == [route] * 4
    routes[route] = (403, {}, b"denied")
    with pytest.raises(OSError, match="download HTTP file.*403") as error:
        download_dataset(endpoint + route, cache_dir=tmp_path, refresh=True)
    assert "credential" not in str(error.value)
    assert len(requests) == 5


@pytest.mark.parametrize("archive_first", [False, True])
def test_http_archive_views_share_download_and_refresh(tmp_path, server, archive_first) -> None:
    endpoint, routes, requests = server
    source = endpoint + "/shared.zip"

    def zip_data(number):
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w") as archive:
            archive.writestr("train.jsonl", f'{{"id":{number}}}\n')
        return output.getvalue()

    initial = zip_data(1)
    routes["/shared.zip"] = (200, {}, initial)
    options = {"cache_dir": tmp_path}
    if archive_first:
        original = download_dataset(source, extract=False, **options)
        expanded = download_dataset(source, offline=True, **options)
    else:
        expanded = download_dataset(source, **options)
        original = download_dataset(source, extract=False, offline=True, **options)
    assert original.read_bytes() == initial
    assert (expanded / "train.jsonl").read_text() == '{"id":1}\n'
    assert download_dataset(source, **options) == expanded
    assert requests == ["/shared.zip"]

    updated = zip_data(2)
    routes["/shared.zip"] = (200, {}, updated)
    newer = download_dataset(source, extract=False, refresh=True, **options)
    assert newer.read_bytes() == updated
    newer_expanded = download_dataset(source, offline=True, **options)
    assert (newer_expanded / "train.jsonl").read_text() == '{"id":2}\n'
    assert original.read_bytes() == initial
    assert requests == ["/shared.zip"] * 2


def test_http_resumes_across_processes(tmp_path, server) -> None:
    endpoint, routes, requests = server
    payload = bytes(range(256)) * 8192
    cut = 256 * 1024
    version = '"stable-v1"'
    sent = []
    offsets = []

    def respond(headers):
        requested = headers.get("Range")
        offset = int(requested.removeprefix("bytes=").removesuffix("-")) if requested else 0
        offsets.append(offset)
        response = {"ETag": version, "Content-Length": str(len(payload) - offset)}
        if requested:
            assert headers["If-Range"] == version
            assert headers["Accept-Encoding"] == "identity"
            response["Content-Range"] = f"bytes {offset}-{len(payload) - 1}/{len(payload)}"
        remaining = payload[offset:] if len(offsets) > 4 else payload[offset:offset + cut]
        sent.append(len(remaining))
        return (206 if requested else 200, response, remaining)

    routes["/large.bin"] = respond
    source = endpoint + "/large.bin"
    command = [
        sys.executable, "-c",
        (
            "import rivet, sys; print(rivet.download_dataset(sys.argv[1],"
            " cache_dir=sys.argv[2], sha256=sys.argv[3]))"
        ),
        source, str(tmp_path), hashlib.sha256(payload).hexdigest(),
    ]
    first = subprocess.run(command, check=False, capture_output=True, text=True, timeout=30)
    assert first.returncode != 0
    assert offsets == [0, cut, 2 * cut, 3 * cut], first.stderr
    [partial] = list((tmp_path / "downloads" / ".partials").glob("*/body"))
    assert partial.stat().st_size == 4 * cut
    with pytest.raises(FileNotFoundError):
        download_dataset(source, cache_dir=tmp_path, offline=True)

    second = subprocess.run(command, check=True, capture_output=True, text=True, timeout=30)
    original = Path(second.stdout.strip())
    assert original.read_bytes() == payload
    assert sum(sent) == len(payload)
    assert offsets[-1] == 4 * cut
    assert requests == ["/large.bin"] * 5
    assert not partial.exists()


@pytest.mark.parametrize("response_mode", ["ignored", "wrong-range", "wrong-version", "unsatisfiable"])
def test_http_resumption_restarts_on_invalid_range(tmp_path, server, response_mode) -> None:
    endpoint, routes, _ = server
    previous = b"a" * (2 * 1024 * 1024)
    updated = b"b" * len(previous)
    cut = 128 * 1024
    received = []

    def respond(headers):
        received.append((headers.get("Range"), headers.get("If-Range")))
        if len(received) == 1:
            return 200, {"ETag": '"old"', "Content-Length": str(len(previous))}, previous[:cut]
        if len(received) == 2 and response_mode != "ignored":
            if response_mode == "unsatisfiable":
                return 416, {"Content-Range": f"bytes */{len(updated)}"}, b""
            start = cut + (1 if response_mode == "wrong-range" else 0)
            etag = '"new"' if response_mode == "wrong-version" else '"old"'
            return 206, {
                "ETag": etag, "Content-Length": str(len(updated) - start),
                "Content-Range": f"bytes {start}-{len(updated) - 1}/{len(updated)}",
            }, b""
        return 200, {"ETag": '"new"', "Content-Length": str(len(updated))}, updated

    routes["/large.bin"] = respond
    raw = download_dataset(endpoint + "/large.bin", cache_dir=tmp_path)
    assert raw.read_bytes() == updated
    assert received[:2] == [(None, None), (f"bytes={cut}-", '"old"')]
    assert received[2:] == ([] if response_mode == "ignored" else [(None, None)])


def test_two_processes_share_download_and_preparation(tmp_path: Path, server) -> None:
    endpoint, routes, requests = server
    routes["/rows.jsonl"] = (200, {}, b'{"id":1}\n' * 8192)
    command = [
        sys.executable,
        "-c",
        (
            "import rivet, sys; print(rivet.download_dataset(sys.argv[1],"
            " cache_dir=sys.argv[2], format='arrow'))"
        ),
        endpoint + "/rows.jsonl",
        str(tmp_path),
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as first, subprocess.Popen(
        command, stdout=subprocess.PIPE, text=True
    ) as second:
        first_path, _ = first.communicate(timeout=30)
        second_path, _ = second.communicate(timeout=30)
    assert first.returncode == second.returncode == 0
    assert first_path == second_path
    assert Path(first_path.strip(), "train.arrow").is_file()
    assert requests == ["/rows.jsonl"]
    assert len([entry for entry in rivet.list_datasets(tmp_path) if entry["kind"] == "derived"]) == 1


def test_http_failure_and_unsafe_archive_are_not_cached(tmp_path: Path, server) -> None:
    endpoint, routes, _ = server
    source = endpoint + "/data.zip"
    with pytest.raises(OSError, match="404"):
        download_dataset(source, cache_dir=tmp_path)

    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("../outside", "unsafe")
    routes["/data.zip"] = (200, {}, data.getvalue())
    with pytest.raises(ValueError, match="unsafe ZIP"):
        download_dataset(source, cache_dir=tmp_path)
    assert list((tmp_path / "downloads" / "http").iterdir()) == []

    raw = download_dataset(source, cache_dir=tmp_path, extract=False)
    assert raw.read_bytes() == data.getvalue()


@pytest.mark.parametrize("backend", [None, "http"], ids=["default", "http"])
def test_huggingface_snapshot(backend, monkeypatch, tmp_path: Path, server) -> None:
    import pyarrow as pa

    if backend is None:
        monkeypatch.delenv("RIVET_HF_BACKEND", raising=False)
    else:
        monkeypatch.setenv("RIVET_HF_BACKEND", backend)

    endpoint, routes, requests = server
    monkeypatch.setenv("HF_ENDPOINT", endpoint)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    commit = "a" * 40
    api = "/api/datasets/owner/data"
    tree = f"{api}/tree/{commit}"
    resolve = f"/datasets/owner/data/resolve/{commit}"
    routes[f"{api}/revision/refs%2Fv1"] = (
        200,
        {},
        json.dumps({"sha": commit}).encode(),
    )
    routes[f"{tree}?recursive=true&expand=false"] = (
        200,
        {"Link": f'<{tree}?cursor=next>; rel="next"'},
        b'[{"type":"directory","path":"data"},{"type":"file","path":"README.md"}]',
    )
    routes[f"{tree}?cursor=next"] = (
        200,
        {},
        b'[{"type":"file","path":"data/test rows.jsonl"}]',
    )
    monkeypatch.setenv("HF_TOKEN", "mock-hub-token")
    monkeypatch.delenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", raising=False)
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising=False)

    def readme(headers):
        assert headers["Authorization"] == "Bearer mock-hub-token"
        if backend is None:
            assert headers["Accept"] == "application/vnd.xet-fileinfo+json"
        else:
            assert headers["Accept"] != "application/vnd.xet-fileinfo+json"
        return 200, {"Content-Length": "7"}, b"dataset"

    routes[f"{resolve}/README.md"] = readme
    routes[f"{resolve}/data/test%20rows.jsonl"] = (
        200, {"Content-Length": "12"}, b'{"label":1}\n',
    )

    options = {"revision": "refs/v1", "cache_dir": tmp_path}
    path = download_dataset("hf:owner/data", **options)
    assert (path / "README.md").read_text() == "dataset"
    assert (path / "data/test rows.jsonl").read_text() == '{"label":1}\n'
    assert download_dataset("hf:owner/data", offline=True, **options) == path
    prepared = download_dataset("hf:owner/data", format="arrow", offline=True, **options)
    with pa.ipc.open_file(str(prepared / "train.arrow")) as reader:
        assert reader.read_all().to_pylist() == [{"label": 1}]
    assert requests[:3] == [
        f"{api}/revision/refs%2Fv1",
        f"{tree}?recursive=true&expand=false",
        f"{tree}?cursor=next",
    ]
    assert sorted(requests[3:]) == sorted([
        f"{resolve}/README.md",
        f"{resolve}/data/test%20rows.jsonl",
    ])


@pytest.mark.parametrize("backend", ["http", "opendal"])
def test_huggingface_selection_and_full_snapshot_reuse(backend, monkeypatch, tmp_path, server) -> None:
    monkeypatch.setenv("RIVET_HF_BACKEND", backend)
    import pyarrow as pa

    endpoint, routes, requests = server
    monkeypatch.setenv("HF_ENDPOINT", endpoint)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    commit = "c" * 40
    api = "/api/datasets/owner/data"
    tree = f"{api}/tree/{commit}"
    resolve = f"/datasets/owner/data/resolve/{commit}"
    paths = ["data/train-000.jsonl", "data/train-001.jsonl", "data/test-000.jsonl", "README.md"]
    routes[f"{api}/revision/main"] = (200, {}, json.dumps({"sha": commit}).encode())
    routes[f"{tree}?recursive=true&expand=false"] = (
        200, {"Link": f'<{tree}?cursor=2>; rel="next"'},
        json.dumps([{"type": "file", "path": path} for path in paths[:2]]).encode(),
    )
    routes[f"{tree}?cursor=2"] = (
        200, {}, json.dumps([{"type": "file", "path": path} for path in paths[2:]]).encode(),
    )
    for value, path in enumerate(paths):
        body = f'{{"id":{value}}}\n'.encode()
        routes[f"{resolve}/{path}"] = (200, {"Content-Length": str(len(body))}, body)
    source = "hf:owner/data"
    options = {"cache_dir": tmp_path}
    prepared_options = {"format": "arrow", "data_files": {"train": "data/train-*.jsonl"}, **options}
    prepared = download_dataset(source, **prepared_options)
    with pa.ipc.open_file(str(prepared / "train.arrow")) as reader:
        assert reader.read_all().to_pylist() == [{"id": 0}, {"id": 1}]
    assert sorted(path for path in requests if path.startswith(resolve)) == [
        f"{resolve}/{path}" for path in paths[:2]
    ]
    assert download_dataset(source, offline=True, **prepared_options) == prepared
    with pytest.raises(FileNotFoundError):
        download_dataset(source, offline=True, **options)
    full = download_dataset(source, **options)
    assert all((full / path).is_file() for path in paths)
    assert sorted(path for path in requests if path.startswith(resolve)) == sorted(
        f"{resolve}/{path}" for path in paths
    )
    assert download_dataset(source, offline=True, **options) == full
    assert download_dataset(source, offline=True, **prepared_options) == prepared


def test_huggingface_refresh_keeps_old_commit(monkeypatch, tmp_path: Path, server) -> None:
    import pyarrow as pa

    endpoint, routes, requests = server
    monkeypatch.setenv("HF_ENDPOINT", endpoint)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    api = "/api/datasets/owner/data"
    source = "hf:owner/data"
    options = {"cache_dir": tmp_path, "format": "arrow"}
    old, new = ("a" * 40, "b" * 40)
    for value, commit in enumerate((old, new)):
        routes[f"{api}/tree/{commit}?recursive=true&expand=false"] = (
            200, {}, b'[{"type":"file","path":"train.jsonl"}]',
        )
        body = f'{{"id":{value}}}\n'.encode()
        routes[f"/datasets/owner/data/resolve/{commit}/train.jsonl"] = (
            200, {"Content-Length": str(len(body))}, body,
        )
    routes[f"{api}/revision/main"] = (200, {}, json.dumps({"sha": old}).encode())
    first = download_dataset(source, **options)
    routes[f"{api}/revision/main"] = (200, {}, json.dumps({"sha": new}).encode())
    assert download_dataset(source, **options) == first
    second = download_dataset(source, refresh=True, **options)
    assert second != first
    assert download_dataset(source, offline=True, **options) == second
    assert download_dataset(source, revision=old, offline=True, **options) == first
    assert download_dataset(source, revision=new, offline=True, **options) == second
    with pa.ipc.open_file(str(second / "train.arrow")) as reader:
        assert reader.read_all().to_pylist() == [{"id": 1}]
    assert {
        entry["revision"] for entry in rivet.list_datasets(tmp_path) if entry["kind"] == "download"
    } == {old, new}
    assert len(requests) == 6


def test_huggingface_reuses_verified_lfs_blob_after_rename(monkeypatch, tmp_path, server) -> None:
    endpoint, routes, requests = server
    monkeypatch.setenv("HF_ENDPOINT", endpoint)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    api = "/api/datasets/owner/versions"
    old, new = "a" * 40, "b" * 40
    content = b"same large shard" * 1024
    sha256 = hashlib.sha256(content).hexdigest()
    for commit, filename in ((old, "before.parquet"), (new, "after.parquet")):
        entries = [
            {"type": "file", "path": filename, "lfs": {"oid": sha256, "size": len(content)}},
            {"type": "file", "path": "README.md"},
        ]
        routes[f"{api}/tree/{commit}?recursive=true&expand=false"] = (
            200, {}, json.dumps(entries).encode(),
        )
        routes[f"/datasets/owner/versions/resolve/{commit}/README.md"] = (
            200, {"Content-Length": str(len(commit))}, commit.encode(),
        )
    shard_route = f"/datasets/owner/versions/resolve/{old}/before.parquet"
    routes[shard_route] = (200, {"Content-Length": str(len(content))}, content)
    source = "hf:owner/versions"
    options = {"cache_dir": tmp_path}
    routes[f"{api}/revision/main"] = (200, {}, json.dumps({"sha": old}).encode())
    first = download_dataset(source, **options)
    routes[f"{api}/revision/main"] = (200, {}, json.dumps({"sha": new}).encode())
    second = download_dataset(source, refresh=True, **options)
    assert (second / "after.parquet").read_bytes() == content
    assert requests.count(shard_route) == 1
    assert f"/datasets/owner/versions/resolve/{new}/after.parquet" not in requests
    assert download_dataset(source, revision=old, offline=True, **options) == first
    (first / "before.parquet").write_bytes(b"x" * len(content))
    assert (second / "after.parquet").read_bytes() == content
    shutil.rmtree(first.parent)
    assert download_dataset(source, revision=new, offline=True, **options) == second


@pytest.mark.parametrize("backend", ["http", "opendal"])
def test_huggingface_rejects_lfs_body_with_wrong_digest(backend, monkeypatch, tmp_path, server) -> None:
    monkeypatch.setenv("RIVET_HF_BACKEND", backend)
    endpoint, routes, _ = server
    monkeypatch.setenv("HF_ENDPOINT", endpoint)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    api = "/api/datasets/owner/digest"
    commit = "d" * 40
    routes[f"{api}/revision/main"] = (200, {}, json.dumps({"sha": commit}).encode())
    routes[f"{api}/tree/{commit}?recursive=true&expand=false"] = (
        200, {}, json.dumps([
            {"type": "file", "path": "train.parquet", "lfs": {"oid": "0" * 64, "size": 4}}
        ]).encode(),
    )
    routes[f"/datasets/owner/digest/resolve/{commit}/train.parquet"] = (
        200, {"Content-Length": "4"}, b"data",
    )
    with pytest.raises(OSError, match="SHA-256 mismatch"):
        download_dataset("hf:owner/digest", cache_dir=tmp_path)
    assert rivet.list_datasets(tmp_path) == []


@pytest.mark.skipif(shutil.which("git") is None, reason="Git is unavailable")
def test_git_download_at_revision(tmp_path: Path) -> None:
    import pyarrow as pa

    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        subprocess.run(["git", "-C", str(repo), *args], check=True)

    git("init")
    git("config", "user.email", "test@example.test")
    git("config", "user.name", "Test")
    (repo / "data").write_text("first")
    (repo / "train.csv").write_text("text,label\nreview,1\n")
    git("add", "data", "train.csv")
    git("commit", "-m", "first")
    git("-c", "tag.gpgSign=false", "tag", "-m", "v1", "v1")
    (repo / "data").write_text("second")
    git("commit", "-am", "second")

    path = download_dataset(
        f"git:{repo.as_uri()}", revision="v1", cache_dir=tmp_path / "cache"
    )
    assert (path / "data").read_text() == "first"
    assert not (path / ".git").exists()
    prepared = download_dataset(
        f"git:{repo.as_uri()}", revision="v1", cache_dir=tmp_path / "cache",
        format="arrow", offline=True,
    )
    with pa.ipc.open_file(str(prepared / "train.arrow")) as reader:
        assert reader.read_all().to_pylist() == [{"text": "review", "label": 1}]


@pytest.mark.parametrize("extension", ["zip", "tar", "tar.gz", "tar.bz2", "tar.xz"])
@requires_lance
def test_remote_lance_archive_reads_canonical_manifest(
    tmp_path: Path, extension: str, server
) -> None:
    import pyarrow as pa

    lance = pytest.importorskip("lance")
    bundle = tmp_path / ("bundle.lance" if extension == "zip" else "bundle")
    train = bundle / "train.lance"
    lance.write_dataset(
        pa.table({"image": [b"encoded"], "label": pa.array([7], type=pa.int32())}),
        str(train),
    )
    (bundle / "dataset.json").write_text(
        json.dumps({"format_version": 2, "dataset": {"name": "fixture"}, "splits": {"train": {"uri": "train.lance"}}})
    )
    data = io.BytesIO()
    if extension == "zip":
        with zipfile.ZipFile(data, "w") as archive:
            for path in bundle.rglob("*"):
                if path.is_file():
                    archive.write(path, path.relative_to(tmp_path))
    else:
        compression = extension.removeprefix("tar").removeprefix(".")
        with tarfile.open(fileobj=data, mode=f"w:{compression}") as archive:
            archive.add(bundle, arcname="bundle")
    endpoint, routes, _ = server
    routes[f"/lance.{extension}"] = (200, {}, data.getvalue())
    source = f"{endpoint}/lance.{extension}"
    cache = tmp_path / "cache"
    dataset = rivet.load_dataset(source, split="train", cache_dir=cache)
    assert dataset.get_encoded(0)["label"] == 7
    assert rivet.load_dataset(source, cache_dir=cache, offline=True).keys() == ["train"]
    if extension == "zip":
        prepared = download_dataset(source, format="lance", cache_dir=cache, offline=True)
        assert lance.dataset(prepared / "train.lance").to_table()["label"].to_pylist() == [7]


@requires_lance
def test_remote_lance_manifest_cannot_open_split_outside_cache(tmp_path: Path, server):
    endpoint, routes, _ = server
    external_split = tmp_path / "outside.lance"
    external_split.mkdir()
    content = io.BytesIO()
    with zipfile.ZipFile(content, "w") as archive:
        archive.writestr(
            "dataset.json",
            json.dumps(
                {
                    "format_version": 2,
                    "dataset": {"name": "fixture"},
                    "splits": {"train": {"uri": str(external_split)}},
                }
            ),
        )
    routes["/bundle.zip"] = (200, {}, content.getvalue())

    with pytest.raises(ValueError, match="leaves the cache"):
        rivet.load_dataset(f"{endpoint}/bundle.zip", cache_dir=tmp_path / "cache")


@requires_lance
def test_download_parquet_as_lance_and_reuse(
    monkeypatch, tmp_path: Path, server
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    lance = pytest.importorskip("lance")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    buffer = io.BytesIO()
    table = pa.table({"image": [b"encoded"], "label": pa.array([7], type=pa.int32())})
    pq.write_table(table, buffer)
    endpoint, routes, requests = server
    routes["/train.parquet"] = (200, {}, buffer.getvalue())
    source = endpoint + "/train.parquet"

    with monkeypatch.context() as no_pylance:
        no_pylance.setitem(sys.modules, "lance", None)
        derived = download_dataset(source, format="lance")
    raw_key = hashlib.sha256(json.dumps([source, None, True]).encode()).hexdigest()
    source_key = hashlib.sha256(json.dumps([source, True]).encode()).hexdigest()
    digest = hashlib.sha256(buffer.getvalue()).hexdigest()
    derived_key = hashlib.sha256(
        json.dumps([2, f"http/{source_key}/{digest}", None, None, "lance"]).encode()
    ).hexdigest()
    assert derived == (
        tmp_path
        / "rivet"
        / "datasets"
        / "train-parquet"
        / derived_key
    )
    assert lance.dataset(derived / "train.lance").to_table().equals(table)
    assert rivet.load_dataset(derived, split="train").get_encoded(0)["label"] == 7
    raw = download_dataset(source, offline=True)
    assert raw == tmp_path / "rivet" / "downloads" / "http" / raw_key / "data" / "train.parquet"
    prepared = next(entry for entry in rivet.list_datasets() if entry["path"] == derived)
    assert prepared["raw_path"] == raw
    assert rivet.load_dataset(raw, split="train").get_encoded(0)["label"] == 7
    assert download_dataset(source, format="lance", offline=True) == derived
    previous = derived.parents[1] / "derived" / derived.parent.name / derived.name
    previous.parent.mkdir(parents=True)
    derived.rename(previous)
    assert all(entry["path"] != previous for entry in rivet.list_datasets())
    assert download_dataset(source, format="lance", offline=True) == derived
    assert requests == ["/train.parquet"]


@requires_lance
def test_download_grouped_json_preserves_splits(tmp_path: Path, server) -> None:
    lance = pytest.importorskip("lance")
    endpoint, routes, requests = server
    routes["/records.json"] = (200, {}, b'{"train":[["hello","greeting"]],"test":[]}')
    source = endpoint + "/records.json"
    options = {"format": "lance", "cache_dir": tmp_path, "data_files": "records.json"}
    with pytest.raises(ValueError, match="match json_columns"):
        download_dataset(source, json_columns=("text",), **options)
    assert not list(tmp_path.rglob("dataset.json"))

    derived = download_dataset(
        source, json_columns=("text", "label"), offline=True, **options
    )
    train = lance.dataset(derived / "train.lance").to_table()
    test = lance.dataset(derived / "test.lance").to_table()
    assert train.to_pylist() == [{"text": "hello", "label": "greeting"}]
    assert test.num_rows == 0
    assert test.schema == train.schema
    assert requests == ["/records.json"]


@requires_lance
def test_download_lance_merges_selected_shards(tmp_path: Path, server) -> None:
    lance = pytest.importorskip("lance")
    endpoint, routes, _ = server
    source = endpoint + "/shards.zip"
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("first.jsonl", '{"value":1,"text":"first"}\n')
        archive.writestr("second.jsonl", '{"value":2.5}\n')
    routes["/shards.zip"] = (200, {}, data.getvalue())

    derived = download_dataset(
        source, format="lance", cache_dir=tmp_path, data_files={"train": "*.jsonl"}
    )
    assert lance.dataset(derived / "train.lance").to_table().to_pylist() == [
        {"value": 1.0, "text": "first"},
        {"value": 2.5, "text": None},
    ]


def test_torchvision_download_preserves_native_root(
    monkeypatch, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    calls = []

    class VisionDataset:
        pass

    class CIFAR10(VisionDataset):
        def __init__(self, root, train=True, download=False):
            calls.append((train, download))
            raw = Path(root) / "Digits" / "raw"
            source = raw / ("train" if train else "test")
            if download:
                raw.mkdir(parents=True, exist_ok=True)
                source.write_bytes(b"native bytes")
            assert source.is_file()
            import numpy as np

            self.data = np.full((1, 2, 3, 3), 42 if train else 75, dtype=np.uint8)
            self.targets = [0 if train else 1]
            self.classes = ["first", "second"]

    class ExtendedDigits(CIFAR10):
        def __init__(self, root, variant, **kwargs):
            assert variant == "letters"
            super().__init__(root, **kwargs)

    datasets = SimpleNamespace(
        __all__=["CIFAR10", "ExtendedDigits"],
        VisionDataset=VisionDataset,
        CIFAR10=CIFAR10,
        ExtendedDigits=ExtendedDigits,
    )
    monkeypatch.setitem(sys.modules, "torchvision", SimpleNamespace(datasets=datasets))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    root = download_dataset("torch:CIFAR10")
    assert root.is_relative_to(tmp_path / "rivet" / "downloads" / "torch" / "cifar10")
    assert (root / "Digits" / "raw" / "train").read_bytes() == b"native bytes"
    assert (root / "Digits" / "raw" / "test").read_bytes() == b"native bytes"
    assert download_dataset("torch:cifar10", offline=True) == root

    test = download_dataset("torch:CIFAR10?split=test")
    assert (test / "Digits" / "raw" / "test").is_file()
    assert not (test / "Digits" / "raw" / "train").exists()

    with pytest.raises(ValueError, match="invalid or repeated"):
        download_dataset("torch:CIFAR10?download=false")

    bundle = rivet.load_dataset("torch:CIFAR10", offline=True)
    assert bundle.keys() == ["test", "train"]
    assert bundle["train"].get_encoded(0)["label"] == 0
    assert (
        bundle["test"].get_decoded(0)["images"][0].tolist() == [[[75, 75, 75]] * 3] * 2
    )
    expected_parent = tmp_path / "rivet" / "datasets" / "cifar10"
    if _HAS_LANCE:
        derived = download_dataset("torch:CIFAR10", format="lance", offline=True)
        assert derived.parent == expected_parent
    stream = download_dataset("torch:CIFAR10", format="arrow-ipc-stream", offline=True)
    assert stream.parent == expected_parent
    assert rivet.load_dataset(stream, split="test").get_encoded(0)["label"] == 1
    assert (
        rivet.load_dataset(
            "torch:CIFAR10?split=test", split="test", offline=True
        ).get_encoded(0)["label"]
        == 1
    )
    with pytest.raises(ValueError, match="variant"):
        download_dataset("torch:ExtendedDigits")
    download_dataset("torch:ExtendedDigits?train=false&variant=letters")
    expected = [
        (True, True),
        (False, True),
        (False, True),
        (True, False),
        (False, False),
    ]
    if _HAS_LANCE:
        expected += [(True, False), (False, False)]
    expected += [(True, False), (False, False), (False, False), (False, True)]
    assert calls == expected


def test_list_datasets_includes_completed_downloads_and_lance(
    monkeypatch, tmp_path: Path, server
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    cache = tmp_path / "rivet" / "datasets"
    assert rivet.list_datasets() == []

    endpoint, routes, requests = server
    routes["/data.parquet"] = (200, {}, b"file")
    source = endpoint + "/data.parquet"
    raw = download_dataset(source)
    index = cache / "manifests"
    index.mkdir(parents=True)
    (index / "import.json").write_text(
        json.dumps({"datasets": {"named": {"path": str(raw), "source": source}}})
    )
    derived = cache / "converted" / ("a" * 64)
    (derived / "train.lance").mkdir(parents=True)
    (derived / "dataset.json").write_text(
        json.dumps({"format_version": 2, "dataset": {"name": "fixture"}, "splits": {"train": {"uri": "train.lance"}}})
    )
    local = cache / "single" / "lance"
    (local / "train.lance").mkdir(parents=True)
    (local / "dataset.json").write_text(json.dumps({
        "format_version": 2,
        "dataset": {"name": "single"},
        "features": {"value": {"type": "scalar", "column": "value"}},
        "splits": {"train": {"uri": "train.lance", "num_rows": 1}},
        "extensions": {"rivet.origin": "local"},
    }))
    pending = cache.with_name("downloads") / "hf" / ".download-in-progress"
    (pending / "data").mkdir(parents=True)
    (pending / "artifact").write_text("data")
    incomplete = cache.with_name("downloads") / "git" / "missing"
    incomplete.mkdir(parents=True)
    (incomplete / "artifact").write_text("data")

    entries = rivet.vision.list_datasets(cache)
    assert [(entry["name"], entry["kind"], entry["path"]) for entry in entries] == [
        ("converted", "derived", derived),
        ("named", "download", raw),
        ("single", "local", local),
    ]
    assert entries[0]["splits"] == ["train"]
    assert entries[1]["provider"] == "http"
    assert entries[1]["source"] == source
    assert requests == ["/data.parquet"]


@pytest.mark.parametrize("input_format", ["parquet", "arrow"])
def test_remote_load_prepares_arrow_file_and_lists_both_states(
    input_format, tmp_path: Path, server, capsys
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from rivet._cli import main

    table = pa.table({
        "img": pa.array([{"bytes": b"first"}, {"bytes": b"second"}]),
        "label": pa.array([3, 7], type=pa.int64()),
    })
    stream = io.BytesIO()
    if input_format == "parquet":
        pq.write_table(table, stream, row_group_size=1)
    else:
        with pa.ipc.new_stream(stream, table.schema) as writer:
            writer.write_table(table, max_chunksize=1)
    endpoint, routes, requests = server
    route = f"/train.{input_format}"
    routes[route] = (200, {}, stream.getvalue())
    source = endpoint + route
    original = download_dataset(source, cache_dir=tmp_path)
    assert main(["list", "--json", "--cache-dir", str(tmp_path)]) == 0
    [row] = json.loads(capsys.readouterr().out)
    assert row["original"]["formats"] == [
        "parquet" if input_format == "parquet" else "arrow-ipc-stream"
    ]
    assert row["prepared"] is None

    location = original if input_format == "arrow" else source
    loaded = rivet.load_dataset(location, split="train", cache_dir=tmp_path, offline=True)
    assert loaded.get_encoded(1)["label"] == 7
    assert loaded.get_encoded(0)["label"] == 3
    assert main(["list", "--json", "--cache-dir", str(tmp_path)]) == 0
    [row] = json.loads(capsys.readouterr().out)
    assert row["original"]["path"] == str(original)
    assert row["prepared"]["formats"] == ["arrow-ipc-file"]
    prepared = Path(row["prepared"]["path"])
    with pa.memory_map(str(prepared / "train.arrow"), "r") as mapped:
        assert pa.ipc.open_file(mapped).read_all().to_pylist() == table.to_pylist()
    assert rivet.load_dataset(prepared, split="train").get_encoded(1)["label"] == 7
    assert download_dataset(source, format="arrow", cache_dir=tmp_path, offline=True) == prepared
    assert original.read_bytes() == stream.getvalue()
    assert requests == [route]


def test_offline_prepare_uses_saved_archive_and_explicit_split(tmp_path, server) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    endpoint, routes, requests = server
    parquet = io.BytesIO()
    pq.write_table(
        pa.table({"image": [b"data"], "label": pa.array([5], type=pa.int64())}),
        parquet,
    )
    content = io.BytesIO()
    with zipfile.ZipFile(content, "w") as archive:
        archive.writestr("data/custom.parquet", parquet.getvalue())
        archive.writestr("data/extra.csv", "id\n1\n")
    routes["/bundle.zip"] = (200, {}, content.getvalue())

    source = endpoint + "/bundle.zip"
    raw = download_dataset(source, cache_dir=tmp_path, extract=False)
    with pytest.raises(ValueError, match="multiple input formats"):
        rivet.load_dataset(source, cache_dir=tmp_path, offline=True)
    assert not list(tmp_path.rglob("dataset.json"))

    bundle = rivet.load_dataset(
        source, cache_dir=tmp_path, offline=True,
        data_files={"validation": "data/custom.parquet"},
    )
    assert bundle.keys() == ["validation"]
    assert bundle["validation"].get_encoded(0)["label"] == 5
    assert raw.read_bytes() == content.getvalue()
    assert requests == ["/bundle.zip"]


def test_prepare_compressed_jsonl_for_text(tmp_path, server) -> None:
    import gzip

    endpoint, routes, requests = server
    raw_bytes = gzip.compress(b'{"text":"review","label":1}\n')
    routes["/train.jsonl.gz"] = (200, {}, raw_bytes)
    source = endpoint + "/train.jsonl.gz"

    raw = download_dataset(source, cache_dir=tmp_path)
    prepared = download_dataset(source, cache_dir=tmp_path, offline=True, format="arrow")
    data = rivet.text.TextDataset.from_arrow(prepared / "train.arrow", label_column="label")
    assert data[0] == ("review", None, 1)
    assert raw.read_bytes() == raw_bytes
    [expanded] = raw.parent.parent.glob(".expanded/*/data/train.jsonl")
    previous = expanded.stat()
    download_dataset(source, cache_dir=tmp_path, offline=True, format="arrow-ipc-stream")
    assert expanded.stat().st_ino == previous.st_ino
    assert expanded.stat().st_mtime_ns == previous.st_mtime_ns
    assert requests == ["/train.jsonl.gz"]


def test_prepared_formats_share_dataset_directory(tmp_path: Path, server, capsys, monkeypatch) -> None:
    import pyarrow as pa

    from rivet._cli import main

    endpoint, routes, requests = server
    route = "/train.jsonl"
    content = b'{"text":"first","label":1}\n{"text":"second","label":2}\n'
    routes[route] = (200, {}, content)
    source = endpoint + route
    raw = download_dataset(source, cache_dir=tmp_path)
    formats = ("arrow-ipc-file", "arrow-ipc-stream")
    if _HAS_LANCE:
        formats += ("lance",)
    outputs = {
        format: download_dataset(source, format=format, cache_dir=tmp_path, offline=True)
        for format in formats
    }
    assert len(set(outputs.values())) == len(formats)
    assert {p.parent for p in outputs.values()} == {tmp_path / "train-jsonl"}

    with pa.ipc.open_file(str(outputs["arrow-ipc-file"] / "train.arrow")) as reader:
        ipc_file = reader.read_all()
    with pa.ipc.open_stream(str(outputs["arrow-ipc-stream"] / "train.arrow")) as reader:
        assert reader.read_all().equals(ipc_file)
    if _HAS_LANCE:
        lance = pytest.importorskip("lance")
        assert lance.dataset(outputs["lance"] / "train.lance").to_table().equals(ipc_file)
    assert download_dataset(source, format="arrow", cache_dir=tmp_path, offline=True) == (
        outputs["arrow-ipc-file"]
    )

    args = ["list", "--cache-dir", str(tmp_path)]
    for flags in ([], ["--all"]):
        assert main([*args, "--json", *flags]) == 0
        [row] = json.loads(capsys.readouterr().out)
        assert {variant["formats"][0] for variant in row["prepared_variants"]} == set(formats)
        assert row["prepared"]["formats"] == ["arrow-ipc-file"]
        assert row["original"]["path"] == str(raw)

        assert main([*args, *flags]) == 0
        _, _, dataset_row = capsys.readouterr().out.splitlines()
        assert ", ".join(formats) in dataset_row
    assert raw.read_bytes() == content
    assert requests == [route]

    query = ["path", row["name"], "--cache-dir", str(tmp_path), "--split", "train"]
    assert main([*query, "--format", "arrow", "--unique"]) == 0
    assert capsys.readouterr().out.splitlines() == [str(outputs["arrow-ipc-file"] / "train.arrow")]
    assert main(query) == 0
    assert capsys.readouterr().out.splitlines() == [str(outputs["arrow-ipc-file"] / "train.arrow")]
    assert main([*query, "--unique"]) == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert f"found {len(formats)}" in captured.err
    assert main([*query[:-1], "missing"]) == 1
    assert "with split" in capsys.readouterr().err

    assert main(["info", row["name"], "--cache-dir", str(tmp_path)]) == 0
    info = capsys.readouterr().out
    assert f"Source: {source}" in info
    assert f"Original (jsonl): {raw}" in info
    monkeypatch.setenv("NO_COLOR", "1")
    info_args = ["info", row["name"], "--cache-dir", str(tmp_path)]
    assert main([*info_args, "--color", "always"]) == 0
    colored_info = capsys.readouterr().out
    assert "\x1b[36m" in colored_info
    assert "\x1b[32m" in colored_info
    assert "\x1b[33m" in colored_info
    assert main([*info_args, "--color", "never"]) == 0
    assert capsys.readouterr().out == info
    assert main([*args, "--color", "always"]) == 0
    assert "\x1b[33m" in capsys.readouterr().out
    assert main([*args, "--color", "never"]) == 0
    assert "\x1b[" not in capsys.readouterr().out
    for format, path in outputs.items():
        assert f"Prepared ({format}): {path}" in info
        assert f"  train: {path / ('train.lance' if format == 'lance' else 'train.arrow')}" in info


def test_cli_list_merges_variants_by_dataset_name(tmp_path: Path, capsys) -> None:
    from rivet._cli import main

    for key in ("first", "second"):
        entry = tmp_path / "downloads" / "http" / key
        entry.mkdir(parents=True)
        (entry / "dataset-name").write_text("reviews")
        (entry / "artifact").write_text("reviews.jsonl")
        (entry / "reviews.jsonl").write_text("{}\n")
        (entry / "download.json").write_text(json.dumps({
            "version": 1,
            "provider": "http",
            "sha256": hashlib.sha256(b"{}\n").hexdigest(),
            "files": [["reviews.jsonl", 3]],
        }))

    prepared = tmp_path / "reviews" / ("a" * 64)
    (prepared / "train.lance").mkdir(parents=True)
    (prepared / "dataset.json").write_text(
        json.dumps({"format_version": 2, "dataset": {"name": "fixture"}, "splits": {"train": {"uri": "train.lance"}}})
    )
    args = ["list", "--json", "--cache-dir", str(tmp_path)]
    assert main(args) == 0
    [row] = json.loads(capsys.readouterr().out)
    assert row["name"] == "reviews"
    assert row["original"]["formats"] == ["jsonl"]
    assert row["prepared"]["path"] == str(prepared)

    assert main(["list", "--cache-dir", str(tmp_path)]) == 0
    table = capsys.readouterr().out
    assert "ORIGINAL FORMAT" in table and "PREPARED FORMAT" in table
    assert "PATH" not in table and prepared.name not in table

    assert main([*args, "--all"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 3

    query = ["path", "reviews", "--cache-dir", str(tmp_path)]
    assert main(query) == 0
    assert capsys.readouterr().out.splitlines() == [str(prepared)]
    assert main([*query, "--format", "lance"]) == 0
    assert capsys.readouterr().out.splitlines() == [str(prepared)]
    assert main([*query, "--format", "raw"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        str(tmp_path / "downloads" / "http" / key / "reviews.jsonl")
        for key in ("first", "second")
    ]
    assert main([*query, "--format", "raw", "--unique"]) == 1
    ambiguous = capsys.readouterr()
    assert ambiguous.out == ""
    assert "found 2" in ambiguous.err
    assert main([*query, "--format", "arrow"]) == 1
    missing = capsys.readouterr()
    assert missing.out == ""
    assert "no matching cached dataset" in missing.err


def test_prepare_hub_dataset_preserves_parquet_features(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = tmp_path / "source"
    source.mkdir()
    features = b'{"info":{"features":{"label":{"_type":"ClassLabel","names":["a","b"]}}}}'
    train = pa.table({"label": [0, 1]}).replace_schema_metadata(
        {b"huggingface": features}
    )
    with pq.ParquetWriter(
        source / "train.parquet", train.schema, store_schema=False
    ) as writer:
        writer.add_key_value_metadata({b"huggingface": features})
        writer.write_table(train)
    (source / "evaluation.csv").write_text("label\n1\n", encoding="utf-8")

    output = tmp_path / "prepared"
    paths = rivet.prepare_hub_dataset(
        source,
        output,
        data_files={"train": "train.parquet", "validation": "evaluation.csv"},
    )

    assert paths == [
        output / "data/train-00000-of-00001.parquet",
        output / "data/validation-00000-of-00001.parquet",
    ]
    assert pq.read_table(paths[0]).equals(train, check_metadata=True)
    assert pq.read_table(paths[1]).to_pydict() == {"label": [1]}


def test_prepare_hub_dataset_from_image_folders(tmp_path: Path) -> None:
    import pyarrow.parquet as pq

    source = tmp_path / "source"
    samples = {
        "train/zebra/z.jpg": b"zebra",
        "train/ant/nested/a.PNG": b"ant",
        "val/zebra/v.webp": b"validation zebra",
        "train/ant/.hidden.jpg": b"ignored",
    }
    for relative, payload in samples.items():
        image = source / relative
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(payload)

    train_file, validation_file = rivet.prepare_hub_dataset(source, tmp_path / "hub")
    assert train_file.name == "train-00000-of-00001.parquet"
    assert validation_file.name == "validation-00000-of-00001.parquet"
    train, validation = [pq.read_table(path) for path in (train_file, validation_file)]
    assert train["image"].to_pylist() == [
        {"bytes": b"ant", "path": None},
        {"bytes": b"zebra", "path": None},
    ]
    assert train["label"].to_pylist() == [0, 1]
    assert validation["label"].to_pylist() == [1]
    assert validation["image"].to_pylist() == [{"bytes": b"validation zebra", "path": None}]
    for table in train, validation:
        features = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]
        assert features == {
            "image": {"_type": "Image"},
            "label": {"_type": "ClassLabel", "names": ["ant", "zebra"]},
        }

    flat = tmp_path / "flat"
    flat.mkdir()
    (flat / "a.jpg").write_bytes(b"image")
    (path,) = rivet.prepare_hub_dataset(flat, tmp_path / "flat_hub")
    assert pq.read_table(path).to_pydict() == {"image": [{"bytes": b"image", "path": None}]}


def test_prepare_hub_dataset_shards_preserve_row_order(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = tmp_path / "source"
    source.mkdir()
    pq.write_table(pa.table({"id": range(4001)}), source / "train-0.parquet")
    pq.write_table(pa.table({"id": range(4001, 8195)}), source / "train-1.parquet")
    pq.write_table(pa.table({"id": range(12)}), source / "test.parquet")

    paths = rivet.prepare_hub_dataset(source, tmp_path / "exact", num_shards=3)
    for split, rows, sizes in [
        ("train", 8195, [2732, 2732, 2731]),
        ("test", 12, [4, 4, 4]),
    ]:
        shards = [path for path in paths if path.name.startswith(split + "-")]
        assert [path.name for path in shards] == [
            f"{split}-{i:05}-of-00003.parquet" for i in range(3)
        ]
        tables = [pq.read_table(path) for path in shards]
        assert [len(table) for table in tables] == sizes
        assert pa.concat_tables(tables)["id"].to_pylist() == list(range(rows))

    paths = rivet.prepare_hub_dataset(
        source / "train-0.parquet", tmp_path / "estimated", max_shard_size=16_000
    )
    assert len(paths) > 1
    assert pa.concat_tables([pq.read_table(path) for path in paths])[
        "id"
    ].to_pylist() == list(range(4001))

    with pytest.raises(ValueError, match="mutually exclusive"):
        rivet.prepare_hub_dataset(
            source, tmp_path / "conflict", num_shards=2, max_shard_size=16_000
        )
    with pytest.raises(ValueError, match="cannot exceed"):
        rivet.prepare_hub_dataset(source, tmp_path / "too_many", num_shards=13)
    assert not (tmp_path / "too_many").exists()


def test_prepare_hub_dataset_shards_at_exact_byte_target(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = tmp_path / "train.parquet"
    pq.write_table(pa.table({"id": pa.array(range(4), type=pa.int64())}), source)

    exact = rivet.prepare_hub_dataset(source, tmp_path / "exact", max_shard_size=32)
    assert [pq.read_table(path)["id"].to_pylist() for path in exact] == [[0, 1], [2, 3]]
    above = rivet.prepare_hub_dataset(source, tmp_path / "above", max_shard_size=33)
    assert len(above) == 1


def test_cli_color_modes(tmp_path: Path, capsys, monkeypatch) -> None:
    from rivet._cli import main

    cache = ["--cache-dir", str(tmp_path)]
    monkeypatch.setenv("NO_COLOR", "1")
    assert main(["--color=always", "--help"]) == 0
    help_output = capsys.readouterr().out
    for command in ("list", "path", "info", "download", "delete", "help"):
        assert f"\x1b[1m\x1b[36m{command}\x1b[0m" in help_output
    assert main(["path", "--color", "never", "--help"]) == 0
    assert "\x1b[" not in capsys.readouterr().out

    assert main(["path", "missing", *cache, "--color", "always"]) == 1
    assert "\x1b[" in capsys.readouterr().err
    assert main(["--color", "never", "path", "missing", *cache]) == 1
    assert "\x1b[" not in capsys.readouterr().err
    assert main(["--color", "always", "path"]) == 2
    assert "\x1b[" in capsys.readouterr().err

    assert main(["list", "--json", *cache, "--color", "always"]) == 0
    assert capsys.readouterr().out == "[]\n"


@pytest.mark.skipif(_HAS_LANCE, reason="Rivet built with Lance")
def test_lance_requires_explicit_build_feature(tmp_path, server) -> None:
    endpoint, _, requests = server
    source = endpoint + "/train.parquet"
    with pytest.raises(ValueError, match="requires the lance feature"):
        download_dataset(source, cache_dir=tmp_path, format="lance")
    assert not requests
    assert not list(tmp_path.iterdir())

    local = tmp_path / "train.lance"
    local.mkdir()
    with pytest.raises(ValueError, match="requires the lance feature"):
        rivet.load_dataset(local)
    with pytest.raises(ValueError, match="requires the lance feature"):
        rivet.LanceDataset(local)
    with pytest.raises(ValueError, match="requires the lance feature"):
        rivet.convert_imagefolder_lance(tmp_path, local)


def test_delete_cached_dataset_by_name_and_format(tmp_path: Path, server, capsys) -> None:
    from rivet._cli import main

    endpoint, routes, requests = server
    names = ["/a/reviews.jsonl", "/b/reviews.jsonl"]
    for route in names:
        routes[route] = (200, {}, b'{"text":"example"}\n')
    first, second = (endpoint + route for route in names)
    raw = download_dataset(first, cache_dir=tmp_path)
    other_raw = download_dataset(second, cache_dir=tmp_path)
    index = tmp_path / "manifests"
    index.mkdir()
    (index / "imports.json").write_text(json.dumps({"datasets": {
        "other-source": {"path": str(other_raw)},
        "reviews-jsonl": {"path": str(raw), "revision": "fixture-revision"},
    }}))
    arrow = download_dataset(first, cache_dir=tmp_path, format="arrow")
    stream = download_dataset(first, cache_dir=tmp_path, format="arrow-ipc-stream")
    other_arrow = download_dataset(second, cache_dir=tmp_path, format="arrow")

    args = ["delete", "reviews-jsonl", "--cache-dir", str(tmp_path)]
    assert main(["info", *args[1:]]) == 0
    assert "Revision: fixture-revision" in capsys.readouterr().out
    assert main([*args, "--format", "arrow-ipc-stream", "--dry-run"]) == 0
    assert capsys.readouterr().out.splitlines() == [str(stream)]
    assert main([*args, "--dry-run"]) == 0
    assert set(capsys.readouterr().out.splitlines()) == {str(raw.parents[1]), str(arrow), str(stream)}
    assert stream.is_dir() and arrow.is_dir() and raw.is_file()
    assert main([*args, "--format", "arrow-ipc-stream"]) == 0
    assert "Deleted 1 cache entry" in capsys.readouterr().out
    assert not stream.exists()
    assert raw.is_file() and arrow.is_dir() and other_arrow.is_dir()

    native = arrow.parent / ("b" * 64)
    native.mkdir()
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    (unrelated / "keep").write_text("outside the bundle")
    (native / "train.lance").symlink_to(unrelated, target_is_directory=True)
    (native / "dataset.json").write_text(
        json.dumps({"format_version": 2, "dataset": {"name": "fixture"}, "splits": {"train": {"uri": "train.lance"}}})
    )
    (native / "download-artifact").write_text(str(raw.relative_to(tmp_path / "downloads")))
    assert all(entry["path"] != native for entry in rivet.list_datasets(tmp_path))
    with pytest.raises(FileNotFoundError):
        rivet.delete_dataset("reviews-jsonl", cache_dir=tmp_path, format="lance")
    assert native.exists() and raw.is_file()
    assert (unrelated / "keep").read_text() == "outside the bundle"

    assert rivet.delete_dataset("reviews-jsonl", cache_dir=tmp_path) == 2
    assert not raw.parent.parent.exists()
    assert not arrow.exists()
    assert other_raw.is_file() and other_arrow.is_dir()
    assert main(args) == 1
    assert "no matching cached dataset entries" in capsys.readouterr().err
    assert requests == names


def test_load_dataset_selects_and_converts_ipc_formats(tmp_path: Path, server) -> None:
    import pyarrow as pa

    endpoint, routes, requests = server
    source = endpoint + "/train.arrow"
    table = pa.table({"image": [b"encoded"], "label": [7]})
    data = io.BytesIO()
    with pa.ipc.new_stream(data, table.schema) as writer:
        writer.write_table(table)
    routes["/train.arrow"] = (200, {}, data.getvalue())

    cache = tmp_path / "cache"
    loaded = rivet.load_dataset(
        source, format="arrow-ipc-stream", split="train", cache_dir=cache
    )
    assert loaded.get_encoded(0)["label"] == 7
    stream = download_dataset(
        source, format="arrow-ipc-stream", cache_dir=cache, offline=True
    )
    assert loaded.path == stream / "train.arrow"
    assert loaded.cache("encoded").path == loaded.path
    assert (stream / "train.arrow").read_bytes() == data.getvalue()
    with pa.ipc.open_stream(str(stream / "train.arrow")) as reader:
        assert reader.read_all().equals(table)
    assert requests == ["/train.arrow"]

    local_cache = tmp_path / "local-cache"
    assert rivet.load_dataset(
        stream, format="arrow-ipc-stream", split="train", cache_dir=local_cache
    ).get_encoded(0)["label"] == 7
    assert not local_cache.exists()

    for _ in range(2):
        assert rivet.load_dataset(stream, split="train", cache_dir=local_cache).get_encoded(0)[
            "label"
        ] == 7
    (converted,) = local_cache.rglob("train.arrow")
    with pa.ipc.open_file(str(converted)) as reader:
        assert reader.read_all().equals(table)


@requires_lance
def test_load_dataset_converts_arrow_file_to_lance(tmp_path: Path) -> None:
    import pyarrow as pa

    source = tmp_path / "images.arrow"
    table = pa.table({"image": [b"encoded"], "label": [7]})
    with pa.ipc.new_file(str(source), table.schema) as writer:
        writer.write_table(table)

    cache = tmp_path / "cache"
    dataset = rivet.load_dataset(source, format="lance", cache_dir=cache)
    assert dataset.path.suffix == ".lance"
    assert dataset.get_encoded(0)["label"] == 7
    assert rivet.load_dataset(dataset.path, cache_dir=cache).get_encoded(0)["label"] == 7
    (converted,) = cache.rglob("train.arrow")
    with pa.ipc.open_file(str(converted)) as reader:
        assert reader.read_all().equals(table)

def test_same_format_ipc_file_preserves_bytes_and_counts_batches(tmp_path, server):
    import pyarrow as pa

    data = pa.table({"label": [1, 2, 3]})
    buffer = io.BytesIO()
    with pa.ipc.new_file(buffer, data.schema, options=pa.ipc.IpcWriteOptions(compression="lz4")) as writer:
        writer.write_table(data, max_chunksize=2)
    endpoint, routes, _ = server
    original = buffer.getvalue()
    routes["/train.arrow"] = (200, {}, original)
    prepared = download_dataset(endpoint + "/train.arrow", cache_dir=tmp_path, format="arrow")
    assert (prepared / "train.arrow").read_bytes() == original
    manifest = json.loads((prepared / "dataset.json").read_text())
    assert manifest["splits"]["train"]["num_rows"] == 3


def test_local_prepare_only_fingerprints_selected_files(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = tmp_path / "source"
    source.mkdir()

    def write_shard(name, label):
        pq.write_table(pa.table({"image": [b"encoded"], "label": [label]}), source / name)

    write_shard("train-0.parquet", 1)
    options = {"cache_dir": source, "data_files": {"train": "train-*.parquet"}}
    output = source / ".local-prepared"

    def prepare():
        return rivet.load_dataset(source, split="train", **options)

    def variants():
        return set(output.glob("*/*/dataset.json"))

    assert len(prepare()) == 1
    initial = variants()
    assert len(initial) == 1
    (source / "ignored.jsonl").write_text('{"label":9}\n')
    (source / "dataset.json").write_text("unused manifest")
    assert len(prepare()) == 1
    assert variants() == initial
    write_shard("train-1.parquet", 2)
    assert len(prepare()) == 2
    assert len(variants()) == 2
    (source / "train-1.parquet").unlink()
    assert len(prepare()) == 1
    assert len(variants()) == 2
    write_shard("train-0.parquet", 10)
    assert len(prepare()) == 1
    assert len(variants()) == 3

@pytest.mark.parametrize("backend", ["file", "s3"])
def test_storage_directory_load_and_refresh(backend, monkeypatch, tmp_path, server):
    import pyarrow as pa
    import pyarrow.parquet as pq

    endpoint, routes, requests = server
    directory = tmp_path / "source"
    name = "nested/train.parquet"
    if backend == "file":
        (directory / "nested").mkdir(parents=True)
        source = directory.as_uri()
    else:
        monkeypatch.setenv("AWS_ENDPOINT_URL_S3", endpoint)
        monkeypatch.setenv("AWS_REGION", "us-east-1")
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "rivet-test")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "rivet-test-secret")
        source = "s3://datasets/source/"
    options = {"cache_dir": tmp_path / "cache"}
    selection = {"split": "train", "data_files": {"train": name}}

    def write_version(label):
        output = io.BytesIO()
        pq.write_table(pa.table({"image": [b"encoded"], "label": [label]}), output)
        content = output.getvalue()
        if backend == "file":
            (directory / name).write_bytes(content)
            return

        etag = f'"version-{label}"'
        listing = (
            "<ListBucketResult><IsTruncated>false</IsTruncated><Contents>"
            f"<Key>source/{name}</Key><Size>{len(content)}</Size><ETag>{etag}</ETag>"
            "<LastModified>2026-01-01T00:00:00Z</LastModified>"
            "</Contents></ListBucketResult>"
        ).encode()

        retry_once = label == 1

        def list_objects(headers):
            nonlocal retry_once
            assert headers["Authorization"].startswith("AWS4-HMAC-SHA256 ")
            if retry_once:
                retry_once = False
                return 503, {}, b"<Error><Code>SlowDown</Code></Error>"
            return 200, {"Content-Type": "application/xml"}, listing

        def read_object(headers):
            assert headers["If-Match"] == etag
            return 200, {"Content-Length": str(len(content)), "ETag": etag}, content

        routes["/datasets?list-type=2&prefix=source/"] = list_objects
        routes[f"/datasets/source/{name}"] = read_object

    with pytest.raises(FileNotFoundError):
        download_dataset(source, offline=True, **options)
    write_version(1)
    first = download_dataset(source, **options)
    loaded = rivet.load_dataset(source, **selection, **options)
    assert loaded.get_encoded(0)["label"] == 1
    write_version(2)
    request_count = len(requests)
    assert download_dataset(source, offline=True, **options) == first
    assert len(requests) == request_count

    second = download_dataset(source, refresh=True, **options)
    assert second != first
    assert download_dataset(source, refresh=True, **options) == second
    request_count = len(requests)
    loaded = rivet.load_dataset(second, offline=True, **selection, **options)
    assert loaded.get_encoded(0)["label"] == 2
    assert len(requests) == request_count
    assert pq.read_table(first / name)["label"].to_pylist() == [1]
    assert {
        row["provider"]
        for row in rivet.list_datasets(options["cache_dir"])
        if row["kind"] == "download"
    } == {backend}


@pytest.mark.parametrize("backend", ["http", "hf", "s3"])
@pytest.mark.parametrize(
    ("file_format", "use_proxy"),
    [("parquet", False), ("ipc-file", False), ("ipc-stream", False), ("parquet", True)],
)
def test_remote_memory_load_only_reads_requested_split(
    backend, file_format, use_proxy, monkeypatch, tmp_path, server
):
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.table({"img": [{"bytes": b"one"}, {"bytes": b"two"}], "label": [3, 7]})
    output = io.BytesIO()
    if file_format == "parquet":
        pq.write_table(table, output)
        ext = "parquet"
    else:
        new_writer = pa.ipc.new_file if file_format == "ipc-file" else pa.ipc.new_stream
        with new_writer(output, table.schema) as writer:
            writer.write_table(table)
        ext = "arrow"
    content = output.getvalue()
    endpoint, routes, requests = server
    if use_proxy:
        monkeypatch.delenv("REQUEST_METHOD", raising=False)
        monkeypatch.setenv("HTTP_PROXY", endpoint)
        monkeypatch.setenv("NO_PROXY", "")
        endpoint = "http://rivet-proxy-test.invalid"
    selected = f"nested/train-000.{ext}"
    other = f"nested/test-000.{ext}"
    etag = '"shard-1"'
    commit = "a" * 40
    if backend == "http":
        source = f"{endpoint}/{selected}?token=a%2Bb"
        route = f"/{selected}?token=a%2Bb"
    elif backend == "hf":
        monkeypatch.setenv("HF_ENDPOINT", endpoint)
        monkeypatch.setenv("HF_TOKEN", "rivet-test")
        monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
        monkeypatch.setenv("RIVET_HF_BACKEND", "opendal")
        source = "hf:owner/data"
        api = "/api/datasets/owner/data"
        routes[f"{api}/revision/main"] = (200, {}, json.dumps({"sha": commit}).encode())
        routes[f"{api}/tree/{commit}?recursive=true&expand=false"] = (
            200,
            {},
            json.dumps([
                {"type": "file", "path": selected, "lfs": {
                    "size": len(content), "oid": hashlib.sha256(content).hexdigest(),
                }},
                {"type": "file", "path": other},
            ]).encode(),
        )
        route = f"/datasets/owner/data/resolve/{commit}/{selected}"
    else:
        monkeypatch.setenv("AWS_ENDPOINT_URL_S3", endpoint)
        monkeypatch.setenv("AWS_REGION", "us-east-1")
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "rivet-test")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "rivet-test-secret")
        source = "s3://datasets/source/"
        listing = "".join(
            f"<Contents><Key>source/{name}</Key><Size>{len(content)}</Size>"
            f"<ETag>{etag}</ETag><LastModified>2026-01-01T00:00:00Z</LastModified>"
            "</Contents>"
            for name in [selected, other]
        )
        routes["/datasets?list-type=2&prefix=source/"] = (
            200,
            {"Content-Type": "application/xml"},
            f"<ListBucketResult><IsTruncated>false</IsTruncated>{listing}</ListBucketResult>".encode(),
        )
        route = f"/datasets/source/{selected}"

    def read(headers):
        if backend == "hf":
            assert headers.get("Accept") != "application/vnd.xet-fileinfo+json"
        if backend == "s3":
            assert headers["If-Match"] == etag
        return 200, {"Content-Length": str(len(content)), "ETag": etag}, content

    routes[route] = read
    if use_proxy:
        proxy_routes = {endpoint + path: response for path, response in routes.items()}
        routes.clear()
        routes.update(proxy_routes)
        route = endpoint + route
    cache_dir = tmp_path / "cache"
    dataset = rivet.load_dataset(source, split="train", storage="memory", cache_dir=cache_dir)
    assert [(dataset.get_encoded(i)["image"], dataset.get_encoded(i)["label"]) for i in range(2)] == [
        (b"one", 3), (b"two", 7),
    ]
    assert not cache_dir.exists()
    assert dataset.path is None
    assert dataset.cache("encoded").path is None
    assert not any(other in request for request in requests)
    assert requests.count(route) == 1

    with pytest.raises(OSError, match="memory_limit_bytes"):
        rivet.load_dataset(
            source, split="train", storage="memory", memory_limit_bytes=len(content),
            cache_dir=cache_dir,
        )
    assert not cache_dir.exists()
