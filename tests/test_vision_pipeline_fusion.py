"""Check automatic image batching against the independent worker path."""

from io import BytesIO

import numpy as np
import pyarrow as pa
import pytest
from PIL import Image

import rivet as rv


@pytest.fixture
def decoded(tmp_path):
    path = tmp_path / "train.arrow"
    data = np.arange(11 * 6 * 7 * 3, dtype=np.uint8).reshape(11, 6, 7, 3)
    encoded = []
    for x in data:
        stream = BytesIO()
        Image.fromarray(x).save(stream, format="PNG")
        encoded.append(stream.getvalue())
    batch = pa.record_batch(
        [pa.array(encoded), pa.array(range(len(data)), type=pa.int32())],
        names=["image", "label"],
    )
    with pa.ipc.new_file(str(path), batch.schema) as writer:
        writer.write_batch(batch)
    return rv.vision.load_dataset(path).cache("decoded", chunk_size=5)


def reference(pipeline):
    loader = pipeline.execute(
        options=rv.vision.ImageOptimizationOptions(tensor_ir=False)
    )
    assert loader.tensor_ir_segments == 0
    return list(loader)


def check_batches(loader, expected, device=None):
    for batch, wanted in zip(loader, expected, strict=True):
        assert batch["layout"] == wanted["layout"]
        for key in ["images", "labels"]:
            values = batch[key]
            if device:
                assert values.device == device
                values = values.cpu().numpy()
            else:
                assert not values.flags.writeable
            assert values.dtype == wanted[key].dtype
            assert values.shape == wanted[key].shape
            if np.issubdtype(values.dtype, np.floating):
                np.testing.assert_allclose(values, wanted[key], rtol=1e-6, atol=1e-6)
            else:
                np.testing.assert_array_equal(values, wanted[key])


@pytest.mark.parametrize("to_tensor", [False, True])
@pytest.mark.parametrize("device", [None, "cpu", "cuda:0"])
def test_auto_batch_pipeline(decoded, device, to_tensor):
    if device == "cuda:0" and not rv.XlaClient.cuda_device_count():
        pytest.skip("requires PJRT CUDA")
    assert rv.vision.ImageOptimizationOptions().tensor_ir
    mean, std = [0.4914, 0.4822, 0.4465], [0.247, 0.2435, 0.2616]
    pipeline = (
        decoded.pipeline()
        .seed(1234)
        .random_crop(5, 4, 2)
        .random_horizontal_flip(0.5)
        .skip(1)
        .shuffle(103)
    )
    if to_tensor:
        pipeline = pipeline.to_tensor().normalize(mean, std)
    else:
        pipeline = pipeline.normalize(mean, std).hwc_to_chw()
    for epoch, workers, depth in [(7, 2, None), (8, 0, 0)]:
        current = pipeline.epoch(epoch).workers(workers).batch(4)
        expected = reference(current)
        assert [len(b["images"]) for b in expected] == [4, 4, 2]
        loader = current.execute(device=device, device_prefetch=depth)
        assert loader.tensor_ir_segments == 1
        check_batches(loader, expected, device)


def test_cuda_contiguous_cache_windows(decoded):
    if not rv.XlaClient.cuda_device_count():
        pytest.skip("requires PJRT CUDA")
    pipeline = decoded.pipeline().seed(17).random_crop(4, 5, 2).batch(2)
    expected = reference(pipeline)
    for depth in (None, 2):
        loader = pipeline.execute(device="cuda:0", device_prefetch=depth)
        check_batches(loader, expected, "cuda:0")


def test_worker_boundary_and_repeat_random_op(decoded):
    pipeline = (
        decoded.pipeline()
        .seed(29)
        .random_crop(5, 5, 1)
        .random_horizontal_flip()
        .resize(6, 6)
        .random_crop(4, 4, 1)
        .random_horizontal_flip()
        .workers(2)
        .batch(4, drop_last=True)
    )
    expected = reference(pipeline)
    assert len(expected) == 2
    loader = pipeline.execute()
    assert loader.tensor_ir_segments == 2
    check_batches(loader, expected)
