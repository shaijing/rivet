from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import rivet
from rivet import Generator, RandomContext, Tensor


def test_generator_replays_scalar_and_tensor_draws():
    g = Generator(42)
    assert g.next_f64() == 0.7415648787718233
    saved = g.state
    words = [g.next_u64() for _ in range(8)]
    g.set_state(saved)
    assert [g.next_u32() for _ in range(8)] == [v >> 32 for v in words]
    g.set_state(saved)
    values = [g.next_f32() for _ in range(8)]
    g.set_state(saved)
    np.testing.assert_array_equal(Tensor.rand((8,), generator=g).numpy(), values)
    assert g.gen_range_usize(2, 3) == 2
    assert not g.gen_bool(0) and g.gen_bool(1)
    saved = g.state
    with pytest.raises(ValueError):
        g.gen_range_usize(5, 5)
    with pytest.raises(ValueError):
        g.gen_bool(float("nan"))
    assert g.state == saved


def test_context_domains_return_fresh_generators():
    ctx = RandomContext(42, epoch=3)
    assert (ctx.global_seed, ctx.epoch) == (42, 3)
    assert ctx.tensor_stream().state == 9982505780068246779
    assert ctx.sampler_stream().state == 8690176157276457605
    transform = ctx.stream(7, "RandomCrop")
    assert isinstance(transform, Generator)
    assert transform.next_u64() == 5533641612311874201
    assert ctx.stream(7, "RandomCrop").next_u64() == 5533641612311874201
    assert ctx.stream(7, "RandomCrop", 1).state != ctx.stream(7, "RandomCrop").state
    assert ctx.with_epoch(4).tensor_stream().state != ctx.tensor_stream().state
    assert ctx.epoch == 3
    items = list(range(20))
    ctx.sampler_stream().shuffle(items)
    assert items == Tensor.randperm(20, generator=ctx.sampler_stream()).numpy().tolist()


def test_pipelines_share_sampler_order_across_workers(tmp_path):
    folder = tmp_path / "images"
    (folder / "class").mkdir(parents=True)
    samples = []
    for i in range(12):
        image = np.full((3, 4, 3), i, dtype=np.uint8)
        Image.fromarray(image).save(folder / "class" / f"{i:02}.png")
        samples.append(rivet.vision.AnnotatedSample(image))
    source = tmp_path / "rows.txt"
    source.write_text("hello\n" * len(samples), encoding="utf-8")
    tokenizer = rivet.text.TextTokenizer.from_file(
        Path(__file__).resolve().parents[1]
        / "crates/rivet-text/tests/fixtures/wordlevel.json"
    )
    text = rivet.text.TextPipeline(rivet.text.TextDataset.from_files(source), tokenizer)
    images = rivet.vision.scan_image_folder(folder).decode_image()
    structured = rivet.vision.StructuredPipeline(samples)
    for epoch in [0, 3]:
        stream = RandomContext(17, epoch).sampler_stream()
        expected = Tensor.randperm(len(samples), generator=stream).numpy().tolist()
        batches = text.shuffle(17).epoch(epoch).batch(5)
        assert [i for batch in batches for i in batch["source_indices"]] == expected
        for pipeline in [images, structured]:
            for workers in [0, 2]:
                batches = (
                    pipeline.shuffle().seed(17).epoch(epoch).workers(workers).batch(5)
                )
                assert [
                    int(i)
                    for batch in batches.execute()
                    for i in batch["images"][:, 0, 0, 0]
                ] == expected


def test_functional_rng_ir_replay_and_validation():
    state = Tensor.rng_state(2**64 - 1)
    program = rivet.make_ir(lambda s: s.rng_randint(-9, 11, (7,)), state)
    for seed in (2**64 - 1, 10):
        g = Generator(seed)
        values, next_state = program(Tensor.rng_state(seed))
        expected = Tensor.randint(-9, 11, (7,), generator=g)
        np.testing.assert_array_equal(values.numpy(), expected.numpy())
        np.testing.assert_array_equal(
            next_state.numpy(), Tensor.rng_state(g.state).numpy()
        )
    with pytest.raises(ValueError):
        state.rng_randint(2, 2, (3,))
    values, next_state = Tensor([1], dtype="int64").rng_rand((3,))
    assert values.shape == (1, 3) and next_state.shape == (1,)
    with pytest.raises((ValueError, RuntimeError)):
        Tensor([1], dtype="int32").rng_rand((3,))
