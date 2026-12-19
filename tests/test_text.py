from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

import rivet

TOKENIZER = (
    Path(__file__).resolve().parents[1]
    / "crates/rivet-text/tests/fixtures/wordlevel.json"
)


def test_local_text_pipeline(tmp_path):
    text = rivet.text
    first = tmp_path / "first.txt"
    first.write_bytes("hello world\r\ngood\r\n".encode("utf-16"))
    second = tmp_path / "second.txt"
    second.write_bytes("bad".encode("utf-16"))
    dataset = text.TextDataset.from_files([first, second], encoding="utf-16")
    assert list(dataset) == [
        ("hello world", None, None),
        ("good", None, None),
        ("bad", None, None),
    ]
    assert dataset[-1] == ("bad", None, None)
    with pytest.raises(IndexError):
        dataset[-4]

    tokenizer = text.TextTokenizer.from_file(TOKENIZER)
    ids = tokenizer.encode("hello world")["input_ids"]
    assert tokenizer.decode(ids) == "hello world"
    pipeline = (
        text.TextPipeline(dataset, tokenizer)
        .indices([1, 0, 1])
        .truncate(8)
        .padding(tokenizer.token_to_id("[PAD]"))
        .batch(2)
    )
    assert pipeline.output_shape() == (None, None)
    assert "Tokenize(" in pipeline.explain()
    first_batch, tail = pipeline
    assert first_batch["source_indices"] == [1, 0]
    assert tail["source_indices"] == [1]
    assert first_batch["labels"] is None
    assert first_batch["lengths"] == [3, 4]
    assert next(iter(pipeline))["source_indices"] == [1, 0]
    for field in ("input_ids", "attention_mask", "token_type_ids", "position_ids"):
        assert first_batch[field].shape == (2, 4)
        assert first_batch[field].dtype == np.int64
        assert not first_batch[field].flags.writeable
    np.testing.assert_array_equal(
        first_batch["attention_mask"], [[1, 1, 1, 0], [1, 1, 1, 1]]
    )


def test_text_batch_dtypes_left_padding_and_dlpack(tmp_path):
    source = tmp_path / "text.txt"
    source.write_text("good\nhello world\n", encoding="utf-8")
    dataset = rivet.text.TextDataset.from_files(source)
    tokenizer = rivet.text.TextTokenizer.from_file(TOKENIZER)
    pipeline = (
        rivet.text.TextPipeline(dataset, tokenizer)
        .padding(tokenizer.token_to_id("[PAD]"), side="left", pad_to_multiple_of=4)
        .labels("causal_lm", ignore_index=-123)
        .dtypes(input_ids="int32", attention_mask="uint8", labels="int32")
        .batch(2)
    )
    batch = next(iter(pipeline))
    assert batch["input_ids"].dtype == np.int32
    assert batch["attention_mask"].dtype == np.uint8
    assert batch["labels"].dtype == np.int32
    assert batch["position_ids"].dtype == np.int64
    assert batch["lengths"] == [3, 4]
    np.testing.assert_array_equal(batch["attention_mask"], [[0, 1, 1, 1], [1, 1, 1, 1]])
    np.testing.assert_array_equal(batch["position_ids"], [[0, 0, 1, 2], [0, 1, 2, 3]])
    assert batch["labels"][0, 0] == -123
    loader = pipeline.compile()
    dlpack = loader.next_dlpack()
    a = np.from_dlpack(dlpack["input_ids"])
    b = np.from_dlpack(dlpack["input_ids"])
    assert a.ctypes.data == b.ctypes.data
    np.testing.assert_array_equal(a, batch["input_ids"])
    assert dlpack["source_indices"] == [0, 1]
    with pytest.raises(StopIteration):
        loader.next_dlpack()

    torch = pytest.importorskip("torch")
    torch_batch = pipeline.compile().next_torch()
    assert torch_batch["input_ids"].dtype == torch.int32
    assert torch_batch["attention_mask"].dtype == torch.uint8
    assert torch_batch["labels"].tolist() == batch["labels"].tolist()


def test_text_labels_int32_reject_overflow(tmp_path):
    source = tmp_path / "text.jsonl"
    source.write_text('{"text":"hello","label":2147483648}\n', encoding="utf-8")
    dataset = rivet.text.TextDataset.from_records(source, label_column="label")
    tokenizer = rivet.text.TextTokenizer.from_file(TOKENIZER)
    pipeline = rivet.text.TextPipeline(dataset, tokenizer).dtypes(labels="int32")
    with pytest.raises(ValueError, match="does not fit"):
        next(iter(pipeline))


@pytest.mark.parametrize("ipc_writer", [pa.ipc.new_file, pa.ipc.new_stream])
def test_structured_and_arrow_sources(tmp_path, ipc_writer):
    text = rivet.text
    rows = tmp_path / "reviews.jsonl"
    rows.write_text(
        '{"body":"hello","pair":"world","class":2}\n'
        '{"body":"world","pair":"hello","class":4}\n',
        encoding="utf-8",
    )
    arrow = tmp_path / "reviews.arrow"
    batch = pa.record_batch(
        {"body": ["hello", "world"], "pair": ["world", "hello"], "class": [2, 4]}
    )
    with ipc_writer(arrow, batch.schema) as writer:
        writer.write_batch(batch)
    columns = {
        "text_column": "body",
        "text_pair_column": "pair",
        "label_column": "class",
    }
    tokenizer = text.TextTokenizer.from_json(TOKENIZER.read_text(encoding="utf-8"))
    for dataset in (
        text.TextDataset.from_records(str(rows), **columns),
        text.TextDataset.from_arrow(arrow, **columns),
    ):
        assert dataset[0] == ("hello", "world", 2)
        loader = text.TextPipeline(dataset, tokenizer).indices([1, 0]).compile()
        batch = next(loader)
        assert batch["source_indices"] == [1, 0]
        assert batch["labels"].tolist() == [4, 2]
        assert (
            batch["input_ids"][0].tolist()
            == tokenizer.encode("world", "hello")["input_ids"]
        )
        assert next(loader, None) is None
        with pytest.raises(ValueError, match="batch size"):
            text.TextPipeline(dataset, tokenizer).batch(0).compile()
