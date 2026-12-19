from __future__ import annotations

import rivet
from rivet import vision


def test_vision_is_the_canonical_image_namespace() -> None:
    assert "vision" in rivet.__all__
    assert set(vision.__all__).isdisjoint(rivet.__all__)
    for name in vision.__all__:
        assert hasattr(vision, name)
        assert not hasattr(rivet, name)
    assert "ImageOptimizationOptions" in vision.__all__
    assert vision.Transform().hwc_to_chw() is not None
    assert not hasattr(vision, "Compose")
    assert not hasattr(rivet, "Compose")


def test_pipeline_diagnostics_are_removed() -> None:
    from rivet import text

    for cls in (vision.Pipeline, vision.DataLoader, text.TextPipeline, text.TextDataLoader):
        assert not {"explain", "explanation", "profile", "profiling"} & set(dir(cls))
    assert not hasattr(vision.ImageOptimizationOptions(), "record_snapshots")
