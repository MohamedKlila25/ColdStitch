import numpy as np
import pytest

from coldstitch import embeddings


@pytest.mark.vlm
def test_clip_matches_photo_with_its_colour(tmp_path):
    """Downloads the encoder on first use. Run with `pytest -m vlm`."""
    pytest.importorskip("transformers")
    from PIL import Image

    ids = np.array(["0100000001", "0100000002", "0100000003"])
    (tmp_path / "images" / "010").mkdir(parents=True)
    for i, c in zip(ids[:2], ["red", "blue"], strict=True):
        Image.new("RGB", (224, 224), c).save(embeddings.image_path(tmp_path, i))
    txt, img = embeddings.clip_embeddings(
        ids, ["red", "blue", "long text without photo " * 50], tmp_path, "patrickjohncyh/fashion-clip"
    )
    assert (img[2] == 0).all()
    np.testing.assert_allclose(np.linalg.norm(img[:2], axis=1), 1, rtol=1e-3)
    assert ((txt[:2] @ img[:2].T).argmax(1) == [0, 1]).all()
