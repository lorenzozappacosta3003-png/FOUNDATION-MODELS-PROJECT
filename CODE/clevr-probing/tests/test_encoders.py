"""Estrazione con modelli minuscoli a pesi casuali: niente download, niente GPU."""
import copy
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from src import evaluate, extract, models, update_feats
from src.common import feat_dir, load_config
from src.labels import build
from tests import synth


class FakeTokenizer:
    """Come i tokenizer veri: riempie fino a max_length e produce anche la attention_mask."""
    def __call__(self, texts, padding=True, max_length=None, truncation=False, return_tensors="pt", **kw):
        from transformers import BatchEncoding
        ids = [[3 + (ord(c) % 90) for c in t][:60] + [2] for t in texts]
        n = max_length if padding == "max_length" else max(map(len, ids))
        return BatchEncoding({"input_ids": torch.tensor([i + [1] * (n - len(i)) for i in ids]),
                              "attention_mask": torch.tensor([[1] * len(i) + [0] * (n - len(i)) for i in ids])})


def tiny_encoder(name, spec, device="cpu", seed=0, dtype="float32"):
    from transformers import CLIPConfig, CLIPModel, Dinov2Config, Dinov2Model, SiglipConfig, SiglipModel
    torch.manual_seed(seed)
    v = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=8, num_attention_heads=2, patch_size=14, image_size=224)
    t = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, vocab_size=100,
             max_position_embeddings=64)
    kind, tok = spec["kind"], None
    if kind == "siglip":
        v.update(patch_size=16, image_size=256)
        m, tok = SiglipModel(SiglipConfig(text_config=t, vision_config=v)), FakeTokenizer()
    elif kind == "clip":
        t.update(bos_token_id=0, eos_token_id=2, pad_token_id=1)
        m, tok = CLIPModel(CLIPConfig(text_config=t, vision_config=v, projection_dim=32)), FakeTokenizer()
    else:
        m = Dinov2Model(Dinov2Config(hidden_size=32, num_hidden_layers=8, num_attention_heads=2, patch_size=14, image_size=224))
    return models.Encoder(kind, m.eval(), v["patch_size"], 8, tok)


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    c = load_config("config.yaml", "large")
    c["paths"] = {"data_dir": str(tmp_path / "data"), "work_dir": str(tmp_path / "work")}
    c["extract"].update(num_workers=0, penultimate=False)
    synth.make_clevr(tmp_path / "data", n=40)
    build(c)
    monkeypatch.setattr(models, "build_encoder", tiny_encoder)
    return c


def run_extract(cfg, name, force=False):
    images = [f"CLEVR_val_{i:06d}.png" for i in range(40)]
    from pathlib import Path
    extract.extract_model(cfg, name, "low", images, Path(cfg["paths"]["data_dir"]) / "images" / "val", "cpu", False, force)


def test_siglip_text_has_no_attention_mask():
    enc = tiny_encoder("siglip", {"kind": "siglip"})
    seen = {}
    enc.model.text_model.register_forward_pre_hook(lambda m, a, kw: seen.update(kw), with_kwargs=True)
    got = enc.encode_text(["A red cube"])
    assert seen.get("attention_mask") is None and seen["input_ids"].shape == (1, 64)
    tok = enc.tokenizer(["a red cube"], padding="max_length", max_length=64)
    with torch.no_grad():
        masked = enc.model.text_model(input_ids=tok["input_ids"], attention_mask=tok["attention_mask"]).pooler_output
    assert not torch.allclose(got, masked, atol=1e-4)      # la maschera cambia davvero l'embedding


@pytest.mark.parametrize("name", ["clip", "siglip", "dinov2", "randvit"])
def test_penultimate_update_equals_full_extraction(cfg, name):
    run_extract(cfg, name)
    d = feat_dir(cfg, name, "low")
    before = {p.name: p.read_bytes() for p in d.glob("*.npy")}
    assert not (d / "patchmean_L7.npy").exists()
    enc = tiny_encoder(name, cfg["models"][name])
    update_feats.update_penultimate(cfg, name, enc, "cpu")
    assert all((d / k).read_bytes() == v for k, v in before.items())       # i file vecchi non cambiano
    added = {k: np.load(d / f"{k}.npy") for k in ["patchmean_L7"] + (["cls_L7"] if enc.has_cls else [])}
    full = copy.deepcopy(cfg)
    full["paths"]["work_dir"] += "_full"
    full["extract"]["penultimate"] = True
    import shutil
    shutil.copytree(cfg["paths"]["work_dir"], full["paths"]["work_dir"])
    run_extract(full, name, force=True)
    for k, a in added.items():
        assert np.allclose(a, np.load(feat_dir(full, name, "low") / f"{k}.npy"), atol=1e-5)
    meta = json.loads((d / "meta.json").read_text())
    assert evaluate.resolve_key(meta, "patchmean", "penultimate") == "patchmean_L7"
    assert evaluate.resolve_key(meta, "patchmean", 1.0) == "patchmean_L8"


def test_penultimate_stops_if_model_differs(cfg):
    run_extract(cfg, "dinov2")
    before = (feat_dir(cfg, "dinov2", "low") / "meta.json").read_text()
    other = tiny_encoder("dinov2", cfg["models"]["dinov2"], seed=1)
    with pytest.raises(SystemExit, match="non coincide"):
        update_feats.update_penultimate(cfg, "dinov2", other, "cpu")
    assert (feat_dir(cfg, "dinov2", "low") / "meta.json").read_text() == before
    assert not (feat_dir(cfg, "dinov2", "low") / "patchmean_L7.npy").exists()


def test_text_update_keeps_backup(cfg):
    run_extract(cfg, "siglip")
    p = feat_dir(cfg, "siglip", "low").parent / "text_embeds.npz"
    old = {k: v + 1 for k, v in np.load(p).items()}
    np.savez(p, **old)
    enc = tiny_encoder("siglip", cfg["models"]["siglip"])
    update_feats.update_text(cfg, "siglip", enc)
    new = np.load(p)
    assert np.allclose(np.linalg.norm(new["left_color"], axis=1), 1, atol=1e-5)
    assert np.allclose(np.load(p.with_name("text_embeds_old.npz"))["left_color"], old["left_color"])


def test_penultimate_missing_is_skipped():
    meta = {"keys": ["patchmean_L18", "patchmean_L24"], "layers": [18, 24], "n_layers": 24}
    assert evaluate.resolve_key(meta, "patchmean", "penultimate") is None
