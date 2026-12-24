"""Wrapper uniforme per gli encoder. Import di torch/transformers solo qui, in modo pigro."""

class Encoder:
    """Interfaccia comune: __call__(x) -> (hidden_states, pooled, embed)

    hidden_states : tupla (n_layers+1) di tensori [B, T, D]  (indice 0 = embeddings)
    pooled        : [B, D]  output del pooler del modello (CLIP: CLS dopo post-LN; SigLIP: attention pooling;
                    DINOv2: CLS dopo la LayerNorm finale)
    embed         : [B, E] embedding di allineamento col testo (solo CLIP / SigLIP), altrimenti None
    """

    HAS_CLS = {"clip": True, "siglip": False, "dinov2": True, "dinov2reg": True, "randvit": True}

    def __init__(self, kind, model, patch, n_layers, tokenizer=None):
        self.kind, self.model, self.patch, self.n_layers, self.tokenizer = kind, model, patch, n_layers, tokenizer
        self.has_cls = self.HAS_CLS[kind]
        self.has_text = kind in ("clip", "siglip")

    def __call__(self, x):
        import torch
        with torch.no_grad():
            if self.kind == "clip":
                out = self.model.vision_model(
                    pixel_values=x,
                    output_hidden_states=True,
                    interpolate_pos_encoding=True,
                )
                hs = out.hidden_states
                pooled = out.pooler_output
                embed = self.model.visual_projection(pooled)
            elif self.kind == "siglip":
                out = self.model.vision_model(
                    pixel_values=x,
                    output_hidden_states=True,
                    interpolate_pos_encoding=True,
                )
                hs = out.hidden_states
                pooled = out.pooler_output
                embed = pooled
            else:  # dinov2, dinov2reg, randvit
                out = self.model(pixel_values=x, output_hidden_states=True)
                hs = out.hidden_states
                pooled, embed = out.pooler_output, None
        return hs, pooled, embed

    def encode_text(self, texts):
        import torch
        with torch.no_grad():
            dev = next(self.model.parameters()).device

            if self.kind == "clip":
                tok = self.tokenizer(texts, padding=True, return_tensors="pt").to(dev)
                # text_model = CLIPTextTransformer; pooler_output = embedding CLS/EOS
                # text_projection porta nella spazio condiviso con embed visivo
                out = self.model.text_model(**tok)
                pooled = getattr(out, "pooler_output", None)
                if pooled is None:
                    pooled = out[1] if isinstance(out, tuple) else out
                return self.model.text_projection(pooled)

            else:  # siglip
                tok = self.tokenizer(
                    [t.lower() for t in texts],
                    padding="max_length", max_length=64, truncation=True,
                    return_tensors="pt",
                    return_attention_mask=True,   # esplicito: forza la produzione del campo
                ).to(dev)
                kwargs = {"input_ids": tok["input_ids"]}
                if "attention_mask" in tok:
                    kwargs["attention_mask"] = tok["attention_mask"]
                out = self.model.text_model(**kwargs)
                pooled = getattr(out, "pooler_output", None)
                if pooled is None:
                    pooled = out[1] if isinstance(out, tuple) else out
                return pooled

def build_encoder(name: str, spec: dict, device: str, seed: int = 0, dtype: str = "float32") -> Encoder:
    import torch
    from transformers import (AutoModel, AutoTokenizer, CLIPModel, Dinov2Config, Dinov2Model, SiglipModel)

    kind = spec["kind"]
    # WORKFLOW: float32. float16 solo se richiesto in config.yaml (extract.dtype) e solo su GPU.
    dtype = torch.float16 if (dtype == "float16" and device.startswith("cuda")) else torch.float32

    if kind == "randvit":
        a = spec["arch"]
        cfg = Dinov2Config(hidden_size=a["hidden"], num_hidden_layers=a["layers"], num_attention_heads=a["heads"],
                           mlp_ratio=4, patch_size=14, image_size=518)
        torch.manual_seed(seed)
        model = Dinov2Model(cfg)
        patch, n_layers, tok = 14, a["layers"], None
    elif kind == "clip":
        model = CLIPModel.from_pretrained(spec["ckpt"])
        patch, n_layers = model.config.vision_config.patch_size, model.config.vision_config.num_hidden_layers
        tok = AutoTokenizer.from_pretrained(spec["ckpt"])
    elif kind == "siglip":
        model = SiglipModel.from_pretrained(spec["ckpt"])
        patch, n_layers = model.config.vision_config.patch_size, model.config.vision_config.num_hidden_layers
        tok = AutoTokenizer.from_pretrained(spec["ckpt"])
    elif kind == "dinov2":
        model = Dinov2Model.from_pretrained(spec["ckpt"])
        patch, n_layers, tok = model.config.patch_size, model.config.num_hidden_layers, None
    elif kind == "dinov2reg":
        model = AutoModel.from_pretrained(spec["ckpt"])   # Dinov2WithRegistersModel
        patch, n_layers, tok = model.config.patch_size, model.config.num_hidden_layers, None
    else:
        raise ValueError(kind)

    model = model.to(device=device, dtype=dtype).eval()
    return Encoder(kind, model, patch, n_layers, tok)
