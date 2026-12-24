"""Preprocessing identico per tutti i modelli (solo numpy/PIL, niente torch)."""
import numpy as np
from PIL import Image

CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
HALF_MEAN, HALF_STD = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)                 # SigLIP
IN_MEAN, IN_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)          # DINOv2 / ImageNet

# Solo per la normalizzazione: il padding e' lo stesso per tutti i modelli (vedi pad_color).
STATS = {
    "clip": (CLIP_MEAN, CLIP_STD),
    "siglip": (HALF_MEAN, HALF_STD),
    "dinov2": (IN_MEAN, IN_STD),
    "dinov2reg": (IN_MEAN, IN_STD),
    "randvit": (IN_MEAN, IN_STD),
    "pixels": (IN_MEAN, IN_STD),
}

W, H = 480, 320          # dimensione delle immagini CLEVR
CORNER = 10              # lato (px) dei quattro angoli usati per il colore di padding


def pad_color(img: Image.Image, corner: int = CORNER) -> tuple:
    """Mediana dei colori dei quattro angoli dell'immagine: e' lo sfondo grigio di CLEVR."""
    a = np.asarray(img.convert("RGB"))
    c = corner
    px = np.concatenate([a[:c, :c], a[:c, -c:], a[-c:, :c], a[-c:, -c:]]).reshape(-1, 3)
    return tuple(int(v) for v in np.median(px, axis=0))


def pad_square(img: Image.Image) -> Image.Image:
    """Padding centrato a quadrato (480x320 -> 480x480, 80 px sopra e sotto) col colore degli angoli."""
    w, h = img.size
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), pad_color(img))
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas


def pad_square_resize(img: Image.Image, res: int) -> Image.Image:
    """Padding identico per tutti i modelli, poi resize bicubico nostro (il processor non ritaglia niente)."""
    return pad_square(img).resize((res, res), Image.BICUBIC)


def to_array(img: Image.Image, mean, std) -> np.ndarray:
    a = np.asarray(img, dtype=np.float32) / 255.0
    a = (a - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
    return a.transpose(2, 0, 1)


def real_patch_mask(grid: int, w: int = W, h: int = H) -> np.ndarray:
    """Maschera booleana [grid*grid], ordine riga per riga: True se la patch si sovrappone all'immagine reale.

    Valori attesi: 192 patch su 16x16 (righe 2-13), 704 su 32x32 (righe 5-26).
    """
    s = max(w, h)
    y0, x0 = (s - h) / 2, (s - w) / 2
    lo = np.arange(grid) * s / grid
    hi = (np.arange(grid) + 1) * s / grid
    rows = (hi > y0) & (lo < y0 + h)
    cols = (hi > x0) & (lo < x0 + w)
    return (rows[:, None] & cols[None, :]).reshape(-1)


def object_patch(x: float, y: float, grid: int, w: int = W, h: int = H) -> tuple:
    """(riga, colonna) della patch che contiene il centro dell'oggetto, nel quadrato col padding."""
    s = max(w, h)
    step = s / grid
    return int((y + (s - h) / 2) // step), int((x + (s - w) / 2) // step)
