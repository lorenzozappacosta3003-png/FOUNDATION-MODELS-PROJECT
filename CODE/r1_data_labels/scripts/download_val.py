"""Scarica solo il val set di CLEVR v1.0 (circa 2,9 GB) senza scaricare lo zip intero da 19 GB.

Si lancia dalla cartella clevr-probing:
    python scripts/download_val.py

Legge l'indice dello zip ufficiale, poi scarica a blocchi solo le parti che contengono:
    data/CLEVR_v1.0/images/val/*.png              (15.000 immagini)
    data/CLEVR_v1.0/scenes/CLEVR_val_scenes.json  (annotazioni)
Ogni file viene controllato con il CRC dello zip prima di essere salvato. Se il download si interrompe, basta
rilanciare lo stesso comando: i file gia' completi vengono saltati. Usa solo la libreria standard di Python.
"""
import argparse
import http.client
import os
import shutil
import ssl
import struct
import sys
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Bucket S3 che ospita dl.fbaipublicfiles.com/clevr/CLEVR_v1.0.zip
URL = "https://s3.us-west-2.amazonaws.com/dl.fbaipublicfiles.com/clevr/CLEVR_v1.0.zip"
IMAGES = "CLEVR_v1.0/images/val/"
SCENES = "CLEVR_v1.0/scenes/CLEVR_val_scenes.json"
N_IMAGES = 15000
BLOCK = 16 * 1024 * 1024        # byte scaricati per richiesta


def ssl_context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


CTX = ssl_context()


def fetch(url, start, end, tries=5):
    """Byte da start a end (inclusi) e dimensione totale del file; riprova in caso di errore di rete."""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=60, context=CTX) as r:
                if r.status != 206:
                    raise SystemExit("Il server non accetta letture parziali: usare i comandi del README.")
                data = r.read()
                total = int(r.headers["Content-Range"].rsplit("/", 1)[1])
            if len(data) != end - start + 1:
                raise OSError("risposta incompleta")
            return data, total
        except (OSError, http.client.HTTPException) as e:   # URLError, timeout, connessioni interrotte
            if k == tries - 1:
                raise
            print(f"\n  errore di rete ({e}), riprovo...", file=sys.stderr)
            time.sleep(2 ** k)


def zip64_extra(extra, usize, csize, offset):
    """I valori che non stanno in 32 bit si trovano nel campo extra ZIP64, in quest'ordine."""
    q = 0
    while q + 4 <= len(extra):
        tag, size = struct.unpack("<HH", extra[q:q + 4])
        if tag == 1:
            vals = iter(struct.unpack(f"<{size // 8}Q", extra[q + 4:q + 4 + size // 8 * 8]))
            usize = next(vals) if usize == 0xFFFFFFFF else usize
            csize = next(vals) if csize == 0xFFFFFFFF else csize
            offset = next(vals) if offset == 0xFFFFFFFF else offset
        q += 4 + size
    return usize, csize, offset


def read_index(url):
    """Lista dei file nello zip: nome, metodo, crc, dimensioni, posizione di inizio e di fine."""
    _, total = fetch(url, 0, 0)
    tail_start = max(0, total - 70000)
    tail, _ = fetch(url, tail_start, total - 1)
    i = tail.rfind(b"PK\x06\x06")                 # fine indice, formato ZIP64
    if i >= 0:
        size, start = struct.unpack("<QQ", tail[i + 40:i + 56])
    else:
        i = tail.rfind(b"PK\x05\x06")
        if i < 0:
            raise SystemExit("Indice dello zip non trovato.")
        size, start = struct.unpack("<II", tail[i + 12:i + 20])
    cd, _ = fetch(url, start, start + size - 1)

    files, p = [], 0
    while cd[p:p + 4] == b"PK\x01\x02":
        method = struct.unpack("<H", cd[p + 10:p + 12])[0]
        crc, csize, usize, nl, el, cl = struct.unpack("<IIIHHH", cd[p + 16:p + 34])
        offset = struct.unpack("<I", cd[p + 42:p + 46])[0]
        name = cd[p + 46:p + 46 + nl].decode("utf-8")
        usize, csize, offset = zip64_extra(cd[p + 46 + nl:p + 46 + nl + el], usize, csize, offset)
        files.append(dict(name=name, method=method, crc=crc, csize=csize, usize=usize, start=offset))
        p += 46 + nl + el + cl
    files.sort(key=lambda f: f["start"])
    for f, nxt in zip(files, files[1:] + [{"start": start}]):
        f["end"] = nxt["start"]                   # il file finisce dove comincia il successivo
    return files


def wanted(name):
    return name == SCENES or (name.startswith(IMAGES) and name.endswith(".png"))


def is_done(f, out):
    p = out / f["name"]
    return p.is_file() and p.stat().st_size == f["usize"]


def make_blocks(files):
    """Raggruppa i file vicini nello zip, cosi' bastano poche richieste grandi."""
    blocks = []
    for f in files:
        b = blocks[-1] if blocks else None
        if b and f["start"] == b[-1]["end"] and f["end"] - b[0]["start"] <= BLOCK:
            b.append(f)
        else:
            blocks.append([f])
    return blocks


def save_block(url, block, out):
    base = block[0]["start"]
    data, _ = fetch(url, base, block[-1]["end"] - 1)
    for f in block:
        p = f["start"] - base
        if data[p:p + 4] != b"PK\x03\x04":
            raise RuntimeError(f"{f['name']}: intestazione non valida")
        nl, el = struct.unpack("<HH", data[p + 26:p + 30])
        raw = data[p + 30 + nl + el:p + 30 + nl + el + f["csize"]]
        if f["method"] == 8:
            raw = zlib.decompress(raw, -15)
        elif f["method"] != 0:
            raise RuntimeError(f"{f['name']}: compressione {f['method']} non prevista")
        if len(raw) != f["usize"] or zlib.crc32(raw) != f["crc"]:
            raise RuntimeError(f"{f['name']}: contenuto corrotto")
        dest = out / f["name"]
        tmp = dest.with_name(dest.name + ".part")
        tmp.write_bytes(raw)
        os.replace(tmp, dest)                     # il nome finale compare solo a file completo
    return len(block), len(data)


def main():
    ap = argparse.ArgumentParser(description="Scarica solo il val set di CLEVR v1.0")
    ap.add_argument("--out", default="data", help="cartella di destinazione (default: data)")
    ap.add_argument("--workers", type=int, default=4, help="download in parallelo (default: 4)")
    ap.add_argument("--url", default=URL)
    a = ap.parse_args()
    if a.out == "data" and not Path("src/labels.py").exists():
        sys.exit("Lanciare lo script dalla cartella clevr-probing: python scripts/download_val.py")
    out = Path(a.out)

    print("Leggo l'indice dello zip...")
    files = [f for f in read_index(a.url) if wanted(f["name"])]
    n_img = sum(f["name"].startswith(IMAGES) for f in files)
    if n_img != N_IMAGES or len(files) != N_IMAGES + 1:
        sys.exit(f"Indice inatteso: {n_img} immagini val, {len(files)} file in totale.")
    todo = [f for f in files if not is_done(f, out)]
    size = sum(f["end"] - f["start"] for f in todo)
    print(f"{len(files)} file nel val set, {len(files) - len(todo)} gia' presenti, da scaricare {size / 1e9:.2f} GB")

    if todo:
        for d in {(out / f["name"]).parent for f in todo}:
            d.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(out).free
        if free < size * 1.1:
            sys.exit(f"Spazio insufficiente: servono {size * 1.1 / 1e9:.1f} GB, liberi {free / 1e9:.1f} GB.")
        done_f = done_b = 0
        t0 = time.time()
        ex = ThreadPoolExecutor(a.workers)
        try:
            jobs = [ex.submit(save_block, a.url, b, out) for b in make_blocks(todo)]
            for j in as_completed(jobs):
                nf, nb = j.result()
                done_f, done_b = done_f + nf, done_b + nb
                speed = done_b / (time.time() - t0)
                left = (size - done_b) / speed / 60
                print(f"\r{done_f}/{len(todo)} file | {done_b / 1e9:.2f}/{size / 1e9:.2f} GB | "
                      f"{speed / 1e6:.1f} MB/s | circa {left:.0f} min   ", end="", flush=True)
        except BaseException as e:
            ex.shutdown(wait=False, cancel_futures=True)
            print("\nInterrotto. Rilanciare lo stesso comando per riprendere da qui.", flush=True)
            if isinstance(e, KeyboardInterrupt):
                os._exit(130)
            raise
        ex.shutdown()
        print()

    missing = [f["name"] for f in files if not is_done(f, out)]
    if missing:
        sys.exit(f"Mancano {len(missing)} file, per esempio {missing[0]}. Rilanciare il comando.")
    print(f"OK: {N_IMAGES} immagini in {out / IMAGES} e annotazioni in {out / SCENES}")


if __name__ == "__main__":
    main()
