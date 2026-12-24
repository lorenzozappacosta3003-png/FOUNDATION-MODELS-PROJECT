# Cosa perdono gli encoder visivi? Probing di CLIP, SigLIP e DINOv2 su CLEVR

Domanda: quali informazioni visive restano nelle feature **congelate** di encoder addestrati con testo
(CLIP, SigLIP) rispetto a uno senza testo (DINOv2)? Baseline: ViT con pesi casuali e pixel grezzi.
Feature estratte **una volta sola**, poi linear probe, k-NN e (CLIP/SigLIP) zero-shot. Il codice segue il
WORKFLOW del progetto (piano, versione 4): step 0 decisioni del gruppo, 1 dati, 2 feature, 3 gate, 4 valutazione,
5 ablazioni, 6 figure, 7 report.

> Nota di metodo: con 3 modelli che differiscono per dati, architettura e patch size si puo' parlare di
> *associazione* con la supervisione testuale, non di causa. Va scritto cosi' nel report.

## Task (definiti in `src/common.py` e `src/labels.py`)
Il gruppo sceglie **un'opzione prima del pitch** (`eval.task_option` in `config.yaml`). Le etichette di A e B
si costruiscono sempre entrambe; il gate le controlla tutte.

| opzione | task | classi |
|---|---|---|
| A | `count`, `has_red`, `left_shape`, `red_blue_lr` | 8, 2, 3, 2 |
| B, gruppo 1 | `left_color`, `left_shape`, `left_size`, `left_material` (stesso oggetto piu' a sinistra) | 8, 3, 2, 2 |
| B, gruppo 2 | `count`, `red_blue_lr` | 8, 2 |
| extra (facoltativi, fuori da Holm) | `has_cyl`, `red_center_lr` | 2, 2 |

- **Oggetto piu' a sinistra:** x minima secondo `pixel_coords`; immagine scartata se il secondo oggetto dista
  meno di 30 px in x (una patch). `filters.log` riporta la sopravvivenza per numero di oggetti anche a 15 px.
- **`red_blue_lr`:** solo immagini con esattamente un oggetto rosso e uno blu; etichetta dalla x in immagine, **non**
  dal campo `relationships` di CLEVR (calcolato in 3D); scartate le coppie a meno di 30 px in x.
- Metrica: **nBA** = balanced accuracy normalizzata, (BA - 1/K) / (1 - 1/K): 0 = caso, 1 = perfetto.

## Installazione
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # torch con CUDA: vedere pytorch.org per l'index-url giusto
```

## Dati (da fare per primi)
```bash
wget https://dl.fbaipublicfiles.com/clevr/CLEVR_v1.0.zip          # ~18 GB, verificare l'URL sul sito CLEVR
mkdir -p data && unzip CLEVR_v1.0.zip 'CLEVR_v1.0/images/val/*' 'CLEVR_v1.0/scenes/CLEVR_val_scenes.json' -d data/
rm CLEVR_v1.0.zip     # si usa solo il val set (15.000 immagini)
python -m src.labels  # work/labels.csv, folds.npz, objects.json, object_patches.csv, filters.log
```
Controllare `filters.log` (sopravvivenza per numero di oggetti, oggetti fuori dall'immagine) e verificare a mano
30 immagini a caso: risultati in `notes/hand_check.md`.

## Esecuzione
### Step 1-2: prima del pitch (nessun risultato, solo dati e feature)
```bash
python -m src.extract --smoke                                  # 50 immagini, tutti i modelli, entrambe le risoluzioni
python -m src.extract --res low                                # feature principali + pixel
python -m src.extract --res high --models clip siglip dinov2   # ablazione di risoluzione
python -m src.check_token_norms                                # istogrammi delle norme dei token
```
- Nello smoke test controllare forme, img/s e che non ci siano NaN (l'estrazione si ferma se ne trova).
- **Regola degli artefatti:** scrivere `extract.artifact_rule` (k, x_pct) **prima** di guardare
  `results/token_norms.png`. Se la regola scatta: `python -m src.extract --models dinov2reg` prima di lasciare lo
  step 2, e l'ablazione "± registers" diventa obbligatoria.
- Sul cluster: `scripts/extract.sbatch` (un job GPU per modello). In locale si puo' usare il preset `base` (ViT-B).

### Step 3-6: dopo il pitch
1. In `config.yaml`: `eval.task_option` (A o B), configurazione principale (`eval.main`) e soglie del gate;
   **committare**, poi `pitch_done: true`.
2. ```bash
   python -m src.gate                       # step 3: probe su TUTTI i task di A e B, confronto con le soglie
   python -m src.evaluate --stage main      # step 4: probe + k-NN + zero-shot, CI, test appaiati con Holm
   python -m src.evaluate --stage ablation  # step 5: token / layer / risoluzione / registers (solo CI)
   python -m src.report                     # step 6: heatmap, tabelle LaTeX, gap zero-shot, conteggi errori
   python -m src.report --failures left_shape clip dinov2   # 6 casi: task, modello_che_sbaglia, modello_giusto
   ```
   Sul cluster: `scripts/probes.sbatch gate|main|ablation` (solo CPU).

Se un task non passa il gate (`results/gate.csv`): si rivedono le **etichette**, le feature non si ri-estraggono.
Annotare le decisioni in `notes/gate.md`.

## Statistica
- 5 fold stratificati, **identici per tutti i modelli e le baseline**; ogni immagine predetta una volta (out-of-fold).
- Linear probe: `StandardScaler` + `LogisticRegressionCV` con CV annidata (C su 7 valori da 1e-4 a 1e2), pesi
  bilanciati. k-NN: k = 20, coseno, stessa scalatura del probe.
- CI al 95% e test appaiati con **10.000** ricampionamenti bootstrap (con 1.000 nessun test potrebbe superare Holm).
- Famiglia di Holm: le 5 coppie in `eval.holm_pairs` x i task dell'opzione scelta. Le ablazioni hanno solo CI.
- Limite: il bootstrap sulle immagini tratta i probe addestrati come fissi (non conta la variabilita' del
  riaddestramento).

## Test (senza dati ne' GPU)
`pytest tests` genera un finto CLEVR e feature sintetiche e verifica etichette, fold, maschera, probe, k-NN,
zero-shot, statistica, gate e report. **Non** verifica l'estrazione con i modelli reali: quella si prova con `--smoke`.

## Punti da conoscere
- **Padding:** quadrato 480x480 (80 px sopra e sotto) col colore mediano dei quattro angoli dell'immagine, uguale per
  tutti i modelli; poi resize bicubico nostro a 224 (CLIP, DINOv2, ViT casuale) o 256 (SigLIP): tutti hanno una
  griglia 16x16. Il processor non ritaglia niente: la normalizzazione e' fatta nel codice.
- **Maschera:** si tengono le patch che si sovrappongono all'immagine reale: 192 su 16x16, 704 su 32x32.
- Feature dal **residual stream grezzo** (`hidden_states[l]`, layer 6/12/18/24), prima della LayerNorm finale;
  `pooled` e' l'output del pooler. Estrazione e salvataggio in **float32**.
- SigLIP non ha CLS: niente `cls_L*`; il suo embedding zero-shot e' `pooled` (non si salva un secondo file).
- A 448/512 si interpolano i position embedding: CLIP e SigLIP non sono stati addestrati a quella risoluzione
  (confondente da dichiarare).
- Casi di errore: regola fissa (primi 6 in ordine alfabetico); i conteggi per task sono in `failure_counts.csv`.
- Negazioni ("there is no red object") sono note debolezze di CLIP: tenerne conto nell'interpretare lo zero-shot.
