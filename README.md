# photo-to-latex

A Google Docs add-on that turns a **photo of a formula** (handwritten or printed) into **LaTeX** and
inserts it into your document as a rendered equation.

```
Google Docs sidebar (addon/)                          Your PC (backend/)
┌──────────────────────────────────────┐              ┌─────────────────────────────┐
│ upload / paste / webcam → crop       │  POST /predict│ FastAPI + TexTeller (CPU)  │
│ editable LaTeX + live MathJax preview│ ────────────▶ │ image → LaTeX               │
│ MathJax → PNG → insert into the doc  │ ◀──────────── │                             │
└──────────────────────────────────────┘   HTTPS tunnel└─────────────────────────────┘
```

- **Model:** [TexTeller](https://github.com/OleehyO/TexTeller), an open-source image-to-LaTeX model
  that handles handwriting. It runs on the CPU, and the weights (about 1 GB) download from Hugging Face on first start.
- **In the doc:** Google Docs doesn't let add-ons create native equation objects, so each equation is
  inserted as a sharp image rendered by MathJax. The LaTeX is stored in the image's alt text, so you can
  click an equation, choose **Edit selected equation**, fix it and replace it.

## Accuracy

Printed formulas come out clean. Handwriting is good but not perfect, so always check the preview and
edit the LaTeX box if needed. On the two phone-style photos in [test_images/](test_images):

| Sample | Pretrained TexTeller | After [fine-tuning](#fine-tuning-on-mathwriting) (small demo run) |
|---|---|---|
| `testimage.png` | `x= \frac{-8 \pm \sqrt{8^{2}-4ac}}{2a}` (handwritten `b` read as `8`) | `x=\frac{-b\pm\sqrt{b^{2}-4ac}}{2a}` (correct) |
| `image.png` | `A= \sqrt{A_{1}+A_{2}+2A_{1}A_{2}} \cos \phi` (`\cos \phi` ended up outside the root; only the first line was read) | all three lines read, with `\cos \phi` inside the root |

Two samples are an anecdote, not a benchmark. For measured numbers see the fine-tuning results below.

Tips: crop tightly around one formula, use even light and dark ink, and avoid shadows.

## Setup

Requires Windows/macOS/Linux, Python 3.10+, and a Google account.

### 1. Backend

```powershell
cd backend
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
winget install --id Cloudflare.cloudflared     # free HTTPS tunnel, no account needed
```

(On macOS/Linux use `.venv/bin/python`, and install cloudflared from your package manager.)

Start the server and the tunnel:

```powershell
powershell -ExecutionPolicy Bypass -File backend\start.ps1
```

It prints a `https://<random>.trycloudflare.com` URL and the API key (also saved in `backend/.api_key`).
The URL changes every time you restart the tunnel. The tunnel is needed because the Docs sidebar is an
https page that Chrome won't let call `http://localhost`.

Anyone with the URL **and** the key can use your model while it runs, so keep both private.

### 2. Add-on

1. In a Google Doc, open **Extensions → Apps Script**.
2. Replace `Code.gs` with [addon/Code.gs](addon/Code.gs).
3. Add an HTML file named `Sidebar` containing [addon/Sidebar.html](addon/Sidebar.html).
4. In **Project Settings**, enable *Show "appsscript.json"* and replace it with [addon/appsscript.json](addon/appsscript.json).
5. Save and reload the doc, then open **Extensions → Photo → LaTeX** (or use **Deploy → Test deployments**
   to use it in other docs). Approve the permissions once.
6. In the sidebar, open **⚙ Settings**, paste the tunnel URL and API key, then **Save** and **Test connection**.

## Using it

1. Upload a photo, drag and drop, press **Ctrl+V** to paste a screenshot, or use **📷 Use webcam**.
   Docs usually blocks the camera inside the sidebar, so the webcam opens in a small pop-up. Allow pop-ups for docs.google.com.
2. Drag a box around the formula. Use ⟳ Rotate if the photo is sideways.
3. Press **Convert →** (a few seconds on CPU).
4. Fix any mistakes in the LaTeX box; the preview updates as you type.
5. Pick **Inline** (at the cursor) or **Display** (centered line) and press **Insert equation**.

## Fine-tuning on MathWriting

[MathWriting](https://github.com/google-research/google-research/tree/master/mathwriting) is the largest
dataset of handwritten math: 230k human-written and 400k synthetic expressions, each stored as pen strokes
(InkML) with a normalized LaTeX label. The scripts in [training/](training) fine-tune TexTeller on it so it
reads handwriting better.

**How it works**
- Pen strokes are drawn into images on the fly (nothing is pre-rendered), with light augmentation: tilt,
  shear, pen width, paper and ink brightness, blur and noise. TexTeller's own preprocessing then runs on top.
- The model is trained on the dataset's `normalizedLabel`, wrapped in `\[ … \]`. TexTeller natively writes
  that wrapper (the server strips it again), and matching it matters: the loss on a sample was 5.1 with bare
  labels but 1.2 with the wrapper, so bare labels would first waste training un-teaching the model.
- `--freeze-encoder` trains only the decoder (faster, less memory). The best checkpoint by validation loss is kept.
- Scoring uses the same `img2latex` call as the server. *Exact* ignores whitespace; *CER* is the character
  error rate (lower is better).

**Try it on the 1.6 MB excerpt (CPU is fine, about 15 minutes)**

Run these from the repository root, using the backend's virtual environment from the setup above:

```powershell
$py = "backend\.venv\Scripts\python"
& $py training\download_data.py --which excerpt
& $py training\finetune.py --data training\data\mathwriting-2024-excerpt --out training\runs\excerpt-demo `
    --epochs 2 --batch-size 4 --grad-accum 2 --lr 5e-5 --freeze-encoder --eval-samples 100 --max-valid 100
& $py training\evaluate.py --data training\data\mathwriting-2024-excerpt --split test --n 100 --model-dir training\runs\excerpt-demo
```

**Real run on the full dataset (3.1 GB download, needs a GPU)**

```bash
python training/download_data.py --which full
python training/finetune.py --data training/data/mathwriting-2024 --out training/runs/mw1 \
    --train-splits train synthetic --epochs 1 --batch-size 8 --grad-accum 4 --lr 3e-5
```

PyTorch on Windows can't use AMD GPUs, and the CPU takes about 10 s per optimizer step here, so run the
full job on an NVIDIA GPU, for example a free Colab or Kaggle T4. See [training/requirements.txt](training/requirements.txt) for the PyTorch install.

**Use the result in the add-on** by starting the server with the model folder:

```powershell
$env:MODEL_DIR = "training\runs\excerpt-demo"
powershell -ExecutionPolicy Bypass -File backend\start.ps1
```

**Results: small demo run.** 200 training inks (`train` + `synthetic` from the excerpt), 2 epochs, 50 steps,
encoder frozen, 10 minutes on a CPU. Scored on the excerpt's 100 `test` inks, which training never touched:

| | Exact match | Character error rate |
|---|---|---|
| Pretrained TexTeller | 52% | 0.127 |
| Fine-tuned | **83%** | **0.036** |

Read these with care: it is a tiny run and a small test set (100 inks), so expect noise of several points.
The test inks are clean digital handwriting from the same dataset as the training data. That says little
about phone photos of paper, which is why the add-on also cleans up the photo before recognizing it.

**Results: capped run on the full dataset (CPU).** Trained on the full dataset's `train` + `synthetic`
splits, but stopped after 300 optimizer steps (effective batch 8, so about 2,400 inks, a small fraction of
the ~510k available). Encoder frozen, learning rate 5e-5, about 50 minutes on a CPU:

```powershell
& $py training\finetune.py --data training\data\mathwriting-2024 --out training\runs\mw-capped300 `
    --train-splits train synthetic --max-steps 300 --batch-size 4 --grad-accum 2 --lr 5e-5 `
    --freeze-encoder --eval-samples 0 --max-valid 100 --seed 1
& $py training\evaluate.py --data training\data\mathwriting-2024 --split test --n 300 --model-dir training\runs\mw-capped300
```

Scored on 300 inks from the full `test` split (none of its files appear in the training or validation splits):

| | Exact match | Character error rate |
|---|---|---|
| Pretrained TexTeller | 55.0% | 0.114 |
| Fine-tuned (300 steps) | **87.0%** | **0.026** |

On 200 `valid` inks the same model scored 87.5% / 0.019 (pretrained: 59.5% / 0.087), consistent with the
test result. The same caveats apply: clean digital handwriting, a few points of noise. A complete epoch on
the full dataset has not been run yet; on this CPU it would take about a week, so use a GPU for that.

**Data license and credit.** MathWriting is © Google LLC, released under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): attribution required, non-commercial
use only, and derivatives (including models trained on it) should be shared under the same terms. The dataset
is not included in this repository. Cite: Gervais, Fadeeva and Maksai, *MathWriting: A Dataset For
Handwritten Mathematical Expression Recognition*, [arXiv:2404.10690](https://arxiv.org/abs/2404.10690).
(The paper's download links have a typo: the real file names are `mathwriting-2024.tgz` and
`mathwriting-2024-excerpt.tgz`, with a hyphen. `download_data.py` uses the correct ones.)

## Troubleshooting

- **Settings → Self-test** checks which Google calls work (reading the doc, saving settings, making an
  image) and shows a ✓ or ✗ for each, with Google's error message.
- **"…error occurred while reading from storage… PERMISSION_DENIED"** is a Google error. The sidebar works
  around it: settings fall back to your browser's storage, and if inserting into the doc is refused, the
  equation image is copied to your clipboard so you can press **Ctrl+V** in the doc. Images pasted this way
  don't carry the LaTeX, so *Edit selected equation* won't work on them.
- **Can't reach the model server:** check the server is running, the tunnel URL is the current one, and the key matches `backend/.api_key`.
- **Slow first request:** the model loads on server start. Wait for `[model] ready` in the console.

## Layout

| Path | Purpose |
|---|---|
| `backend/server.py` | FastAPI server: `/predict`, `/health`, plus `/capture` and `/session/{id}` for the camera hand-off |
| `backend/capture.html` | Camera page opened in the pop-up (reusable for a phone QR flow) |
| `backend/start.ps1` | Starts the server and the cloudflared tunnel |
| `addon/Code.gs` | Apps Script: menu, settings, insert/replace equation, self-test |
| `addon/Sidebar.html` | Sidebar UI: input, crop, LaTeX editor, MathJax preview, PNG rendering |
| `addon/appsscript.json` | Add-on manifest |
| `training/download_data.py` | Downloads and unpacks the MathWriting dataset (excerpt or full) |
| `training/mathwriting.py` | Reads the pen-stroke InkML files and renders them to images with light augmentation |
| `training/finetune.py` | Fine-tunes TexTeller on MathWriting; evaluates before and after |
| `training/evaluate.py` | Scores any model (pretrained or fine-tuned) on a MathWriting split |
| `test_images/` | Sample handwritten formulas |

Server settings via environment variables: `PORT` (default 8000), `NUM_BEAMS` (default 3; higher is
slightly more accurate but slower), `API_KEY` (overrides `.api_key`; set to empty to disable the key),
`MODEL_DIR` (folder of a fine-tuned model from `training/`; unset uses the pretrained TexTeller).

## Roadmap

- [ ] Full-dataset fine-tune on a GPU (see [Fine-tuning](#fine-tuning-on-mathwriting)) and compare it against the pretrained model on the `test` split.
- [ ] Phone capture via QR code. The backend already has `/capture` and `/session/{id}`; the sidebar needs to show a QR code and poll.
- [ ] Word version (Office Add-in) with native equations.
