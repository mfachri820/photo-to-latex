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
edit the LaTeX box if needed. On the two samples in [test_images/](test_images):

| Sample | Model output | Issue |
|---|---|---|
| `testimage.png` | `x= \frac{-8 \pm \sqrt{8^{2}-4ac}}{2a}` | handwritten `b` read as `8` |
| `image.png` | `A= \sqrt{A_{1}+A_{2}+2A_{1}A_{2}} \cos \phi` | lost the squares, `\cos \phi` ended up outside the root |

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
| `test_images/` | Sample handwritten formulas |

Server settings via environment variables: `PORT` (default 8000), `NUM_BEAMS` (default 3; higher is
slightly more accurate but slower), `API_KEY` (overrides `.api_key`; set to empty to disable the key).

## Roadmap

- [ ] Phone capture via QR code. The backend already has `/capture` and `/session/{id}`; the sidebar needs to show a QR code and poll.
- [ ] Word version (Office Add-in) with native equations.
