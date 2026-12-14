# RuleZero: Rule-First Self-Play for Visual Reasoning — Project Page

Static project homepage for **RuleZero**, visually matched to `RuleZero.mp4` and ready for one-click deployment on **GitHub Pages** (zero build step required).

## Directory Structure

```text
rulezero-website/
├── index.html               # Main page (semantic HTML + metadata + BibTeX)
├── styles.css               # Dark minimalist theme matched to RuleZero.mp4
├── data.js                  # Paper results (Tables 1–6 & Figures 5–17)
├── app.js                   # Interactive grid, reward curve, SVG charts, gallery & lightbox
├── .nojekyll                # Ensures GitHub Pages serves static files directly
└── assets/
    ├── RuleZero.mp4         # Embedded overview video (4:50)
    ├── video-poster.svg     # Crisp vector poster matching Frame 00:00
    └── figures/             # High-res extracted paper figures & Appendix F cases (L1–G3)
```

## Quick Customization Before Publishing

1. **Update Action Links** in `index.html` (search for `data-placeholder-link`):
   - Replace `href="#"` on **Paper**, **Code**, and **Models** buttons with your arXiv / GitHub / Hugging Face URLs.
2. **Update BibTeX** in `index.html` (`#bibtexCode`):
   - Replace `arXiv:XXXX.XXXXX` with your final arXiv identifier or conference venue.

## Local Preview

```bash
cd /Users/gump/.gemini/antigravity/scratch/rulezero-website
python3 -m http.server 8765
# Open http://localhost:8765 in your browser
```

## Deploy to GitHub Pages

### Option A: Project Site (`https://<username>.github.io/RuleZero/`)
1. Create a new public repository on GitHub (e.g., `RuleZero` or `rulezero-project`).
2. Push this folder to GitHub:
   ```bash
   cd /Users/gump/.gemini/antigravity/scratch/rulezero-website
   git init -b main
   git add .
   git commit -m "Initial RuleZero project homepage"
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```
3. On GitHub, open **Settings → Pages**:
   - **Source**: `Deploy from a branch`
   - **Branch**: `main` / `/ (root)`
   - Click **Save** — your site will go live in ~1 minute at `https://<your-username>.github.io/<your-repo>/`.

### Option B: User / Organization Root Site (`https://<username>.github.io/`)
- Name the repository `<your-username>.github.io` and push the same files to `main`.

> **Note on Video Size**: `assets/RuleZero.mp4` is ~10.8 MB, well within GitHub's single-file limit (100 MB) and GitHub Pages' site limit (1 GB), so it works natively without Git LFS or external hosting.
