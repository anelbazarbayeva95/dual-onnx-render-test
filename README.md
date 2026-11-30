# DUAL hosting test: does the ONNX backend fit Render free?

**In short:** before we choose how to host the real model, we need one real measurement: how much memory and time one screening takes on Render's free plan (512 MB RAM, 0.1 CPU). This folder has a small temporary service that does the heavy part of a screening exactly like our app, plus a script that loads it and prints the numbers. Bhoami deploys it as a separate free service (the live app is not touched), anyone runs the script, and we decide from the result.

## 1. Why we need this test

- **PyTorch (Option A) does not fit Render free.** Shridhi's updated adapter (PR 120, commit 8030438) peaks at about 734 MB on its own, before FastAPI and the rest of the backend.
- **ONNX (Option B) gives the same results with about half the memory.** The ONNX copy of the approved seed 42 model reproduces the frozen Task 12 results exactly on all 1,024 validation eyes, and it is faster.
- **Bhoami's concern was right.** The 368 MB we quoted earlier was the model alone. With the full upload step on full-size photos (decode, `crop_fundus`, resize, JPEG), Anel's Mac peaks at about 570 to 610 MB, which is above 512 MB.
- **But a Mac is not Render.** After the test, the Mac process still holds about 457 MB while doing nothing (277 MB before the test), so part of that peak is memory macOS keeps but does not use. Linux may release more of it. Render free also has only a tenth of a CPU core, so speed has to be measured there too. Only a real run on Render answers both.

## 2. What we already ruled out

| Idea | Why not |
|---|---|
| Shrink photos before the crop (open at half size) | Saves memory but changes the frozen results. On the 1,024 validation eyes: always half changed 73 results and missed a real glaucoma eye (`1276_right`, found 38 -> 37 of 39); shrinking only big photos still changed 12 results and raised glaucoma referrals 377 -> 384. Our thresholds and margins were fitted on the full-size pipeline, so this would break the frozen settings. |
| Convert uploads to WebP | WebP only makes the file smaller. Once opened, a 5184 x 3456 photo takes the same 54 MB in memory. It would also change the pixels the model sees. |
| Hugging Face Spaces | Free Docker and Gradio Spaces need a paid plan since about July 2026 (only static pages stay free). |
| Render paid | About $25 a month for 2 GB, and the app stops working once we cancel after graduation. |

## 3. What we decide after the test

- **If it fits and the speed is acceptable: stay on Render free (Option B).** No hosting change. During integration we add four changes that keep every result exactly the same:
  1. Screening reads the stored `{id}_512.jpg` instead of re-processing the original (review point 8).
  2. Only one screening runs at a time (one lock around the heavy work).
  3. The lean crop (`crop_fundus_lean` in `app.py`): same steps and same pixels as `crop_fundus`, but it reuses one buffer instead of making four full-size copies, and frees the full-size photo before resizing.
  4. Store the uploaded file as the original, without re-encoding it.

  The test measures this setup directly (steps 1 and 2 below).
- **If it does not fit, or it is too slow: move only the backend to Google Cloud Run (free tier).** Vercel and Supabase stay. Cloud Run scales to zero (no cost when nobody uses it), has a monthly free allowance far above what a class project uses, and lets us pick 1 to 2 GB of memory. It needs a Google Cloud account with a card on file (set a $1 budget alert) and one Dockerfile.
- Either way, ONNX stays the model format: same results, smaller, faster.

The team makes the final call once the numbers are in.

## 4. What is in this folder

| File | What it is |
|---|---|
| `app.py` | The temporary test service (FastAPI). Not the DUAL backend: no database, no Supabase, no sign-in |
| `load_test.py` | Run from a laptop against the service. Standard Python only, nothing to install |
| `requirements.txt` | Pinned packages, no PyTorch |
| `dual_seed42.onnx` | The approved shared seed 42 model as ONNX (94 MB). The service checks its SHA-256 at start |
| `frozen_settings.json` | Copy of `results/calibration/frozen_settings.json` from the team repo, unchanged |
| `README.md` | This file |

The service has two steps, like the real app:

- `POST /upload`: full-size photo, decode, `crop_fundus` (copied unchanged from `scripts/preprocess_images.py`), resize to 512, save as JPEG. Returns the 512 JPEG. `?lean=1` runs the lean version from section 3 (same 512 image).
- `POST /screen`: reads that 512 JPEG, runs the ONNX model (both scores and both heatmaps in one run), applies the frozen calibration, makes both heatmap overlays and a small PDF.

Both steps share one lock, so only one heavy step runs at a time, unless the request says `?one_at_a_time=0`.

Checked before handing over:

- Through these same steps, raw photos for all 1,024 validation eyes give the frozen results exactly (cataract 45/46 found, 129 referred, 52 uncertain; glaucoma 38/39, 377, 52). Over HTTP, 40 raw validation photos give the same probabilities as the committed validation scores, to within 0.0000002.
- The lean crop gives a pixel-identical 512 image on all 7,000 ODIR photos and all 2,159 external photos.
- The packages install on Linux for Python 3.12, 3.13 and 3.14.
- The full load test runs without errors against the service on a Mac.

## 5. Part 1 (Anel): put the files on GitHub, about 5 minutes

Render deploys from a Git repository, so the files go into a temporary public repository first. A separate repository keeps the 94 MB model out of the team repo's history.

1. On GitHub, create a new **public** repository under your own account, for example `dual-onnx-render-test`. Leave it empty (no README, no .gitignore).
2. In Terminal, run these one by one:

```bash
cd "/Users/user1/Desktop/Capstone DUAL/Handoffs/render_onnx_test"
```

```bash
git init -b main
```

```bash
git add README.md app.py load_test.py requirements.txt frozen_settings.json dual_seed42.onnx
```

```bash
git commit -m "ONNX memory test for Render free"
```

```bash
git remote add origin https://github.com/YOUR-USERNAME/dual-onnx-render-test.git
```

```bash
git push -u origin main
```

GitHub will warn that `dual_seed42.onnx` is larger than 50 MB. That is fine (the limit is 100 MB).

3. Send Bhoami the repository link.

The repository holds no patient data: only code, the model weights (already public in the team repo's `task11-shared-checkpoints` release, here converted to ONNX) and the frozen settings file (already public in the team repo).

## 6. Part 2 (Bhoami): deploy on Render, about 10 minutes

1. Render dashboard: **New**, then **Web Service**, then **Public Git Repository**. Paste the repository link.
2. Settings:
   - Name: `dual-onnx-test` (any name works)
   - Branch: `main`
   - Language: Python 3
   - Build command: `pip install -r requirements.txt`
   - Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
   - Instance type (Render now calls it compute plan): **Free**
3. Environment variables:
   - `PYTHON_VERSION`: the same value as the DUAL backend service. If that service has none, use `3.13.4`.
   - `ORT_THREADS`: `1`
4. Deploy and wait until it shows **Live**.
5. Quick check: open `https://dual-onnx-test.onrender.com/mem` in a browser (use your service's address). It shows the memory used after the model loaded.

## 7. Part 3: run the test, about 10 to 20 minutes

Anyone on the team can run this from a laptop. It needs the ODIR photos from our shared Datasets folder. They are only read on the laptop and sent to the test service, which keeps nothing.

```bash
python3 load_test.py https://dual-onnx-test.onrender.com "/path/to/Datasets/Internal/ODIR-5K/Training Images"
```

It picks the 34 largest photos (hardest case). Peak memory only goes up during a run, so the lighter setups go first:

1. Lean upload, 30 screenings one by one
2. Lean upload, 4 users at the same time, one screening at a time (3 rounds)
3. Upload as the backend does it today, 30 screenings one by one
4. Upload as today, 4 users at the same time, no limit (3 rounds)

Step 4 may crash the service because it runs out of memory. That is expected and still a useful result. Render restarts it on its own.

While it runs, also watch the service's **Metrics** tab (Memory graph) and **Events** / **Logs** for any "out of memory" message.

At the end the script prints a **SUMMARY** block. Please paste it in the group chat, with a screenshot of the Memory graph.

## 8. How to read the result

On Render the summary shows `container_peak_mb` (the number Render's 512 MB limit applies to) and `process_peak_mb`. If the container number is missing, use the process number and the Memory graph. Each step's number is the highest so far in the run.

- **After step 2, clearly under 512 MB (say under 450) and nothing crashed:** Option B fits Render free with the four changes from section 3.
- **After step 2, between about 450 and 512 MB:** it fits, but with little room. Possible, but risky for the final demo.
- **Over 512 MB, or a restart during steps 1 or 2:** Option B does not fit Render free. Go to the Cloud Run plan in section 3.
- **Steps 3 and 4** show how much the four changes matter, and what happens without the one-at-a-time limit.
- **`median_wait_per_photo_s`** is how long a user waits for one photo on Render free (upload plus screening). If it is much more than about 10 seconds, that alone is a reason to look at Cloud Run.

For reference, the same run on Anel's Mac (1 thread): about 280 MB after the model loads; about 570 MB peak after steps 1 and 2 (lean); about 610 MB in earlier runs with the upload as today; about 1,130 to 1,180 MB in step 4; about 0.6 to 1 second per photo. These numbers vary a little between runs and are only a rough guide (see section 1).

What this test does not cover: database and Supabase calls, sign-in and the other endpoints. They move small amounts of data, but the real integrated backend will use somewhat more memory than this test.

## 9. Part 4: clean up

When the result is in:

- Bhoami: delete the `dual-onnx-test` service in Render (Settings, then Delete Web Service).
- Anel: delete the GitHub repository (Settings, then Delete this repository), or make it private if we want to rerun later.
