# DUAL: ONNX memory test on Render free

Temporary test for PR 120. We want to know if the ONNX model plus the image upload step fit in Render's free plan (512 MB RAM, 0.1 CPU). On my Mac it peaks around 570 to 610 MB, but macOS holds on to memory, so we need the real number from Render.

This is not the DUAL backend. It only does the heavy part of a screening: crop and resize the photo, run the model, make the heatmaps and a PDF. No database, no login, and it doesn't touch the live app.

## Deploy on Render

1. New > Web Service > Public Git Repository, paste this repo's link.
2. Settings:
   - Branch: `main`
   - Language: Python 3
   - Build command: `pip install -r requirements.txt`
   - Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
   - Instance type: Free
3. Environment variables:
   - `PYTHON_VERSION`: same as our backend service (or `3.13.4`)
   - `ORT_THREADS`: `1`
4. When it says Live, open `https://<your-service>.onrender.com/mem` to check it's up.

## Deploy on Google Cloud Run

Render free crashed after 2 photos (out of memory), so we're also testing Cloud Run. In Cloud Shell:

```bash
git clone https://github.com/anelbazarbayeva95/dual-onnx-render-test.git && cd dual-onnx-render-test
```

```bash
gcloud run deploy dual-onnx-test --source . --region us-east1 --memory 1Gi --cpu 1 --max-instances 1 --execution-environment gen2 --allow-unauthenticated
```

## Run the test

From a laptop with our Datasets folder:

```bash
python3 load_test.py https://<your-service>.onrender.com "/path/to/Datasets/Internal/ODIR-5K/Training Images"
```

It takes 10 to 20 minutes and sends the 34 biggest ODIR photos in 4 rounds:

1. Lean upload, one by one
2. Lean upload, 4 at once (queued)
3. Current upload, one by one
4. Current upload, 4 at once, no queue (might crash, that's fine)

"Lean" is a version of the crop that makes fewer copies of the photo. The output image is the same, pixel for pixel.

Keep Render's Metrics tab open to watch memory. At the end, paste the SUMMARY in the group chat with a screenshot of the memory graph.

On a Mac, if Python shows `CERTIFICATE_VERIFY_FAILED`, run `Install Certificates.command` in Applications/Python 3.x once.

## Reading the result

Look at `container_peak_mb` after step 2:

- Under about 450 MB: fits. We stay on Render free and add the lean crop and the one-at-a-time limit to the backend.
- 450 to 512 MB: fits, but tight.
- Over 512 MB, or the service restarted: doesn't fit. Plan B is moving the backend to Google Cloud Run (free tier).

Also check `median_wait_per_photo_s`. If it's well over 10 seconds, Render free is too slow anyway.

## Files

- `app.py`: the test service
- `load_test.py`: the test script, no installs needed
- `dual_seed42.onnx`: our seed 42 model converted to ONNX, same results as PyTorch on all 1,024 validation eyes
- `frozen_settings.json`: copy of `results/calibration/frozen_settings.json`
- `requirements.txt`
- `Dockerfile`: for Cloud Run

## After the test

Delete the Render service and the Cloud Run service. I'll delete this repo.
