"""Load test for the temporary ONNX service. Standard Python only, nothing to install.

Usage:
    python3 load_test.py https://YOUR-SERVICE.onrender.com "/path/to/ODIR-5K/Training Images"

Each "screening" is two calls, like the real app: POST /upload with the full-size
photo (returns the 512 JPEG), then POST /screen with that 512 JPEG.
It uses the 34 largest photos in the folder (largest files = hardest case).

Peak memory only goes up during a run, so the lighter setups run first:
  1. LEAN upload, 30 screenings one by one
  2. LEAN upload, 3 rounds of 4 users at the same time, one screening at a time
  3. upload AS TODAY, 30 screenings one by one
  4. upload as today, 3 rounds of 4 users at the same time, NO LIMIT
Step 4 may crash the service if memory runs out. That is a useful result too.
"""

import json
import statistics
import sys
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TIMEOUT = 300


def get(url):
    with urllib.request.urlopen(url, timeout=TIMEOUT) as response:
        return json.load(response)


def post_file(url, name, content):
    boundary = uuid.uuid4().hex
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
        f"filename=\"{name}\"\r\nContent-Type: image/jpeg\r\n\r\n"
    ).encode() + content + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        return response.read(), response.headers


def post_photo(base, path, one_at_a_time, lean):
    """Upload the full-size photo, then screen the returned 512 JPEG."""
    started = time.perf_counter()
    try:
        processed, headers = post_file(
            f"{base}/upload?one_at_a_time={one_at_a_time}&lean={lean}", path.name, path.read_bytes())
        answer, _ = post_file(f"{base}/screen?one_at_a_time={one_at_a_time}", path.name, processed)
        answer = json.loads(answer)
        answer["seconds_upload"] = float(headers.get("X-Seconds", "nan"))
        return {"ok": True, "wait": time.perf_counter() - started, **answer}
    except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError) as error:
        return {"ok": False, "wait": time.perf_counter() - started, "error": str(error)}


def memory(base):
    try:
        return get(f"{base}/mem")["now"]
    except Exception as error:  # service may be restarting after running out of memory
        return {"error": str(error)}


def one_by_one(base, photos, lean):
    results = [post_photo(base, p, 1, lean) for p in photos]
    good = [r for r in results if r["ok"]]
    if good:
        print(f"   ok {len(good)}/{len(results)}. Server seconds, median (max): upload step "
              f"{statistics.median(r['seconds_upload'] for r in good):.2f} "
              f"({max(r['seconds_upload'] for r in good):.2f}), screening step "
              f"{statistics.median(r['seconds_total'] for r in good):.2f} "
              f"({max(r['seconds_total'] for r in good):.2f}), of which model "
              f"{statistics.median(r['seconds_model'] for r in good):.2f}. "
              f"Total wait per photo median {statistics.median(r['wait'] for r in good):.1f} s")
    else:
        print("   all failed:", results[0]["error"])
    return good


def four_at_once(base, photos, one_at_a_time, lean):
    with ThreadPoolExecutor(4) as pool:
        flat = [r for _ in range(3)
                for r in pool.map(lambda p: post_photo(base, p, one_at_a_time, lean), photos)]
    ok = [r for r in flat if r["ok"]]
    line = f"   ok {len(ok)}/12"
    if ok:
        line += f", longest wait for a user {max(r['wait'] for r in ok):.1f} s"
    print(line)
    for r in flat:
        if not r["ok"]:
            print("   error:", r["error"])
            break


def main():
    base, folder = sys.argv[1].rstrip("/"), Path(sys.argv[2])
    photos = sorted(folder.glob("*.jpg"), key=lambda p: p.stat().st_size, reverse=True)[:34]
    if len(photos) < 34:
        sys.exit("Need at least 34 .jpg photos in the folder")

    print("Waking the service (a free service can take about a minute)...")
    for _ in range(20):
        try:
            get(f"{base}/health")
            break
        except Exception as error:
            if "CERTIFICATE_VERIFY_FAILED" in str(error):
                sys.exit("Python cannot check HTTPS certificates on this Mac. Run the "
                         "'Install Certificates.command' file in your Applications/Python 3.x "
                         "folder once, then run this script again.")
            print(f"   not ready yet ({error}), retrying in 10 s")
            time.sleep(10)
    else:
        sys.exit("The service did not answer. Check the address and that it shows Live on Render.")
    start = get(f"{base}/mem")
    print("After model load:", start["after_model_load"], "| ONNX threads:", start["ort_threads"])

    summary = {"after_model_load": start["after_model_load"]}

    print("\n1) LEAN upload, 30 screenings one by one")
    good = one_by_one(base, photos[:30], lean=1)
    summary["1_lean_one_by_one"] = memory(base)
    print("   memory:", summary["1_lean_one_by_one"])
    if good:
        summary["median_wait_per_photo_s"] = round(statistics.median(r["wait"] for r in good), 2)
        summary["median_model_s"] = round(statistics.median(r["seconds_model"] for r in good), 2)

    print("\n2) LEAN upload, 4 users at the same time, one screening at a time (3 rounds)")
    four_at_once(base, photos[30:34], one_at_a_time=1, lean=1)
    summary["2_lean_four_at_once"] = memory(base)
    print("   memory:", summary["2_lean_four_at_once"])

    print("\n3) Upload AS TODAY, 30 screenings one by one")
    one_by_one(base, photos[:30], lean=0)
    summary["3_as_today_one_by_one"] = memory(base)
    print("   memory:", summary["3_as_today_one_by_one"])

    print("\n4) Upload as today, 4 users at the same time, NO LIMIT (3 rounds). May crash the service.")
    four_at_once(base, photos[30:34], one_at_a_time=0, lean=0)
    summary["4_no_limit_four_at_once"] = memory(base)
    print("   memory:", summary["4_no_limit_four_at_once"])

    print("\nSUMMARY (paste this in the group chat):")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
