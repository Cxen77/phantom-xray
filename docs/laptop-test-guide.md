# EYE — what is left, step by step (GPU laptop + phones)

Everything in the plan is built. What is left can only be done on the **GPU laptop with real phones**: install,
measure, and a few optional upgrades. This file is written so that any AI assistant (or a person) on the laptop can
follow it exactly. The hardware is only: **one laptop with an NVIDIA GPU** and **phones** on the same Wi-Fi.

## Rules for the AI doing this

1. Do the steps **in order**. Do not skip a step because it "looks fine".
2. **Do not change code** to make a step pass, and never edit a test to make it pass. If a step fails, write down the
   exact error in `RESULTS.md` (step number + error text) and go to the next step unless the step says STOP.
3. Steps marked **👤 PERSON** need a human with the phones. Tell the person exactly what to do (copy the text in that
   step), wait for their answer, then write it in `RESULTS.md`.
4. Write every number the steps ask for in `RESULTS.md` (create it in the project folder). Use the template at the end.
5. Never delete `data/` (it holds the join token, layout, survey map and models). Never commit `data/` or `certs/`.
6. Keep only one hub running. To stop it: press `Ctrl+C` in its terminal.

Commands are shown for **Windows (PowerShell)** and **Linux**. In the project folder the Python of the project is
`.venv\Scripts\python.exe` (Windows) or `.venv/bin/python` (Linux). Below it is written as `PY`.

---

## Step 1 — Get the code

```
git clone https://github.com/Cxen77/phantom-xray.git
cd phantom-xray
git checkout improve/phase0-1          # or main, if the pull request was merged
git log --oneline -3                   # the top line must mention 0.8.0 or later
```
If `git log` does not show 0.8.0: STOP and tell the person "the new code is not on GitHub yet".

## Step 2 — Install (one command)

Needs Node.js 22+ (`node -v`) and Python 3.10–3.13 (`python --version`). Install them first if missing.

- Windows: `powershell -ExecutionPolicy Bypass -File scripts\setup_gpu.ps1`
- Linux: `bash scripts/setup_gpu.sh`

Takes 10–30 minutes (PyTorch, YOLO models, TensorRT engines, the phone backup detector).

**Expected at the end:** a line with the GPU name, `CUDA: True`, `Backup detector saved in public/vendor/tfjs`,
and six lines `all ... tests passed`, then `Ready.`

- `CUDA: False` → the NVIDIA driver or the PyTorch CUDA build is wrong. Run `nvidia-smi`. If it works, run the
  setup again with `TORCH_CUDA=cu126` (Linux: `TORCH_CUDA=cu126 bash scripts/setup_gpu.sh`; Windows:
  `$env:TORCH_CUDA="cu126"` then the setup command). Record what happened.
- TensorRT or engine build failed → fine, the worker uses PyTorch half precision. Record it and continue.

## Step 3 — Python checks

```
PY test/worker_test.py      → last line: all worker tests passed
PY test/survey_test.py      → last line: all survey tests passed
```
Record the `position ... cm` lines of the survey test.

## Step 4 — Start the hub

```
node server.js
```
Leave this terminal open. **Expected within 60 s:** `⚡ GPU YOLO worker READY on <GPU name>`.
(`[gpu] Survey map: 0 key images, 0 points` is normal before step 10.)
It also prints the phone links (`https://<ip>:8443/c?k=...`) and the join token.

In a second terminal: open `http://localhost:8080/health` in the laptop browser (or `curl http://localhost:8080/health`).
Record the whole answer. It must contain `"detector":"ready"` and the GPU name under `"device"`.

## Step 5 — Speed benchmark (no phones needed)

Second terminal, hub still running:
```
node scripts/bench.js --cams 4 --secs 20
```
Copy the whole table into `RESULTS.md`. Target (development-log.md section 3): **20 or more frames per second per camera**;
the send → result time should be well under 100 ms, because the whole path to another phone must stay under 150 ms.
If not met, run again with `--cams 2` and record both.

## Step 6 — Trusted certificate (recommended, 10 minutes)

Without this every phone shows a security warning and the person must press "Advanced → Proceed" each time.

1. Install mkcert: Windows `winget install FiloSottile.mkcert` (or `choco install mkcert`); Linux: your package
   manager (`sudo apt install mkcert`) or https://github.com/FiloSottile/mkcert/releases.
2. Stop the hub (`Ctrl+C`). Linux: `bash scripts/make_certs.sh`. Windows (Git Bash): `bash scripts/make_certs.sh`;
   if there is no bash, run by hand:
   ```
   mkcert -install
   mkdir certs\custom
   mkcert -cert-file certs\custom\cert.pem -key-file certs\custom\key.pem localhost 127.0.0.1 <every IPv4 address from ipconfig>
   copy "$(mkcert -CAROOT)\rootCA.pem" certs\custom\rootCA.pem
   ```
3. Start the hub again: it must print `HTTPS: using your certificate`.
4. **👤 PERSON** — "On each phone open `https://<laptop-ip>:8443/ca.crt` (accept the warning this one last time) and
   install it. iPhone: Settings → General → VPN & Device Management → install; then Settings → General → About →
   Certificate Trust Settings → switch it on. Android: Settings → Security → Encryption & credentials → Install a
   certificate → CA certificate." Then: "open the camera link again: is there still a warning?" Record yes/no.

If the laptop's IP address changes later (other Wi-Fi), run step 6.2 again.

## Step 7 — Phones join

**👤 PERSON** — "Open `http://localhost:8080` on the laptop. Scan the QR code with each phone. Android: use
**Chrome** (it supports AR mode). iPhone: use **Safari** (camera mode only: iPhones have no WebXR, they place
themselves with markers or the survey map instead). Allow camera and motion access. Give each phone a name."

Record: how many phones joined, which models, and the time from scanning to the phone saying it has a position
(target: under 10 s with a marker or the survey map).

## Step 8 — Latency with people

**👤 PERSON** — "Put 2–4 phones around a room, one person walks around for 1 minute."
Then on the dashboard open **Performance** and record **capture → other phone p95** and **detections per second per
camera**. Target: under 150 ms; 20 or more per second.

## Step 9 — Calibration test

**👤 PERSON**:
1. Print a marker (dashboard → Print markers, 100% scale), stick it on a wall, enter its place in Setup →
   Tracking markers, Save.
2. Phone A on a stand seeing the marker, settings (⚙︎) → **Fixed camera** on.
3. Phone B (Android, Chrome) in **AR mode**, carried by a person who walks through phone A's view.
4. Phone B should say **"Another camera saw you — aligned"** within about 10 s.
5. Tape 6 crosses on the floor at measured places. A person stands on each; read their position from the dashboard
   map (People list shows x, y). Record true vs shown for each cross.

Target: under 30 cm error at 5 m (plan section 3).

## Step 10 — Survey map (cameras place themselves without markers)

**👤 PERSON**:
1. Phone B (AR mode, aligned from step 9) — dashboard → Setup → **Room scan** → choose phone B → **Start walk**.
2. Walk slowly through every room for 2–3 minutes, pointing the phone at the walls at about chest height.
3. Press **Finish & build**. Record the "key images" and "map points" numbers shown.
4. Take a new phone (or reload phone A with Fixed camera off) in normal camera mode, **pointed away from any marker**.
   It should say **"Placed from the survey map"** within about 5 s. Record yes/no and the time.
5. Stand on 3 of the taped crosses and compare as in step 9.

**If step 10.4 says nothing after 20 s** (walls too plain), try in this order and record each:
- a. Stop the hub. Start it with weaker corners allowed: Linux `EYE_SURVEY_SIFT_CONTRAST=0.01 node server.js`,
  Windows `$env:EYE_SURVEY_SIFT_CONTRAST="0.01"; node server.js`. Dashboard → Setup → Room scan → **Delete scan**, walk again.
- b. Learned features on the GPU:
  ```
  PY -m pip install kornia
  EYE_SURVEY_FEATURES=disk PY test/survey_test.py            (Windows: $env:EYE_SURVEY_FEATURES="disk"; PY test/survey_test.py)
  ```
  Only if the last line is `all survey tests passed`: start the hub with `EYE_SURVEY_FEATURES=disk`, Clear map, walk
  again. If the test fails, record the error and go back to SIFT (start without the setting).
- c. Put a few posters or printed pages on plain walls and walk again.

## Step 11 — 3D bodies and x-ray through a wall

**👤 PERSON**: "Two phones see the same person from about 90° apart (for example two corners of a room). A third phone
is in the next room, pointed at the wall towards that person."
Record: does the third phone show the yellow body with the label **"3D from 2 cameras"**? Does the figure move with
the person? Rough delay? Does the dashboard People list show **3D** next to that person?

## Step 12 — Floors (only if the building has 2+ floors)

Dashboard → Setup → **Floors** → add each floor with its height (e.g. Ground 0, Floor 1 3.2) → Save.
**👤 PERSON**: "One phone downstairs, one upstairs, a person walks on each floor." Record: does each person show the
right floor in the People list, and does the x-ray say **"↑ 1 floor up"** / **"↓ 1 floor down"** for the other floor?

## Step 13 — Backup detector without the GPU and without internet

1. Stop the hub. Disconnect the laptop from the internet but keep the Wi-Fi network with the phones (or use a router
   without internet).
2. Start with `EYE_GPU=0 node server.js` (Windows: `$env:EYE_GPU="0"; node server.js`).
3. **👤 PERSON**: "Reload the camera page on one phone. Within about 20 s it should say **On-device detector ready**
   and draw people." Record yes/no.
4. Stop the hub and start it normally again (close the window and open a new one so `EYE_GPU` is not set).

## Step 14 — Better person matching (optional, about 30 minutes)

Helps when people wear similar clothes or the lighting differs between cameras.

1. `PY -m pip install "git+https://github.com/KaiyangZhou/deep-person-reid.git"`
2. Open https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO in a browser. Download **osnet_x0_25** (or
   osnet_x1_0 if the GPU has 6 GB or more) **trained on MSMT17**. Only use that official page. Save the `.pth`
   file into `data/models/`.
3. `PY scripts/export_reid.py --arch osnet_x0_25 --weights data/models/<the file>.pth`
   (use `--arch osnet_x1_0` for the bigger one). Expected: `saved ... reid.onnx`.
   Note: this export script was written without access to the weights; if it fails, record the full error and skip
   step 14 (everything works without it).
4. `PY scripts/check_reid.py` → must end with `re-ID model OK`. If FAIL: delete `data/models/reid.onnx` and skip.
5. Restart the hub. After `GPU YOLO worker READY`, `http://localhost:8080/health` must contain `"reid":true`.
   Run step 5 again and record whether the speed changed.

## Step 15 — Report back

1. Fill in `RESULTS.md` (template below).
2. `git checkout -b results-<date>` then `git add RESULTS.md` then
   `git commit -m "GPU laptop results"` then `git push -u origin results-<date>`.
   Only `RESULTS.md` — not `data/`, `certs/`, `public/vendor/`.
3. Tell the person: "Results are pushed on branch results-<date>."

---

## Troubleshooting

| What you see | What to do |
|---|---|
| Phone: "join token needed" | Use the QR code / link from the dashboard on the laptop (it contains `?k=`). |
| Phone camera page will not open (certificate) | Do step 6, or press Advanced → Proceed. |
| Phone: no AR button | Normal on iPhone. On Android use Chrome and install "Google Play Services for AR". |
| Hub: `[gpu!] detection worker keeps stopping` | Stop the hub, run `PY worker/gpu_worker.py` alone, record the error it prints. |
| Dashboard: phones join but people do not appear on the map | The phone has no position yet: a marker in view, a survey map, a walk-around calibration (Setup → Auto-calibrate), or AR mode on Android. |
| Everything is slow | Run step 5 again with `--cams 2`; record `nvidia-smi` while the hub runs (GPU busy %, memory). |
| Laptop IP changed | Phones must rescan the QR code; redo step 6.2 if you made a certificate. |

## RESULTS.md template

```
# EYE results — <date>, <laptop model>, <GPU>, <OS>
Phones: <models>
Step 2 setup: <ok / errors>
Step 3 tests: <ok / errors>; survey positions: <cm values>
Step 4 health: <paste>
Step 5 bench (4 cams): <paste table>   (2 cams if needed: <paste>)
Step 6 certificate: <done? warning gone yes/no>
Step 7 join: <n phones>, time to position: <s per phone>
Step 8 latency: capture→other phone p95 <ms>, detections/s per camera <n>
Step 9 calibration: aligned message <yes/no, s>; crosses true → shown: <list>
Step 10 survey: key images <n>, points <n>, new phone placed <yes/no, s>; crosses: <list>; fallbacks tried: <a/b/c, result>
Step 11 3D: <yes/no>, notes
Step 12 floors: <yes/no/not tried>
Step 13 backup detector offline: <yes/no>
Step 14 re-ID: <done/skipped>, check_reid output, speed change
Problems: <anything else>
```
