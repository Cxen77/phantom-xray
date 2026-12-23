# Development

## Tests

The commands below use Linux and macOS paths. On Windows, replace `.venv/bin/python` with `.venv\Scripts\python.exe`.

```bash
npm test                                    # hub, geometry, markers, fusion and alignment

.venv/bin/python test/worker_test.py        # detection worker
.venv/bin/python test/motion_proof_test.py  # drift detection
.venv/bin/python test/seqloc_test.py        # positioning from several pictures
.venv/bin/python test/survey_test.py        # room scan on the CPU
.venv/bin/python test/survey_test.py room   # room scan with learned matching (GPU)
```

## Benchmarks

**Delay and replay.** The hub must be running.

```bash
node scripts/bench.js --cams 4 --secs 20
node scripts/replay.js data/sessions/<timestamp> --loop
```

**Positioning accuracy.** Download the `freiburg1_desk` and `freiburg1_desk2` sequences from the [TUM RGB-D dataset](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) and unpack them as `data/bench/tum/fr1_desk/rgbd_dataset_freiburg1_desk` and `data/bench/tum/fr1_desk2/rgbd_dataset_freiburg1_desk2`.

```bash
node scripts/e2e.js data/bench/tum                             # whole system, simulated ARCore drift
.venv/bin/python scripts/bench_track.py data/bench/tum         # walking phone; add drift=4 for a long scan walk
.venv/bin/python scripts/bench_reloc.py data/bench/tum room    # single pictures
```

The end-to-end run plays in real time. Close other programs that use the graphics card first, or the results will look worse than they are.

## Project structure

```mermaid
flowchart LR
    Phones["Phones and cameras"]
    Hub["Hub<br/>Node.js"]
    Worker["GPU worker<br/>Python"]

    Phones -- "pictures, position" --> Hub
    Hub -- "3D people" --> Phones
    Hub -- "pictures" --> Worker
    Worker -- "detections" --> Hub
```

```text
server.js              Hub: web server, WebSocket connections, worker supervision
lib/                   Fusion, alignment, calibration, 3D skeletons, recording
public/                Dashboard, phone page, marker sheets, simulator
worker/
  gpu_worker.py        Detection, depth, re-identification and room scan service
  rfdetr_seg.py        Outline model
  room_map.py          Room scan with learned matching
  bundle.py            Joint refinement of the scan pictures
  seqloc.py            Position of a walking phone from its last pictures
  survey.py            Room scan on the CPU (fallback)
  online_slam.py       Drift correction for a phone without a room scan
  motion_proof.py      Detects motion that ARCore reported but did not happen
scripts/               Setup, benchmarks, replay and model tools
test/                  Node.js and Python tests
```

## Further reading

- [Development log](development-log.md): what was tried, what worked and the sources
- [Research notes](research.md): background
- [Laptop test guide](laptop-test-guide.md): first run on the GPU laptop
