# Accuracy

**These figures do not come from real phones.** They use real pictures and motion-capture ground truth from the TUM RGB-D recordings, with ARCore drift simulated. Expect different values in your building, and use the built-in accuracy check to measure them.

## Phone position

| Measurement | Median | 95% within | Worst | Source |
|---|---|---|---|---|
| Position of a walking phone | 2.0 cm | 4.1 cm | 5 cm | `scripts/e2e.js` |
| Position of a point 4 m ahead, where an outline is drawn | 2.8 cm | 6.1 cm | 7 cm | `scripts/e2e.js` |
| The same phone without corrections | 15 to 16 cm | 26 cm | 27 cm | `scripts/e2e.js` |
| Room scan with four times the usual drift | 1.5 cm | not measured | 5 cm | `scripts/bench_track.py` |
| One picture on its own (57 of 60 located) | 1.8 cm | not measured | 10 cm | `scripts/bench_reloc.py` |

The end-to-end figures come from a single run on an otherwise idle computer; repeated runs differ by one to two centimetres. Errors are measured inside the shared map, because an error that moves the whole map affects all phones equally.

Self-placed markers have only been tested in simulation: 10.7 cm after one walk, 7.2 cm there and back, and 3.7 cm with three phones.

## Person detection

| Measurement | Result |
|---|---|
| People missed | 41 of 456 |
| False detections in pictures with people | 9 |
| False detections in pictures of empty rooms | 5 |

Measured on COCO pictures with `scripts/bench_worker.py`.

## Positioning without LiDAR

The room scan matches learned image features (ALIKED and LightGlue) and refines all scan pictures together. A walking phone is then placed from its last eight pictures and its own motion between them, solved in one step. The approach builds on [LaMAR](https://arxiv.org/abs/2210.10770), [SplatTether](https://arxiv.org/abs/2611.35452) and [Keystone](https://arxiv.org/abs/2611.39121). The [development log](development-log.md) records what was tried and why.

To repeat the measurements, see [benchmarks](development.md#benchmarks).
