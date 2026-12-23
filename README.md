# EYE

**See people through walls, using ordinary phones.**

[![Tests](https://github.com/Cxen77/phantom-xray/actions/workflows/test.yml/badge.svg)](https://github.com/Cxen77/phantom-xray/actions/workflows/test.yml)
![Node.js 18+](https://img.shields.io/badge/node.js-18%2B-3f3f46)
[![MIT license](https://img.shields.io/badge/license-MIT-3f3f46)](LICENSE)

![Two views side by side. On the left, a phone faces a blank wall and shows the outline of a person walking behind it. On the right, a camera on the other side sees that person directly.](docs/images/xray.webp)

<sub>Recorded in the built-in simulator.</sub>

[Quick start](#quick-start) · [How it works](#how-it-works) · [Accuracy](docs/accuracy.md) · [Configuration](docs/configuration.md) · [Development](docs/development.md)

EYE connects phones and cameras in one shared 3D map. When one of them sees a person, every other phone draws that person's outline in the right place, even behind a wall. Everything runs on one computer you control, and phones need only a browser: no app, no LiDAR.

> **Working prototype.** Accuracy has been measured on recorded pictures with simulated phone drift, not yet with real phones in a building.

## Features

- **Shared x-ray view.** Outlines and skeletons of people on every connected phone.
- **No LiDAR.** Android phones track themselves with ARCore in the browser. A one-time room scan corrects their drift.
- **Markers that place themselves.** Put printed markers anywhere. The hub works out where they are.
- **3D skeletons.** Joints are combined from every camera that sees the person.
- **Built-in accuracy check.** Measure your own setup without a tape measure.
- **Simulator.** Try it with virtual cameras before using a phone.

![The dashboard map: two rooms, three cameras with their fields of view, and three people](docs/images/dashboard.png)

<sub>The dashboard map, with simulated cameras and people.</sub>

## Quick start

You need [Node.js](https://nodejs.org) 18 or newer and Python. An NVIDIA GPU is recommended.

```bash
git clone https://github.com/Cxen77/phantom-xray.git
cd phantom-xray
bash scripts/setup_gpu.sh
node server.js
```

On Windows, replace the third line with `powershell -ExecutionPolicy Bypass -File scripts\setup_gpu.ps1`.

Open <http://localhost:8080> and turn on **Simulation** in the menu to look around. To use real phones, choose **Add phone** and scan the code.

Phones need HTTPS to use the camera. The simplest way is [ngrok](https://ngrok.com), which passes the traffic through its servers. A local certificate keeps it on your network. See [connecting phones](docs/configuration.md#connecting-phones) and [setting up a space](docs/configuration.md#setting-up-a-space).

## How it works

```mermaid
flowchart LR
    Phones["Phones and cameras"]
    Hub["Hub<br/>Node.js"]
    Worker["GPU worker<br/>Python"]

    Phones -- "pictures and position" --> Hub
    Hub -- "people in 3D" --> Phones
    Hub -- "pictures" --> Worker
    Worker -- "outlines, joints, position fixes" --> Hub
```

1. **Locate each phone** with ARCore, printed markers or the room scan.
2. **Find people** with RF-DETR-Seg outlines, YOLO26 joints and Depth Anything V2.
3. **Combine the views** into one set of people in 3D.
4. **Draw the outlines** in each phone's own live view.

## Accuracy

| Walking phone | Median | 95% within |
|---|---|---|
| Position | 2.0 cm | 4.1 cm |
| A point 4 m ahead, where an outline is drawn | 2.8 cm | 6.1 cm |

Real recorded pictures with simulated ARCore drift, from a single run. Real phones have not been measured yet, so expect different values. [All results and how they were measured](docs/accuracy.md).

## Limitations

- **A camera has to see the person.** EYE shares what connected cameras see. It does not sense through walls.
- **iPhones have no browser AR.** They use markers and motion sensors instead.
- **Blank walls and dark rooms are difficult.** Markers help.

## Responsible use

EYE locates and follows people. Use it only where you are allowed to, and with the knowledge and consent of the people in view. Recordings are made only when you turn them on, and are stored on your own computer. This is a research prototype: do not rely on it for safety or in an emergency.

## License

[MIT](LICENSE). The models have their own licenses: Ultralytics YOLO is AGPL-3.0 or commercial, and RF-DETR-Seg is Apache 2.0. Check them before using EYE in a commercial product.

EYE is an independent project inspired by the shared awareness concept of Anduril's EagleEye. It is not affiliated with Anduril.
