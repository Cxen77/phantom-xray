# Research notes — how EagleEye-style "see through walls" works

## Anduril EagleEye (unveiled Oct 2025)
- A modular helmet / visor / glasses family that fuses AI, sensor feeds and teammate locations into the soldier's view.
- Uses Anduril's **Lattice** network to merge real-time data from **distributed sensors**, so threats are detected even
  when the wearer's own visibility is blocked. It also does blue-force tracking (teammates located inside buildings) and shows live video feeds.
- Rear/side sensors, drone control and switching between sensor views; the public demos show enemies marked behind cover.
- Not a single published paper: the public material is product announcements. The underlying technique matches the
  academic work below.

## The technique, from the literature
1. **Shared map + registration**: every sensor is localised in one global frame (STARC, 2025: a robot builds a LiDAR map
   and detects people; the responder's helmet LiDAR is registered to that map so detections can be projected into the
   first-person AR view, "see-through-wall" under occlusion).
2. **Collaborative perception**: agents exchange detections/features so occluded objects seen by one are known to all
   (V2V "see-through" driving, BEV fusion, ray-based fusion).
3. **Disocclusion display**: user studies compare X-ray, cutaway, picture-in-picture and multiperspective views.
   Picture-in-picture rated well for usability, X-ray is fastest for locating. **EYE does both**: x-ray silhouettes,
   and tapping one opens the source camera's live feed.

## How EYE maps to it
| EagleEye / literature | EYE prototype |
|---|---|
| helmet SLAM / registration to a global map | WebXR+ARCore (Android) or fiducial markers + IMU (all phones) |
| distributed sensors (Lattice) | any phone with the link, plus fixed cameras and drones |
| AI detection | MoveNet multipose (17 keypoints) + BodyPix outline, in-browser |
| fused common operating picture | hub fusion on the ground plane, dashboard map |
| AR overlay of hidden threats | yellow x-ray silhouettes with real pose, edge arrows, minimap |

Sources: Anduril EagleEye coverage (TechCrunch, UploadVR, Defence Industry Europe, army-technology.com);
STARC (arXiv 2509.15507); Purdue AR disocclusion interfaces (Popescu et al. 2023); V2V see-through perception (Hindawi 2018).
