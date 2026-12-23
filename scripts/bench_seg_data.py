"""Fetch a fixed set of COCO val2017 pictures with people for scripts/bench_seg.py.

    python -I scripts/bench_seg_data.py data/bench/coco/ann.zip data/bench/coco 300

Picks pictures with 1-6 clearly visible people (each at least 1.5 % of the picture), always the same ones."""
import concurrent.futures as cf
import json
import os
import random
import sys
import urllib.request
import zipfile

zip_path, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
with zipfile.ZipFile(zip_path) as z:                       # read one member, extract nothing
    name = next(m for m in z.namelist() if m.endswith("instances_val2017.json"))
    data = json.loads(z.read(name))
imgs = {i["id"]: i for i in data["images"]}
people = {}
for a in data["annotations"]:
    if a["category_id"] == 1:
        people.setdefault(a["image_id"], []).append(a)
good = []
for i, anns in people.items():
    area = imgs[i]["width"] * imgs[i]["height"]
    if any(a["iscrowd"] for a in anns) or not 1 <= len(anns) <= 6:
        continue
    if all(a["area"] > 0.015 * area for a in anns):
        good.append(i)
random.Random(0).shuffle(good)
pick = sorted(good[:n])
# rooms with furniture, clothes and bags but nobody in them: everything found there is a ghost
rooms = {i for i in imgs} - set(people)
furn = {}
for a in data["annotations"]:
    if a["category_id"] in (27, 31, 32, 33, 62, 63, 65, 67, 72):
        furn.setdefault(a["image_id"], set()).add(a["category_id"])
empty = sorted(i for i in rooms if len(furn.get(i, ())) >= 2)
random.Random(0).shuffle(empty)
empty = empty[:150]
os.makedirs(os.path.join(out, "img"), exist_ok=True)


def get(i):
    p = os.path.join(out, "img", f"{i}.jpg")
    if not os.path.exists(p):
        req = urllib.request.Request(f"http://images.cocodataset.org/val2017/{i:012d}.jpg", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            b = r.read()
        with open(p, "wb") as f:
            f.write(b)
    return os.path.getsize(p)


with cf.ThreadPoolExecutor(12) as ex:
    sizes = list(ex.map(get, pick + empty))
with open(os.path.join(out, "people.json"), "w") as f:
    json.dump({"images": [imgs[i] for i in pick], "empty": empty, "annotations": [a for i in pick for a in people[i]], "categories": [{"id": 1, "name": "person"}]}, f)
print(f"{len(pick)} pictures of {len(good)} suitable, {sum(sizes)/1e6:.0f} MB, {sum(len(people[i]) for i in pick)} people; {len(empty)} empty rooms")
