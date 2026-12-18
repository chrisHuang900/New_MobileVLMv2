"""CHAIR object-hallucination metrics on the COCO captions evaluate.py already saved (no GPU needed).

    python chair.py c_ldpv2 d2_ldpv2_fullkd b_448 ...          # experiment names under outputs/
    python chair.py --all                                      # every outputs/*/eval/coco.json

CHAIRs = share of captions that mention at least one object not in the image,
CHAIRi = share of mentioned objects that are not in the image (Rohrbach et al., EMNLP 2018).
Ground-truth objects per image = COCO instance annotations + objects named in the 5 reference captions.

shortcut: the synonym table below is a compact re-statement of the 80 COCO categories' common names, not the
official CHAIR synonym file, and plurals use simple rules. Numbers are comparable between our models but not
directly with published CHAIR values.
"""
import argparse
import glob
import json
import os
import re

from mobilevlm.config import load_config

SYNONYMS = {  # category: comma-separated names that count as a mention
    "person": "person, people, man, men, woman, women, boy, boys, girl, girls, child, children, kid, kids, guy, lady, ladies, player, skier, surfer, skateboarder, snowboarder, baby, toddler, adult, rider, pedestrian, teenager, gentleman, catcher, pitcher, batter, umpire",
    "bicycle": "bicycle, bike, cycle",
    "car": "car, automobile, taxi, cab, sedan, suv, van",
    "motorcycle": "motorcycle, motorbike",
    "airplane": "airplane, plane, jet, aircraft, airliner",
    "bus": "bus",
    "train": "train, locomotive",
    "truck": "truck, pickup",
    "boat": "boat, ship, canoe, kayak, sailboat, yacht, ferry",
    "traffic light": "traffic light, stop light, stoplight, traffic signal",
    "fire hydrant": "fire hydrant, hydrant",
    "stop sign": "stop sign",
    "parking meter": "parking meter",
    "bench": "bench",
    "bird": "bird, pigeon, seagull, gull, duck, parrot, goose, swan",
    "cat": "cat, kitten, kitty",
    "dog": "dog, puppy, pup",
    "horse": "horse, pony",
    "sheep": "sheep, lamb",
    "cow": "cow, cattle, bull, calf",
    "elephant": "elephant",
    "bear": "bear",
    "zebra": "zebra",
    "giraffe": "giraffe",
    "backpack": "backpack",
    "umbrella": "umbrella, parasol",
    "handbag": "handbag, purse",
    "tie": "tie, necktie",
    "suitcase": "suitcase, luggage",
    "frisbee": "frisbee",
    "skis": "ski, skis",
    "snowboard": "snowboard",
    "sports ball": "ball, football, soccer ball",
    "kite": "kite",
    "baseball bat": "baseball bat, bat",
    "baseball glove": "baseball glove, glove, mitt",
    "skateboard": "skateboard",
    "surfboard": "surfboard, surf board",
    "tennis racket": "tennis racket, racket, racquet",
    "bottle": "bottle",
    "wine glass": "wine glass",
    "cup": "cup, mug",
    "fork": "fork",
    "knife": "knife",
    "spoon": "spoon",
    "bowl": "bowl",
    "banana": "banana",
    "apple": "apple",
    "sandwich": "sandwich",
    "orange": "orange",
    "broccoli": "broccoli",
    "carrot": "carrot",
    "hot dog": "hot dog, hotdog",
    "pizza": "pizza",
    "donut": "donut, doughnut",
    "cake": "cake",
    "chair": "chair",
    "couch": "couch, sofa",
    "potted plant": "potted plant, houseplant, plant",
    "bed": "bed",
    "dining table": "dining table, table",
    "toilet": "toilet",
    "tv": "tv, television",
    "laptop": "laptop",
    "mouse": "mouse",
    "remote": "remote, remote control, controller",
    "keyboard": "keyboard",
    "cell phone": "cell phone, cellphone, phone, smartphone",
    "microwave": "microwave",
    "oven": "oven, stove",
    "toaster": "toaster",
    "sink": "sink",
    "refrigerator": "refrigerator, fridge",
    "book": "book",
    "clock": "clock",
    "vase": "vase",
    "scissors": "scissors",
    "teddy bear": "teddy bear, teddy",
    "hair drier": "hair drier, hair dryer, hairdryer",
    "toothbrush": "toothbrush",
}
PHRASES = {ph.strip(): cat for cat, spec in SYNONYMS.items() for ph in spec.split(",")}
MAX_LEN = max(len(p.split()) for p in PHRASES)
IRREGULAR = {"men": "man", "women": "woman", "children": "child", "people": "people", "mice": "mouse",
             "knives": "knife", "geese": "goose", "teeth": "tooth", "feet": "foot", "skis": "skis",
             "scissors": "scissors", "sheep": "sheep", "glasses": "glass", "buses": "bus", "benches": "bench",
             "sandwiches": "sandwich", "boxes": "box", "dishes": "dish", "couches": "couch", "calves": "calf",
             "ponies": "pony", "puppies": "puppy", "ladies": "lady", "kitties": "kitty", "teddies": "teddy"}


def singular(w):
    if w in IRREGULAR:
        return IRREGULAR[w]
    for cand in (w, w[:-3] + "y" if w.endswith("ies") else None, w[:-2] if w.endswith("es") else None,
                 w[:-1] if w.endswith("s") and not w.endswith("ss") else None):
        if cand and cand in PHRASES:
            return cand
    return w


def objects_in(caption):
    """Set of COCO categories mentioned; longest phrase wins ('hot dog' is not a dog, 'teddy bear' not a bear)."""
    words = [singular(w) for w in re.sub(r"[^a-z\s]", " ", caption.lower()).split()]
    found, i = [], 0
    while i < len(words):
        for n in range(MAX_LEN, 0, -1):
            ph = " ".join(words[i:i + n])
            if len(words[i:i + n]) == n and ph in PHRASES:
                found.append(PHRASES[ph])
                i += n
                break
        else:
            i += 1
    return found


def load_instances(ann_dir, image_ids):
    """COCO 2017 instances cover every 2014 image under the same id."""
    gt = {i: set() for i in image_ids}
    for split in ("train2017", "val2017"):
        path = os.path.join(ann_dir, f"instances_{split}.json")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found; pass --ann_dir pointing at COCO's annotations/ folder")
        d = json.load(open(path))
        names = {c["id"]: c["name"] for c in d["categories"]}
        for a in d["annotations"]:
            if a["image_id"] in gt:
                gt[a["image_id"]].add(names[a["category_id"]])
    return gt


def chair(preds, instances):
    n_cap = n_hall_cap = n_obj = n_hall_obj = n_cov = n_gt = 0
    for p in preds:
        cocoid = int(p["uid"].split(":")[1])
        truth = instances[cocoid] | {o for r in p["refs"] for o in objects_in(r)}
        mentioned = set(objects_in(p["pred"]))
        hall = mentioned - truth
        n_cap += 1
        n_hall_cap += bool(hall)
        n_obj += len(mentioned)
        n_hall_obj += len(hall)
        n_cov += len(mentioned & instances[cocoid])
        n_gt += len(instances[cocoid])
    return {"CHAIRs": 100 * n_hall_cap / n_cap, "CHAIRi": 100 * n_hall_obj / max(n_obj, 1),
            "objects_per_caption": n_obj / n_cap, "recall": 100 * n_cov / max(n_gt, 1), "n": n_cap}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="experiment names under --root")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--root", default="outputs")
    ap.add_argument("--ann_dir", help="COCO annotations folder (default: <coco_root>/annotations, ../annotations or ../coco_annotations)")
    ap.add_argument("--out", default="outputs/chair.json")
    args = ap.parse_args()
    names = args.names or []
    if args.all:
        names = sorted(os.path.basename(os.path.dirname(os.path.dirname(p)))
                       for p in glob.glob(os.path.join(args.root, "*", "eval", "coco.json")))
    runs = {n: json.load(open(os.path.join(args.root, n, "eval", "coco.json")))["predictions"] for n in names}
    ann_dir = args.ann_dir
    if ann_dir is None:
        root = load_config("configs/common.yaml")["data"]["coco_root"]
        cands = [os.path.join(root, "annotations"), os.path.join(root, "..", "annotations"),
                 os.path.join(root, "..", "coco_annotations")]
        ann_dir = next((d for d in cands if os.path.isdir(d)), cands[0])
    ids = {int(p["uid"].split(":")[1]) for preds in runs.values() for p in preds}
    instances = load_instances(ann_dir, ids)
    rows = {}
    for n, preds in runs.items():
        rows[n] = chair(preds, instances)
        r = rows[n]
        print(f"{n:24} CHAIRs={r['CHAIRs']:5.2f}  CHAIRi={r['CHAIRi']:5.2f}  "
              f"objects/caption={r['objects_per_caption']:.2f}  recall={r['recall']:5.2f}  n={r['n']}", flush=True)
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=2)
