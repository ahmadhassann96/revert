# bank23.py — run 23's notes: 1,600 training notes and 144 frozen confirm notes, turned into items in
# run 22's item format (bank22b.items), so run 20's frozen reader scores them. Answers are computed from each note's fields and the
# frozen sheet, never stored. The training notes travel in the notebook as gzip + base64 (notes23_train.b64) to keep it < 1 MB;
# both files are checked against the canonical hashes fixed at the notes freeze.
import base64, gzip, hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import bank20 as BK
import bank20b as B
import bank22b as N22

TRAIN_VERSION = "notes23_train v1 (2026-12-21)"
CONFIRM_VERSION = "notes23_confirm v1 (2026-12-21)"
CANON = {"train": "a8429c3b54849b4c7b1a83154b646d6679ea5970a74ae5d6f77d0319bb5dab12",       # sha256 of json.dumps(sort_keys=True)
         "confirm": "89b175a47a64a573027dc4f38b523246873faf82c5fe9d1627f999d8f229a1f7"}
HELD_OUT_STYLES = ("nursing_home_mar", "ems_handover", "case_manager_note", "occupational_health_clearance")
DRUGS = ("codeine", "hydrocodone", "hydromorphone", "methadone", "oxycodone", "oxymorphone", "tapentadol", "tramadol")


def canon_hash(D):
    return hashlib.sha256(json.dumps(D, sort_keys=True).encode()).hexdigest()


def _load(D, kind, version):
    assert D["version"] == version, D["version"]
    assert canon_hash(D) == CANON[kind], f"STOP: the {kind} notes differ from the frozen ones"
    return D["notes"]


def load_train(d=HERE):
    j = os.path.join(d, "notes23_train.json")
    if not os.path.exists(j):                                   # notebook: decode the embedded copy once
        raw = gzip.decompress(base64.b64decode(open(os.path.join(d, "notes23_train.b64")).read()))
        open(j, "wb").write(raw)
    return _load(json.load(open(j)), "train", TRAIN_VERSION)


def load_confirm(d=HERE):
    return _load(json.load(open(os.path.join(d, "notes23_confirm.json"))), "confirm", CONFIRM_VERSION)


def items(S, notes, part):
    its = N22.items(S, notes)
    for d in its:
        d["part"] = part
        if part == "CONFIRM":
            d["held_out_style"] = d["style"] in HELD_OUT_STYLES
    return its


def check(S, notes, its, n, others):
    """n notes, equal per drug, unique ids, fact found by run 20b's detector, golds apart from the confusion targets, daily mg a
    whole or half number, no note text equal to one in `others` (texts of the other sets)"""
    assert len(notes) == n and len({x["id"] for x in notes}) == n, (len(notes), n)
    per = {}
    for x in notes:
        per[x["drug"]] = per.get(x["drug"], 0) + 1
    assert set(per) == set(DRUGS) and len(set(per.values())) == 1, per
    for d in its:
        assert B.needs(S, d["q"]) == d["fact"], f"STOP: fact detection on {d['id']}"
        assert BK.separated(d["golds"], d["targets"]), f"STOP: gold not apart from the targets on {d['id']}"
        assert abs(d["daily_mg"] * 2 - round(d["daily_mg"] * 2)) < 1e-9, d["id"]
        assert d["q"] not in others, f"STOP: {d['id']} repeats a note of another set"
    return True


def encode_train(d=HERE):
    """builder side: notes23_train.json -> notes23_train.b64 (gzip, base64, 76-character lines)"""
    b = base64.b64encode(gzip.compress(open(os.path.join(d, "notes23_train.json"), "rb").read(), 9, mtime=0)).decode()
    return "\n".join(b[i:i + 76] for i in range(0, len(b), 76)) + "\n"
