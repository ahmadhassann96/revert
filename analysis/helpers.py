"""Small helpers shared by the scripts in this folder. Plain Python and numpy only."""
import glob
import json
import os
import re
import zipfile
from decimal import ROUND_HALF_UP, Decimal

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
PROJECT = os.path.dirname(HERE)
PAPER = os.path.join(PROJECT, "report")            # the folder with report_neurips.tex
EXPERIMENTS = os.path.join(PROJECT, "experiments")
SEEDS = (201, 202, 203)
NUMBER = r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+"


# ---------- printing ----------
def rnd(value, digits=1):
    """Round half up (56.25 -> 56.3). Python's own rounding would give 56.2."""
    step = Decimal(1).scaleb(-digits)
    return str(Decimal(repr(round(float(value), 6))).quantize(step, ROUND_HALF_UP))


def pct(share, digits=1):
    """A share between 0 and 1, printed in percent."""
    return rnd(100 * share, digits)


def signed(share, digits=1):
    """A difference between two shares in points, with its sign, for LaTeX."""
    text = pct(share, digits)
    return f"${text}$" if text.startswith("-") else f"$+{text}$"


def interval(low, high, digits=1):
    f = lambda x: f"${pct(x, digits)}$" if pct(x, digits).startswith("-") else pct(x, digits)
    return f"\\ci{{{f(low)}}}{{{f(high)}}}"


# ---------- opening files ----------
def summary(run):
    """The result file that the run's own analysis wrote, for example summary('23')."""
    with open(os.path.join(RESULTS, f"summary_x{run}.json")) as f:
        return json.load(f)


def topic_rows(name):
    """The rows of one table in results/topics.json (the eight topics), as {topic: row}."""
    with open(os.path.join(RESULTS, "topics.json")) as f:
        return {row[0]: row for row in json.load(f)[name]}


def experiment(name):
    """The results folder of one experiment, for example experiment('run20d') or experiment('eight_topics')."""
    found = glob.glob(os.path.join(EXPERIMENTS, "*", name)) or glob.glob(os.path.join(EXPERIMENTS, "*", name + "_*"))
    if len(found) != 1:
        raise FileNotFoundError(f"{name}: {len(found)} folders found in {EXPERIMENTS}")
    return os.path.join(found[0], "results")


class Raw:
    """Reads the raw answers of one run straight from its zip file."""

    def __init__(self, path):
        self.zip = zipfile.ZipFile(path)

    def json(self, name):
        return json.loads(self.zip.read(name))

    def rows(self, job, **only):
        """The answers of one job as {question id: answer}; only= keeps one mode or one set."""
        rows = self.json(f"results/{job}.json")["rows"]
        return {r["id"]: r for r in rows if all(r.get(k) == v for k, v in only.items())}


# ---------- reading an answer ----------
def numbers(text):
    return [float(x.replace(",", "")) for x in re.findall(NUMBER, (text or "").replace("*", "").replace("$", ""))]


def read_first(text):
    """For short answers that start with 'The answer is': the first number."""
    found = numbers(text)
    return found[0] if found else None


def read_final(text):
    """For free answers: the number after the last 'answer is', else in the last box, else the last number."""
    text = re.sub(r"(?<=\d)(?:\\,|\u202f)(?=\d{3})", "", text or "").replace("*", "").replace("$", "")
    said = re.findall(rf"(?:answer is|answer:)\D{{0,20}}?({NUMBER})", text, re.I)
    boxed = re.findall(rf"boxed\{{\D{{0,12}}?({NUMBER})", text)
    found = said[-1:] or boxed[-1:] or re.findall(NUMBER, re.sub(r"\([^)]*\)|mmol/L|mg/dL", "", text))[-1:]
    return float(found[0].replace(",", "")) if found else None


def right(value, golds, tolerance=0.015):
    """Right means within 1.5% of the true value."""
    return value is not None and any(abs(value - g) <= tolerance * abs(g) + 1e-9 for g in golds)


def score(rows, items, reader=read_final):
    return np.array([right(reader(rows[d["id"]]["text"]), d["golds"]) for d in items], float)


def boot(per_question, n=10000, seed=1):
    """Mean and 95% interval when the questions are drawn again."""
    d = np.asarray(per_question, float)
    draws = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    return [float(d.mean()), float(np.quantile(draws, .025)), float(np.quantile(draws, .975))]
