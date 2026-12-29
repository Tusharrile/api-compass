"""Search local Python documentation and evaluate ranked results offline."""

import argparse
import importlib
import inspect
import json
import re
import unittest

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

MODULES = """
bisect collections csv datetime difflib functools glob heapq html itertools
json math operator os.path pathlib random re shutil statistics string textwrap
time unicodedata urllib.parse
""".split()

# Multiple acceptable answers are allowed. Keep these out of the index.
CASES = [
    ("round a number down", "math.floor"),
    ("middle value in sorted data", "statistics.median"),
    ("find approximate string matches", "difflib.get_close_matches"),
    ("merge multiple sorted inputs", "heapq.merge"),
    ("group consecutive items by key", "itertools.groupby"),
    ("split a URL into components", "urllib.parse.urlsplit urllib.parse.urlparse"),
    ("escape special characters for html", "html.escape"),
    ("convert a JSON string to python", "json.loads"),
    ("get the last part of a pathname", "os.path.basename"),
    ("check if a path is an existing directory", "os.path.isdir"),
    ("wrap a paragraph into lines", "textwrap.wrap"),
    ("draw unique random samples without replacement", "random.sample"),
    ("all possible orderings of elements", "itertools.permutations"),
    ("running totals from an iterable", "itertools.accumulate"),
    ("make a deep copy of a directory tree", "shutil.copytree"),
    ("calculate the arithmetic mean", "statistics.mean statistics.fmean"),
    ("convert radians to degrees", "math.degrees"),
    ("count hashable objects", "collections.Counter"),
    ("remove common leading whitespace", "textwrap.dedent"),
    ("cache recently used function calls", "functools.lru_cache"),
    ("encode a mapping into a query string", "urllib.parse.urlencode"),
    ("locate insertion point on the left", "bisect.bisect_left"),
    ("find all non overlapping matches", "re.findall re.finditer"),
    ("pause execution for seconds", "time.sleep"),
]


def corpus():
    for module in MODULES:
        obj = importlib.import_module(module)
        for name in sorted(getattr(obj, "__all__", dir(obj))):
            if name.startswith("_"):
                continue
            item = getattr(obj, name)
            doc = inspect.getdoc(item)
            if callable(item) and doc:
                yield f"{module}.{name}", doc


def normalize(text):
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return " ".join(re.findall("[a-z0-9]+", text.lower()))


class Index:
    def __init__(self, entries):
        self.names, self.docs = zip(*entries)
        names = [normalize(n) for n in self.names]
        self.words = TfidfVectorizer(stop_words="english", sublinear_tf=True)
        self.chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        self.body = self.words.fit_transform(
            [n + " " + normalize(d) for n, d in zip(names, self.docs)]
        )
        self.title = self.chars.fit_transform(names)

    def search(self, query, weight=0.25, k=5):
        """Linear blend of cosine similarities, with stable tie ordering."""
        if k < 1 or not 0 <= weight <= 1:
            raise ValueError("k must be positive and weight in [0, 1]")
        query = normalize(query)
        if not query:
            return []
        words = (self.body @ self.words.transform([query]).T).toarray().ravel()
        chars = (self.title @ self.chars.transform([query]).T).toarray().ravel()
        scores = (1 - weight) * words + weight * chars
        return [
            dict(api=self.names[i], score=round(float(scores[i]), 5),
                 summary=self.docs[i].splitlines()[0])
            for i in np.argsort(-scores, kind="stable")[:k] if scores[i] > 0
        ]


def benchmark(index):
    report = {}
    for label, weight in [("word", 0), ("name", 1), ("blend", 0.25)]:
        ranks = {}
        for query, targets in CASES:
            hits = index.search(query, weight)
            ranks[query] = next((i for i, h in enumerate(hits, 1)
                                 if h["api"] in targets.split()), None)
        values = list(ranks.values())
        report[label] = dict(top1=values.count(1), top5=sum(map(bool, values)),
                             mrr5=sum(1/r for r in values if r)/len(values),
                             ranks=ranks)
    return report


class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = Index(corpus())

    def test_labels_exist(self):
        for _, targets in CASES:
            self.assertTrue(set(targets.split()) <= set(self.index.names))

    def test_empty(self):
        self.assertEqual(self.index.search(" .. "), [])

    def test_typo(self):
        self.assertEqual(self.index.search("difflib get_close_matchs", 1)[0]["api"],
                         "difflib.get_close_matches")

    def test_guardrails(self):
        with self.assertRaises(ValueError):
            self.index.search("mean", -1)

    def test_order_and_limit(self):
        rows = self.index.search("string", k=3)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows, sorted(rows, key=lambda r: -r["score"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--weight", type=float, default=0.25)
    args = parser.parse_args()
    if not args.evaluate and not args.query:
        parser.error("supply a query or --evaluate")
    index = Index(corpus())
    result = benchmark(index) if args.evaluate else index.search(args.query, args.weight)
    print(json.dumps(result, indent=2))
