# API Compass

Find a Python standard-library function from a description of the task. Search runs locally, with no API key or downloaded model.

```console
$ python compass.py "merge multiple sorted inputs"
```

The first hit is **heapq.merge**. It merges already sorted streams lazily. Each JSON result includes a qualified name, a similarity score and the first line of its documentation.

## Reproduce the experiment

Use CPython 3.12 with docstrings enabled. From the repository root run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v compass
python compass.py "find approximate string matches"
python compass.py "difflib get_close_matchs" --weight 1
python compass.py --evaluate > results.json
```

On Windows use `py -3.12 -m venv .venv` and activate with `.venv\Scripts\Activate.ps1`.

## What changes when names join the search?

Reference run on Linux, CPython 3.12.16. The index contained 401 documented callables across 24 modules. Each of 24 hand-written queries has one or more acceptable API names.

| Ranker | First hit correct | Correct in top 5 | MRR@5 |
| --- | ---: | ---: | ---: |
| Word TF-IDF | 12/24 | 20/24 | 0.632 |
| Character TF-IDF on names | 6/24 | 16/24 | 0.427 |
| 75% word + 25% name | **13/24** | **21/24** | **0.661** |

MRR@5 averages the reciprocal rank of the first acceptable result. A hit at position 3 earns 1/3 and a miss earns zero. The report includes every per-query rank. A single extra hit is a modest change on this small development set. Some queries resemble docstrings closely. These results do not establish performance on real search traffic.

## How ranking works

1. Inspect public callables in a fixed module list. Use module exports when available. Collect names and runtime docstrings separately from the evaluation cases.
2. Split camel case and punctuation. Build a sparse word index over names and documentation with logarithmic term frequency and English stop-word filtering.
3. Fit a second index on character sequences of length 3–5 within name tokens. Partial matches help with misspelled identifiers.
4. Compute cosine similarities via sparse matrix products on unit vectors. Blend the scores with `--weight` between 0 and 1. Return up to five positive matches in stable order. Scores measure similarity, not probability.

For repeated queries build the index once with `index = Index(corpus())` after importing both symbols from `compass`. Call `index.search("median", k=3)`. The CLI rebuilds per invocation. Each ranking sorts all scores, which is reasonable at this scale.

## Failure analysis

“Round a number down”, “all possible orderings of elements” and “running totals from an iterable” all miss the top five. The expected APIs are math.floor, itertools.permutations and itertools.accumulate. Lexical matching struggles when a user knows the concept but shares few terms with its description.

A useful next experiment is to freeze these settings and collect independent paraphrases before comparing semantic retrieval. Platform-specific exports and docstring changes can also move ranks. The test suite checks labels, invalid weights, empty searches, result ordering and a typo.
