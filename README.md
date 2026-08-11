# Lab 4 — Hand-Written vs. AI-Generated Code: A Head-to-Head Comparison

A follow-up to [lab3-from-scratch-ml](https://github.com/YOUR_USERNAME/lab3-from-scratch-ml):
the same set of ML preprocessing/distance/statistics/clustering functions,
reimplemented with the help of an AI coding assistant (Claude, Anthropic),
then rigorously compared against the original hand-written version using
automated unit tests and a performance benchmark.

Built for a university Machine Learning lab assignment (Subject: 23CSE301,
Lab Session 04), which explicitly required using a GenAI tool to reproduce a
prior lab's code, writing unit tests, and benchmarking the two versions
against each other.

## What's inside

| File | What it does |
|---|---|
| `lab3_own.py` | The original hand-written functions (copied from [lab3-from-scratch-ml](https://github.com/YOUR_USERNAME/lab3-from-scratch-ml) for direct comparison) — loop-based |
| `lab4_ai_generated.py` | The same functions, regenerated with Claude's help — vectorized using NumPy broadcasting instead of Python loops |
| `test_lab3_lab4.py` | 27 unit tests covering both versions: correctness vs. NumPy/SciPy, and K-Means correctness on synthetic data |
| `compare_kmeans_performance.py` | Benchmarks both K-Means implementations for speed and clustering quality across 4 dataset sizes |

## The headline result

The AI-generated (vectorized) version was **6× to 88× faster** than the
hand-written (loop-based) version, because it replaces per-sample Python loops
with a single batched NumPy array operation.

**But** — despite using "the same" random seed, the two versions didn't always
converge to identical clusters. Their agreement (measured via Adjusted Rand
Index) ranged from a perfect 1.0 down to as low as 0.39 depending on dataset
size. This turned out to be caused by a subtle difference in *which* NumPy
random-number API each version used (`numpy.random.seed()` vs.
`numpy.random.default_rng()`) — both are valid, but they produce different
random sequences for the same seed value, so the two versions picked
different starting centroids.

**Takeaway:** AI-generated code can be both correct *and* meaningfully faster
than hand-written code, but "faster and correct" doesn't automatically mean
"identical output" — subtle implementation choices can still cause divergence,
especially in algorithms like K-Means that are sensitive to initialization.

## Running it yourself

```bash
pip install -r requirements.txt
python -m pytest test_lab3_lab4.py -v
python compare_kmeans_performance.py
```

## AI usage disclosure

Per the assignment's requirements, all AI-generated code in `lab4_ai_generated.py`
is marked with inline comments crediting the tool used (Claude, Anthropic).
The full prompt log / conversation history used to generate this code is
available on request (submitted separately as part of the coursework
requirement, not included in this public repo for brevity).

## License

MIT
