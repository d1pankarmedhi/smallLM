# Chapter 21: Data size and duplication

**Diagram:** [open the figure](../diagrams/ch21_data.html)

**Question:** How much does the amount of training data matter at this scale,
and what happens when the same data is repeated?

**What changed:** No model code. `smalllm/chapters/ch21_data/run.py` trains
only the two counting baselines from chapters 00 and 01 (unigram and smoothed
bigram), on fractions of the training tokens (10%, 25%, 50%, 100%) and on 2x
and 4x exact copies of the full training set. It evaluates all of them on the
same held-out slice. The point is that the effect is visible without any
gradient descent at all.

**Why it works:** Both models estimate token statistics. With 10% of the data
the bigram table has seen only a tenth of the sentence openings and rare pairs,
so unseen contexts fall back to the unigram distribution more often. With
duplicated data the tables see the same pairs more times, which does not add
information: it sharpens the model's confidence in what it already knew, and
the held-out score of the bigram gets worse while the unigram, which only
depends on token frequency, moves slightly up.

**Result** (measured on TinyStories, `results/ch21_data_seed1337.json`,
held-out slice of 276,632 tokens, bytes per token 4.0701):

| Fraction | Repeats | Effective epochs | Train tokens | Unigram BPB | Bigram BPB |
|---|---|---|---|---|---|
| 0.10 | 1 | 0.10 | 50,000 | 2.3148 | 1.8038 |
| 0.25 | 1 | 0.25 | 125,000 | 2.1987 | 1.6449 |
| 0.50 | 1 | 0.50 | 250,000 | 2.1461 | 1.5452 |
| 1.00 | 1 | 1.00 | 500,000 | 2.1180 | 1.4783 |
| 1.00 | 2 | 2.00 | 1,000,000 | 2.1053 | 1.5011 |
| 1.00 | 4 | 4.00 | 2,000,000 | 2.0996 | 1.5252 |

**Run it:**

```sh
python -m smalllm.chapters.ch21_data.run --corpus data/tinystories_valid.txt
```

**What to notice:** Going from 10% to 100% of the corpus lowered the bigram BPB
from 1.8038 to 1.4783, a drop of 0.33 bits per byte, with no architecture and
no optimizer. Duplicating the same 100% twice and four times made the bigram
worse (1.5011 and 1.5252) while the unigram barely moved: the same tokens seen
again are not new information. This is the same chapter the 14.6M transformer
would face if you trained it on one 277 KB book for 1200 epochs.
