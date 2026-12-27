# Chapter 22: Dropout and weight decay

**Diagram:** [open the figure](../diagrams/ch22_regularization.html)

**Question:** With 5.2M training tokens and 14.6M parameters, does the model
overfit, and do the standard regularizers actually change the held-out score?

**What changed:** Nothing in the code. `smalllm/chapters/ch22_regularization/model.py`
is the chapter 04 model, and the experiments are config overrides run through the
harness:

```sh
# dropout sweep
python -m smalllm.core.train --chapter ch22_regularization --seed 1 --device cuda --set dropout=0.0
python -m smalllm.core.train --chapter ch22_regularization --seed 1 --device cuda --set dropout=0.1
python -m smalllm.core.train --chapter ch22_regularization --seed 1 --device cuda --set dropout=0.3

# weight decay sweep
python -m smalllm.core.train --chapter ch22_regularization --seed 1 --device cuda --set weight_decay=0.0
python -m smalllm.core.train --chapter ch22_regularization --seed 1 --device cuda --set weight_decay=0.1
python -m smalllm.core.train --chapter ch22_regularization --seed 1 --device cuda --set weight_decay=0.3
```

**Why it works:** Dropout zeroes a fraction of activations during training so
the network cannot rely on any one pathway. Weight decay shrinks the weights
toward zero, limiting how sharp a fit the model can make. Both trade training
loss for held-out loss when overfitting is real; when it is not, they cost
quality. At 20M training tokens over 5.2M distinct tokens the baseline sees
about 4 epochs, so the question is empirical, not obvious.

**Result:** not measured yet. The rows arrive when the commands above are run on
the T4; the harness writes them to `results/ch22_regularization_seed1.json` and
`scripts/results_table.py` picks them up automatically.

**What to notice:** Chapter 19's gradient-accumulation result (`1.0596` BPB
against the baseline `0.8665`) is the cautionary tale that belongs with this
chapter: with a fixed token budget, changing how many optimizer steps you take
changes the result far more than small regularizer tweaks tend to.
