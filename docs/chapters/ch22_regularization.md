# Chapter 22: Dropout and weight decay

**Diagram:** [open the figure](../diagrams/ch22_regularization.html)

## First principles

Overfitting is when training loss keeps falling while held-out loss stops
improving. The model is chapter 04's transformer: `vocab_size = 50257`,
`context_size = 512`, `n_embd = 128`, `n_head = 8`, `n_layer = 8`,
`dropout = 0.1`, with 14564945 parameters. The training corpus has 5256022 tokens and the budget is 20000000 tokens,
about 20000000 / 5256022 = 3.8 epochs. With about 2.8 parameters per training token, overfitting is
possible but not automatic.

Dropout zeros each activation at random with probability `dropout` during
training so the model cannot rely on one pathway; evaluation turns it off.
Here it sits after the attention softmax, on the attention output, and at the
end of the MLP. Weight decay pulls each parameter toward zero per step by a
fraction `lr * weight_decay` (default 0.1). Both trade training fit for
held-out loss when overfitting exists.

## The idea

No module code changes. Train the chapter 04 model six times at seed 1 with
the same 20000000-token budget, batch 16 and schedule, using `--set` overrides:
dropout 0.0, 0.1, 0.3 and weight_decay 0.0, 0.1, 0.3. Defaults reproduce
chapter 04. Compare each final validation BPB with the baseline
0.8665 +- 0.0008, keeping the model, data order and optimizer identical.

## Step by step

1. Build the chapter 04 model from
   `smalllm/chapters/ch22_regularization/model.py` (Config lines 43-49), with
   14564945 parameters.
2. `smalllm.core.train` applies `--set dropout=...` or `weight_decay=...` as a
   float, then trains with batch 16, context 512, grad_accum 1, budget
   20000000 (2441 steps), lr 0.001 cosine to 0.0001 after 100 warmup steps,
   clip 1.0.
3. Dropout sweep, weight decay left at 0.1: p in {0.0, 0.1, 0.3}. Attention
   weights of shape (16, 8, 512, 512) pass `attn_dropout` before multiplying
   `v`; the attention output (16, 512, 128) passes `resid_dropout`; the MLP
   hidden layer (16, 512, 512) ends in `nn.Dropout`. At p = 0.0 all are
   identities.
4. Weight decay sweep, dropout left at 0.1: AdamW applies
   `1 - lr * weight_decay` per step at 0.0, 0.1 and 0.3. At lr = 0.001,
   weight_decay 0.3 removes 0.0003 of each weight per step, weakening as lr
   decays. With `no_decay_1d = False` and `fused_adamw = False`,
   `build_optimizer` makes one AdamW group over all parameters.
5. Validation BPB is scored every 200 steps and at step 2441. A one-seed
   difference under about 0.002 is inside chapter 04's 0.0008 seed noise.

## What changed in the code

Nothing in the model. `smalllm/chapters/ch22_regularization/model.py` is
chapter 04 with the same Config; dropout is wired at lines 62-63
(`attn_dropout`, `resid_dropout`), used at lines 78 and 82, and in the MLP at
line 92. `apply_overrides` in `smalllm/core/train.py` (line 61, called at line
243) applies `--set`. `build_optimizer` in `smalllm/core/optim.py` builds one
AdamW group with `weight_decay = cfg.weight_decay` at line 135 when
`no_decay_1d` is false. `eval_bpb` calls `model.eval()`, so dropout is off at
scoring.

## Result

Not measured yet. There is no `results/ch22_regularization.json`. The six
commands in Run it measure it: each trains on the T4 and writes a seed-1 file.
Because the name depends only on chapter and seed, all six write
`results/ch22_regularization_seed1.json` unless each run is given its own
`--results-dir`. The sweep answers whether any override beats
0.8665 +- 0.0008 beyond seed noise: if none does, regularization is not the
lever at 3.8 epochs; if 0.0 is worse, the defaults were already helping.

## Run it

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

Each sweep leaves the other regularizer at its default: weight_decay 0.1 for
the dropout rows, dropout 0.1 for the weight decay rows.

## What to notice

The default pair (dropout 0.1, weight decay 0.1) is chapter 04's setup, so the
informative rows are 0.0 and 0.3. Dropout acts only in training mode;
validation BPB is measured with dropout off. Weight decay's per-step pull is
`lr * weight_decay`, so a decaying learning rate changes the total shrink;
weight_decay 0.3 is not three times the default effect.

Chapter 19 is the scale warning: changing optimizer step count moved BPB from
0.8665 to 1.0596, a gap of 0.1931, more than 200 times the 0.0008 seed noise.
So a one-seed regularizer difference under 0.002 needs more seeds before it
counts.

## Paper

Srivastava, Hinton, Krizhevsky, Sutskever and Salakhutdinov (2014), "Dropout: A
Simple Way to Prevent Neural Networks from Overfitting", Journal of Machine
Learning Research 15, 1929-1958,
https://jmlr.org/papers/v15/srivastava14a.html, introduced dropout: randomly
drop units during training so units cannot co-adapt, then use the unthinned
network at test time. Figure 2 of the paper shows a unit present with
probability p during training and present with its weights multiplied by p at
test time; the paper reports improvements on vision, speech, document
classification and computational biology tasks.

Loshchilov and Hutter (2019), "Decoupled Weight Decay Regularization",
https://arxiv.org/abs/1711.05101, show that L2 regularization and weight decay
are equivalent for SGD but not for adaptive methods such as Adam, and that
decoupling the decay from the gradient update improves Adam's generalization
enough to compete with SGD with momentum on image classification.

**Paper figure:** [open the figure](../diagrams/ch22_regularization_paper.html)

The figure shows dropout during training with p = 0.1 (keep probability 0.9,
survivors scaled by 1/0.9 = 1.111) and evaluation as the identity, plus the
decoupled AdamW step `w = w x (1 - lr x wd)` in one parameter group. This is
the inverted-dropout form in PyTorch and in `attn_dropout`, `resid_dropout` and
the MLP of `smalllm/chapters/ch22_regularization/model.py`; with
`no_decay_1d = False`, `build_optimizer` in `smalllm/core/optim.py` places all
parameters in that one group. The two three-point sweeps over dropout
0.0/0.1/0.3 and weight_decay 0.0/0.1/0.3 have no measured row yet; the default
pair keeps chapter 04's 0.8665 +- 0.0008.
