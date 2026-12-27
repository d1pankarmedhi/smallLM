# Chapter 02: The fixed-window MLP

**Diagram:** [open the figure](../diagrams/ch02_mlp.html)

**Question:** Can a neural network predict the next token from a fixed window
of previous tokens, with no attention at all?

## First principles

A chapter 01 bigram looks at one previous token. To use more history, feed a
fixed window of `context_size = 64` previous tokens into a neural network.
Each token id indexes a row of an embedding table: an embedding is a learned
vector of numbers, here length `n_embd = 64`, so the table has 50,257 rows
and shape `(50257, 64)`. Stacking 64 vectors gives 4,096 numbers. An MLP
(multilayer perceptron) maps that flat vector through a hidden layer (`fc1`:
4,096 inputs to `hidden = 208` units), a ReLU (`max(0, x)`), and a linear
output layer (`fc2`: 208 to 50,257 logits). A logit is an unnormalized score
for one vocabulary token before softmax turns the row into probabilities.
Cross entropy is the loss, `-ln p(correct)`. The model has 14,572,337
parameters.

No single learned function is shared across time slots: the model
concatenates the 64 positions in a fixed order and flattens them, so position
0 and position 63 enter different input weights of `fc1`. The same token in
the first slot and in the last slot has no shared role, and the hard 64-token
cut-off hides anything older. Chapter 03 replaces slots with content-based
attention.

## The idea

This is the model of Bengio et al. (2003), "A Neural Probabilistic Language
Model". Learned embeddings let similar tokens share statistics, and the MLP
can learn any function of the whole window. The chapter isolates the cost of
fixed slots. There is no attention, no residual connection, and no
normalization layer.

## Step by step

1. Given ids of shape `(B, T)`, append `C - 1 = 63` left-pad tokens
   (`pad_id = 50256`, the last vocabulary id) where history is missing. For
   `B = 2` and `T = 8`, the padded tensor has shape `(2, 71)`.
2. Embed every padded id: `(2, 71) -> (2, 71, 64)`.
3. Slide a window of 64 embeddings with `unfold(1, 64, 1)`, giving
   `(B, T, 64, 64)`: one 64-token window for each of the `T` positions.
4. Flatten each window to 4,096 values: `(B, T, 64, 64) -> (B * T, 4096)`.
5. Apply dropout, then `fc1` (4096 -> 208), ReLU, and `fc2` (208 -> 50,257)
   to get logits `(B * T, 50257)`, reshaped back to `(B, T, 50257)`.
6. Compute cross entropy against the next-token targets.

    padded = cat([pad x (C - 1), idx], dim=1)          # (B, T + C - 1)
    emb = token_embedding[padded]                      # (B, T + C - 1, E)
    windows = unfold(emb, dim=1, size=C, step=1)       # (B, T, C, E)
    flat = reshape(windows, (B * T, C * E))
    h = relu(flat @ fc1_weight + fc1_bias)             # (B * T, hidden)
    logits = h @ fc2_weight + fc2_bias                 # (B * T, vocab)

## What changed in the code

`smalllm/chapters/ch02_mlp/model.py` defines the first neural model. `Config`
(lines 24-29) sets `vocab_size = 50257`, `context_size = 64`, `n_embd = 64`,
`hidden = 208`, and `dropout = 0.1`. `MLPLanguageModel` starts at line 32
with the embedding at line 39 and the two linear layers at lines 41-42. The
left padding is at lines 63-65, `unfold` at line 72, the flatten at line 76,
and the MLP at lines 80-82. Parameter count is 14,572,337: 3,216,448 in the
embedding, 852,176 in `fc1`, and 10,503,713 in `fc2`.

## Result

| Field | Value |
|---|---|
| Params | not measured yet |
| Val BPB | not measured yet |
| Uniform BPB | not measured yet |
| Wall time | not measured yet |
| Device | not measured yet |

No measured row exists yet, so there is no BPB to compare with chapter 04's
0.8665. The shapes and 14,572,337 parameters are verified from the code;
quality is not. A run on the same split and token budget would show whether
fixed windows close the gap to attention.

## Run it

```sh
python -m smalllm.core.train --chapter ch02_mlp --seed 1 --device cuda
```

## What to notice

The window is fixed at 64 tokens and the forward pass raises an error above
that length. Content older than the window is unreachable. Chapter 04 sets
`context_size = 512` and makes each query read any earlier position directly.

The vocabulary projection dominates the parameter count. `fc2` alone has
10,503,713 parameters and the embedding has 3,216,448, while `fc1` has
852,176. Tying the embedding and output head in chapter 05 targets this kind
of cost.

Padding is not masked. Positions near the start of a sequence see 63 pad
tokens, using id 50256, also the GPT-2 end-of-text token. The model has to
learn that pads carry no history. Chapter 03 needs no padding.

## Check yourself

1. Why does the model need `C - 1 = 63` left-pad tokens?
2. For `B = 2`, `T = 8`, what are the shapes after `unfold` and after `fc1`?
3. Why does swapping two tokens in the window change more than the same two
   vectors swapped in an unordered set?

**Answers.** Each of the `T` positions needs a full 64-token window, and
padding supplies the missing history at the start, so the padded length is
`T + 63`. `unfold` gives `(2, 8, 64, 64)`; flattening gives `(16, 4096)` and
`fc1` gives `(16, 208)`. The flattened vector carries each token in a fixed
slot, and `fc1` has separate input weights for each slot, so position matters
to the MLP.
