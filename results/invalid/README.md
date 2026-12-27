# Invalidated runs

`ch10_alibi_*_buggy_mask.json` were measured on the original chapter 10 model,
whose ALiBi bias mask zeroed the causal side of the distance matrix. The
effective bias on scored positions was 0, so the run measured chapter 04 with
the position embedding table removed (0.8837 BPB), not ALiBi. The model mask
was corrected; a fresh T4 run replaces these rows.
