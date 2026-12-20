# Alpaca offline adaptation prompts

The prompt-only gzip archive contains 2,000 derived Stanford Alpaca instructions and optional inputs (no original target answers). Source: https://github.com/tatsu-lab/stanford_alpaca, alpaca_data.json, distributed under CC BY-NC 4.0; see ALPACA_DATA_LICENSE. Attribution: Stanford Alpaca authors (Taori et al., 2023). The script concatenates instruction and input using the pinned DeepSpec formatting. The manifest records source hashes, seed and excluded indices.

The complete 52,002-row Stanford and pinned DeepSpec sources were verified to correspond exactly after NFKC, case-fold and whitespace normalization. All 500 sampled DeepSpec Alpaca indices and their normalized instructions/prompts were excluded, including the 64 frozen evaluation prompts. The yellow-zone launcher rechecks actual tokenized held-out IDs, normalized text and token IDs before training. Inputs are not truncated.
