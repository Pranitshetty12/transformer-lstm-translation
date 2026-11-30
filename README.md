# Transformer architecture and matched LSTM experiment

Python, PyTorch, NumPy and Matplotlib. Start with [the experiment report](runs/benchmark/report.html) for measured results, learning curves, translations and attention visualizations.

## Present the project

Double-click `OPEN_PRESENTATION.cmd` to open the saved dashboard. No server or Python installation is needed to view it. Use **Presentation mode** to hide the navigation, the attention tabs to switch figures, and **Print / Save PDF** for a printable copy. The page displays saved experiment results; it does not start training.

`frontend.html` defines the visual layout and controls, and `frontend.py` populates it from the experiment data. Running `python report.py` with the project dependencies installed regenerates the dashboard and figures using the same design.

## What is implemented

- A custom encoder–decoder Transformer following [Attention Is All You Need](https://arxiv.org/abs/1706.03762): scaled dot-product attention, multi-head projections, sinusoidal positions, residual connections, **post-layer normalization**, ReLU feed-forward networks, padding and causal masks. No `nn.Transformer`, `nn.MultiheadAttention`, `nn.LayerNorm` or fused attention is used by the model.
- Correct custom layer normalization: population variance, epsilon inside the square root, learned scale and bias. Joint source/target BPE permits the shared embedding/output matrix in section 3.4 of the paper.
- A stacked encoder–decoder LSTM using [Luong general attention](https://aclanthology.org/D15-1166/), without input feeding. The recurrent layers use `nn.LSTM`. Its hidden size is chosen analytically to approximately match the Transformer's parameter count. Both models share their input/output embeddings within the model.
- A shared sequence-to-sequence pipeline: train-only BPE, deduplicated fixed splits, dynamic padding, shuffled batches with length buckets, teacher forcing, label smoothing, Adam, gradient clipping, checkpoint save/resume and greedy inference.
- Fair token accounting: both models receive the same batch sequence and exactly the same source and target training-token counts for each seed. Both are scored at the final budget, not at separately chosen early-stopped checkpoints.
- Three-seed evaluation; unsmoothed token-weighted test perplexity; paired sentence bootstrap intervals; learning-rate and gradient plots. NumPy supplies deterministic shuffling, statistical aggregation, bootstrap sampling and attention analysis.
- Attention plots for **all layers and heads**: encoder self-attention, decoder self-attention and cross-attention. Raw arrays, entropy statistics and teacher-forced reference text are exported.

## Architecture versus experiment scale

The `cpu` profile preserves the original architecture's structure at a smaller size: 2 layers, 64-dimensional embeddings, 4 heads, 256-dimensional feed-forward layers. The delivered experiment trains this profile on a subset of OPUS Books English–Italian.

The `paper-base` profile uses 6 encoder and 6 decoder layers, dimension 512, 8 heads and feed-forward dimension 2048. Its default warmup is 4,000 updates and its peak learning rate follows the paper's formula. This profile is implemented and its forward pass checked; it has **not** been trained to reproduce the paper's WMT result. Vocabulary, corpus, token budget and hardware remain experiment choices.

## Install and inspect

Use Python 3.11 or later. A virtual environment is recommended for a new installation:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m unittest test_project -v
```

The delivered run was executed on this PC using CPU PyTorch. `environment.json` records exact versions. For a GPU installation, install the appropriate PyTorch build for your CUDA environment separately.

## Reproduce the delivered run

Run commands from this project directory. The saved `data/opus_en_it` directory contains the exact split records, encoded IDs, tokenizer and hashes used for the experiment. Reuse it to avoid dataset or tokenizer drift.

```powershell
python compare.py --data data/opus_en_it --output runs/reproduction --steps 600 --seeds 11 22 33
python report.py --run runs/reproduction --data data/opus_en_it
```

To continue an interrupted run, repeat its command with `--resume`. The step budget, data, schedules and model configuration must match. Completed runs can be loaded with `--resume`; increasing the budget requires a new experiment directory. Checkpoints include model and optimizer state, RNG state and the configuration. Only load checkpoints you trust.

To prepare another split or use a parallel TSV file (source sentence, tab, target sentence; no header):

```powershell
python compare.py --prepare --data data/new_split --output runs/new_split --max-pairs 6000 --max-length 64 --vocab-size 1500 --steps 600 --seeds 11 22 33
python compare.py --prepare --tsv pairs.tsv --data data/custom --output runs/custom --steps 600 --seeds 11 22 33
```

The default source is [OPUS Books](https://huggingface.co/datasets/Helsinki-NLP/opus_books), English–Italian. Review the dataset's terms before redistribution. No account is needed for its public download.

For a larger run, choose `--profile paper-base`, an appropriate vocabulary and sequence length, and enough updates to exceed warmup. The model scales substantially in memory and runtime; the CPU experiment does not establish its full-scale performance.

## Translation and attention

```powershell
python translate.py --checkpoint runs/benchmark/transformer_seed11.pt --text "I am here."
python translate.py --checkpoint runs/benchmark/lstm_seed11.pt --text "I am here."
python visualize.py --checkpoint runs/benchmark/transformer_seed11.pt
```

The visualization command chooses the first short test pair independently of model quality. To examine a specific pair, add `--source-text "I am here." --target-text "Io sono qui."`. The checkpoint supplies model dimensions automatically. `report.py` uses the first five test sentences for generation examples, rather than selecting good outputs.

## How to interpret the experiment

The data split seed is fixed separately from training seeds. Normalized source duplicates are removed before splitting; tokenizers are trained only on the training split, then the same length filter is applied to each split. Actual counts and hashes are in `data/opus_en_it/manifest.json`. This is a sentence split, not a document split; nearby passages may occur in different partitions.

Test perplexity is `exp(sum(target negative log-likelihood) / count(non-padding target tokens))`. EOS is included, BOS and padding are excluded. Evaluation does not apply label smoothing. Relative improvement is `100 * (1 - Transformer PPL / LSTM PPL)`. A negative result means the LSTM was better. The 10% target is evaluated and reported; it is not guaranteed.

Both models use Adam with betas `(0.9, 0.98)`, epsilon `1e-9`, smoothing `0.1`, dropout `0.1` and gradient clipping at `1.0`. The CPU Transformer uses 100-step warmup, peak learning rate `0.002` and inverse-square-root decay; the LSTM uses fixed learning rate `0.001`. These preselected settings were not searched using test scores. Equal tokens and similar parameters do not imply equal compute or equally optimized models. Stronger tuning and longer training can change the conclusion.

Bootstrap intervals resample paired test sentences, conditional on each trained pair. They do not quantify all sources of uncertainty. Three seeds give a limited view of training variability. Attention entropy describes concentration, not a causal explanation or proof of contextual understanding. The saved translations expose practical quality limits.

## Files and verification

| File | Purpose |
|---|---|
| `model.py` | Custom Transformer, attentive LSTM and decoding |
| `data.py` | Data preparation, train-only BPE, batching and audit hashes |
| `compare.py` | Training, exact shared schedules, evaluation and checkpoints |
| `visualize.py` | All-layer/head attention maps and NumPy statistics |
| `report.py` | Report, bootstrap intervals, curves and sample translations |
| `translate.py` | Inference from either model's checkpoint |
| `test_project.py` | Mathematical, leakage, masking, overfit and resume tests |
| `runs/benchmark` | Measured results and trained checkpoints |

Tests cover layer normalization against PyTorch, sinusoidal positions against NumPy, custom attention against a reference, future-token leakage, padding invariance for both models, residual normalization order, dynamic batching, parameter counts, token-weighted perplexity, checkpoint reload, source deduplication and disjoint splits, exact resume and a tiny copy task that both architectures learn.

The first prototype was based on [prajaktakini/transformer_from_scratch](https://github.com/prajaktakini/transformer_from_scratch), commit `34a4ae7360ecce8a01e70e8e7d1646731a556c2f`. The current model is a fresh implementation against the paper, replacing that prototype's pre-LN ordering and variance bug. The earlier 60-update results and checkpoints are superseded; word-token perplexities from that run must not be compared with these subword perplexities.
