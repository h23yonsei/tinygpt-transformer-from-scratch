# TinyGPT from Scratch

[![checks](https://github.com/h23yonsei/tinygpt-transformer-from-scratch/actions/workflows/checks.yml/badge.svg)](https://github.com/h23yonsei/tinygpt-transformer-from-scratch/actions/workflows/checks.yml)

A GPT in PyTorch with 0.8 million parameters that writes text one character at a time, trained on
*The Wonderful Wizard of Oz*. [`notebook_06_h23yonsei.ipynb`](notebook_06_h23yonsei.ipynb) is my
extension of the last of the six notebooks of the course ECO4126 at Yonsei University, Spring 2026.
The six are also here and lead from a bigram model to a Transformer.

- **Loss of 1.36 per character** at the best epoch, on the last 20% of the book, held out from
  training. Guessing evenly among the book's 68 different characters would give 4.22.
- **Six changes** to the course's model, training and sampling. What each one contributes was not
  measured.
- **Overfits after epoch 35 of 100:** the book has only 205,426 characters. There is no separate
  test set.

## 1. How it works

Notebook 06 trains a Transformer with four blocks, four attention heads per block, 128-dimensional
embeddings and a context of 64 characters, for 100 epochs of 300 steps. My notebook trains on Oz
instead of Shakespeare, with these changes:

- **Validation split:** the last 20% of the text is held out.
- **GELU** instead of ReLU, as in GPT-2.
- **Weight tying:** the output layer reuses the token embedding matrix and has no bias.
- **Gradient clipping** at a norm of 1.0.
- **Cosine schedule** for the learning rate, from 3e-4 to 0.
- **Temperature and top-k** sampling.

## 2. Results across all stages

Mean cross-entropy per character in the first and the last training epoch, and on the held-out text
after the last one:

| Notebook | Model | Text | First epoch | Last epoch | Validation | Epochs |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 01 | Bigram | Names | 2.5290 | 2.5237 | — | 20 |
| 02 | MLP on the last 3 characters | Names | 2.3573 | 2.2642 | — | 30 |
| 03 | MLP on the last 16 characters | Shakespeare | 2.5999 | 1.8584 | — | 10 |
| 04 | Token and position embeddings, no attention | Shakespeare | 3.0562 | 2.4574 | — | 100 |
| 05 | One causal self-attention head | Shakespeare | 2.9403 | 2.2439 | — | 100 |
| 06 | Transformer | Shakespeare | 2.6609 | 1.3316 | — | 100 |
| **06_h23yonsei** | **Notebook 06 with my six changes** | **Oz** | **6.4474** | **0.9577** | **1.4170** | **100** |

Losses on different texts are not comparable. The lowest validation loss is 1.3596, at epoch 35. My
first epoch starts high because of the weight tying: untrained, the model expects every character to
repeat.

An excerpt generated after the last epoch (prompt "Dorothy", temperature 0.8, top-k 40). Few
sentences are grammatical:

```text
“Oh, yes,” said the Tin Woodman. “You must tremble
away him, so she will protect care not hurt,” said the Lion.
```

## 3. Running it

```bash
pip install -r requirements.txt
jupyter notebook
python tools/check_notebooks.py              # compare the results table with the stored outputs
python tools/check_notebooks.py --execute    # re-run every notebook first and allow 5%
```

Without `--execute`, the check needs only Python 3. Notebook 06 and mine take about 15 and 20
minutes on a Colab T4, or two and three hours on a laptop CPU.

## 4. Credits and license

The course's notebooks follow Andrej Karpathy's
[*Let's build GPT*](https://www.youtube.com/watch?v=kCc8FmEb1nY) lecture and
[`makemore`](https://github.com/karpathy/makemore). They download `names.txt` from `makemore` and
Tiny Shakespeare from [`char-rnn`](https://github.com/karpathy/char-rnn). `input.txt` is the text of
L. Frank Baum's novel from [Project Gutenberg](https://www.gutenberg.org/ebooks/55), in the public
domain in the US.

My changes in `notebook_06_h23yonsei.ipynb`, `tools/` and this README are under the
[MIT License](LICENSE). Notebooks 01–06, and the code that mine takes from Notebook 06, remain the
course's material.
