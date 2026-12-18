# Practical-work experimental supplements

These files supplement the central image prediction analysis. They are deliberately separate from the main `run_all.py` workflow.

- `experiments/llm/`: an exploratory Qwen output-head perturbation notebook and an audit summary of saved MAQA*/AmbigQA* results. This does **not** implement QUAM.
- `experiments/weighting/`: a reconstructed weighting sensitivity diagnostic (`check_quam_weighting.py`), verified against the saved QUAM MNIST pickle (`data/quam_mnist_preds.pkl`, reproducing Table 4).

Do not place original large prediction files, model checkpoints, or Colab outputs in the public source repository.
