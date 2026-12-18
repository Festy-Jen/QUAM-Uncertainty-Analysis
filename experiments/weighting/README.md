# QUAM trajectory-weighting diagnostic

This folder documents the **100-MNIST-image sensitivity analysis** described in the Practical Work report. The image predictions and loss arrays were generated with the upstream [`ml-jku/quam`](https://github.com/ml-jku/quam) pipeline. The stored `.pkl` files are deliberately excluded from this repository.

`check_quam_weighting.py` is a **reconstructed analysis script** based on the report's stated formula. It has been **run and verified against the real QUAM MNIST pickle** (`data/quam_mnist_preds.pkl`, logged in `RUN_LEDGER.csv`). It computes per-sample Setting-B KL(reference || sample), then compares uniform aggregation over every stored step/model with training-loss softmax weights using temperature `0.001`. It also calculates a first-ten-steps sensitivity condition and reports the effective number of weighted samples.

From the repository root:

```bash
python experiments/weighting/check_quam_weighting.py --input data/quam_mnist_preds.pkl --n-images 100 --temperature 0.001
```

This verified run reproduces the values reported in Table 4 of the report: unweighted mean `0.067677`; weighted-all mean `0.000583`; first-step total normalized weight approximately `0.971512`; effective sample count approximately `10.59`.