# Reinforcement Learning - HW1

**Students:** Oriya Cohen, Ilana Stolovas

---

## Setup (run once)

Create and activate a Python 3.10 venv, and install all dependencies from `requirements.txt`. All subsequent commands assume this venv is active and that the working directory is the repo root (`Reinforcement-Learning-HW1/`).

---

## Question 4.1.1 — baseline MNIST classifier

- **File:** `mnist/mnist.py`
- **Description:** Trains a 784→10 linear classifier with vanilla SGD
  (lr=1e-3, batch size 100, 20 epochs). Prints the training loss for
  every batch and the test accuracy at the end. Saves
  `mnist/model.pkl` and the per-batch loss plot
  `mnist/loss_batch_training.png`.
- **Command:**

```bash
python mnist/mnist.py | tee mnist/mnist_1_output.log
```

---

## Question 4.1.2 — optimizer configurations

- **File:** `mnist/mnist_2.py`
- **Description:** Same linear architecture as Q4.1, but trains 6
  configurations (varying learning rate, momentum, batch size,
  normalization and optimizer — see the `CONFIGS` list) for 100 epochs
  each. Prints per-epoch loss and final test accuracy for each. Saves
  one `.pkl` per config to `mnist/models/` and a combined loss-curve
  plot to `mnist/loss_curves.png`.
- **Command:**

```bash
cd mnist && python mnist_2.py | tee mnist_2_output.log; cd ..
```

---

## Question 4.1.3 — deeper model

- **File:** `mnist/mnist_3.py`
- **Description:** Adds a hidden layer (784 → 500 → ReLU → 10) and
  trains it with the best configuration from Q4.2 (Adam, batch size
  128, normalization, 100 epochs). Prints the per-epoch loss and final
  test accuracy. Saves `mnist/models/mnist_3_deeper.pkl` and the loss
  curve `mnist/loss_curve_mnist_3.png`.
- **Command:**

```bash
cd mnist && python mnist_3.py | tee mnist_3_output.log; cd ..
```

---

## (Optional) Combined MNIST comparison plot

- **File:** `mnist/plot_logs.py`
- **Description:** Re-parses `mnist/mnist_2_output.log` and
  `mnist/mnist_3_output.log` and writes a combined figure
  `mnist/loss_curves_all.png`. Requires the two logs to already exist
  (run Q4.2 and Q4.3 first).
- **Command:**

```bash
cd mnist && python plot_logs.py; cd ..
```

---

## Question 4.2 — CartPole random search

- **File:** `gym_cart_pole.py`
- **Description:** Linear policy whose 4 weights are sampled uniformly
  in [-1, 1]. Repeats the random search 1000 times; for each search
  samples weight vectors until an episode reaches reward 200 and
  records how many tries it took. Prints the mean number of episodes
  and shows a histogram of episodes needed.
- **Command:**

```bash
python gym_cart_pole.py
```

---

## Question 3.3 — most-probable word

- **File:** `Theory_question_3.3.py`
- **Description:** Viterbi-style DP that finds the most probable word
  of length `K_VALUE` (default 5) over the alphabet {B, K, O} given
  the transition matrix and end-state probabilities defined in the
  script. Prints the most probable word and its probability.
- **Command:**

```bash
python Theory_question_3.3.py
```

---

## Notes

- **MNIST download.** All `mnist*.py` scripts call
  `torchvision.datasets.MNIST(..., download=True)`. If the default
  mirrors are blocked, fetch the files manually:

  ```bash
  cd mnist/data/MNIST/raw && \
  for f in train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz \
           t10k-images-idx3-ubyte.gz   t10k-labels-idx1-ubyte.gz; do
      curl -fsSL -O "https://ossci-datasets.s3.amazonaws.com/mnist/$f"
  done && cd ../../..
  ```
