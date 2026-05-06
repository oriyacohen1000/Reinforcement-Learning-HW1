"""
Parse the training logs from mnist_2 and mnist_3 and plot all training-loss
curves on a single figure.

Usage:
    python plot_logs.py

Reads:  ./mnist_2_output.log, ./mnist_3_output.log
Writes: ./loss_curves_all.png
"""

import re
import os
import matplotlib.pyplot as plt


LOG_FILES = ["mnist_2_output.log", "mnist_3_output.log"]
OUT_PATH = "loss_curves_all.png"


HEADER_RE = re.compile(r"^===\s*(.+?)\s*(?:\(.*\))?\s*===\s*$")
EPOCH_RE = re.compile(r"epoch\s+(\d+)\s*/\s*\d+\s+loss=([\d.]+)")
ACC_RE = re.compile(r"final test acc\s*=\s*([\d.]+)%")


def parse_log(path):
    """
    Parse a log file and return list of runs: [(name, [(epoch, loss), ...], test_acc)].
    """
    runs = []
    current_name = None
    current_points = []
    current_acc = None

    with open(path, "r") as f:
        for line in f:
            line = line.rstrip("\n")
            m_hdr = HEADER_RE.match(line.strip())
            if m_hdr:
                if current_name is not None:
                    runs.append((current_name, current_points, current_acc))
                current_name = m_hdr.group(1).strip()
                current_points = []
                current_acc = None
                continue
            m_epoch = EPOCH_RE.search(line)
            if m_epoch and current_name is not None:
                epoch = int(m_epoch.group(1))
                loss = float(m_epoch.group(2))
                current_points.append((epoch, loss))
                continue
            m_acc = ACC_RE.search(line)
            if m_acc and current_name is not None:
                current_acc = float(m_acc.group(1))

    if current_name is not None:
        runs.append((current_name, current_points, current_acc))

    return runs


def main():
    all_runs = []
    for path in LOG_FILES:
        if not os.path.exists(path):
            print(f"skipping missing log: {path}")
            continue
        runs = parse_log(path)
        print(f"parsed {len(runs)} run(s) from {path}")
        all_runs.extend(runs)

    if not all_runs:
        print("no runs parsed - nothing to plot")
        return

    fig, (ax_all, ax_zoom) = plt.subplots(2, 1, figsize=(11, 11), sharex=True)

    for name, points, acc in all_runs:
        if not points:
            continue
        epochs = [e for e, _ in points]
        losses = [l for _, l in points]
        label = f"{name}" + (f"  (test={acc:.2f}%)" if acc is not None else "")
        ax_all.plot(epochs, losses, marker="o", markersize=3, linewidth=1.4, label=label)
        if min(losses) >= 0.1:
            ax_zoom.plot(epochs, losses, marker="o", markersize=3, linewidth=1.4, label=label)

    ax_all.set_ylabel("training loss")
    ax_all.set_yscale("log")
    ax_all.set_title("all configs (log scale, full range)")
    ax_all.grid(True, which="both", ls=":", alpha=0.5)
    ax_all.legend(loc="best", fontsize=9)

    ax_zoom.set_xlabel("epoch")
    ax_zoom.set_ylabel("training loss")
    ax_zoom.set_yscale("log")
    ax_zoom.set_title("linear-model configs only (zoomed)")
    ax_zoom.grid(True, which="both", ls=":", alpha=0.5)
    ax_zoom.legend(loc="best", fontsize=9)

    fig.suptitle("MNIST training loss - all configs (parsed from logs)", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=150)
    print(f"\nsaved {OUT_PATH}")


if __name__ == "__main__":
    main()
