"""STEP 5 (optional) — rebuild the summary of a train.py experiment folder.

train.py already calls this at the end; run it by hand after training
subjects in separate processes into the same --out_dir, or to switch the
ensemble on/off without retraining.

    python summarize.py experiments/<name>
    python summarize.py <exp_dir> --no_ensemble
"""

import argparse

from eegpipe.summary import summarize

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("exp_dir")
    p.add_argument("--no_ensemble", action="store_true")
    a = p.parse_args()
    summarize(a.exp_dir, ensemble=not a.no_ensemble)
