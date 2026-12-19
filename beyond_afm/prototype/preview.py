"""Quick look at a domain's synthetic examples: python beyond_afm/prototype/preview.py <domain> [out.png]"""
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from proto import domain, render_labels, to_grid  # noqa: E402

dom = domain(sys.argv[1])
rng = np.random.default_rng(0)
fig, ax = plt.subplots(3, 6, figsize=(16, 8.4))
for j in range(6):
    ex = dom.make_one(rng)
    lab, _ = render_labels(ex["spots"], dom.TILE, dom.UP)
    for i in range(3):
        ax[i, j].imshow(to_grid(ex["frames"][i], dom.UP), cmap="gray")
        if i == 1:
            ax[i, j].contour(lab > 0, [0.5], colors="r", linewidths=0.7)
        ax[i, j].set_title(["t-1", "t (labels red)", "t+1"][i], fontsize=8)
        ax[i, j].axis("off")
fig.suptitle(dom.__doc__.strip().splitlines()[0], fontsize=10)
fig.tight_layout()
fig.savefig(sys.argv[2] if len(sys.argv) > 2 else f"/tmp/{sys.argv[1]}_preview.png", dpi=70)
