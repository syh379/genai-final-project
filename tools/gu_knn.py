"""Score one image directory with Gu's own calc_knn, unmodified.

Author: Varun Chandra.

His mem_ratio.py CLI loops over every .pkl in an expdir, regenerates into a single shared
fid-tmp directory (overwriting each time) and drops the first snapshot after sorting
(`network_pts[1:]`, since his runs have a 000000 snapshot and ours do not). Neither suits a
per-snapshot rescore that has to keep the images for a second metric.

So this imports his `calc_knn` and calls it exactly as his `main()` does, on a directory of
images we generated with his own generate_edm.py. His file is not edited.

  torchrun --standalone --nproc_per_node=1 tools/gu_knn.py IMGDIR REFZIP LOG OUTNPZ N
"""
import sys
from pathlib import Path

GU = Path("/data_new/vchandr2/scratch/diffmem")
sys.path.insert(0, str(GU))

import torch  # noqa: E402
from torch_utils import distributed as dist  # noqa: E402
from mem_ratio import calc_knn  # noqa: E402

imgdir, refzip, log, outnpz, n = sys.argv[1:6]
dist.init()
calc_knn(image_path=imgdir, ref_path=refzip, log_path=log,
         knn_save_path=outnpz, num_expected=int(n), seed=0, batch=512)
