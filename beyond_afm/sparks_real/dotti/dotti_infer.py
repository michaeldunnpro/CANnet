"""Run Dotti et al.'s published 3D U-Net (final_model, network_100000.pth) on their 9 test movies
with their own code, save the raw class probabilities, then score with their instance metric
(IoMin >= 0.5) in both event-separation modes."""
import logging, os, sys, time, json
import numpy as np
import torch
REPO = os.environ.get("DOTTI_REPO", os.path.expanduser("~/ext/sparks_project"))  # clone of github.com/dottipr/sparks_project
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "out", "beyond_afm", "sparks_real", "dotti")
sys.path.insert(0, REPO)
import types
sys.modules.setdefault("wandb", types.ModuleType("wandb"))
_tv, _tvt = types.ModuleType("torchvision"), types.ModuleType("torchvision.transforms")
_tvt.GaussianBlur = None  # only used for the blur_frames training option
_tv.transforms = _tvt
sys.modules.setdefault("torchvision", _tv)
sys.modules.setdefault("torchvision.transforms", _tvt)
_vp, _vpc = types.ModuleType("vispy"), types.ModuleType("vispy.color")  # only used for coloured videos
_vp.color = _vpc
_vpc.Colormap = object
sys.modules.setdefault("vispy", _vp)
sys.modules.setdefault("vispy.color", _vpc)
os.chdir(REPO)
os.makedirs(OUT, exist_ok=True)
from config import TrainingConfig, config
from torch.utils.data import DataLoader
from utils.training_inference_tools import do_inference
from utils.training_script_utils import get_sample_ids, init_dataset, init_model
torch.set_num_threads(int(os.environ.get("THREADS", "4")))
logging.basicConfig(level=logging.INFO)
params = TrainingConfig(training_config_file=os.path.join("config_files", "config_final_model.ini"))
params.set_device(device="cpu")
ids = sys.argv[1:] or get_sample_ids(train_data=False, dataset_size="full", custom_ids=[])
net = init_model(params=params)
sd = torch.load("models/saved_models/final_model/network_100000.pth", map_location="cpu")
try:
    net.load_state_dict(sd)
except RuntimeError:
    net.load_state_dict({k.replace("module.", "", 1): v for k, v in sd.items()})
net.eval()
print("params", sum(p.numel() for p in net.parameters()), flush=True)
for sid in ids:
    if os.path.exists(f"{OUT}/{sid}_raw.npz"):
        continue
    t = time.time()
    ds = init_dataset(params=params, sample_ids=[sid], apply_data_augmentation=False, print_dataset_info=False, load_instances=True)
    dl = DataLoader(ds, batch_size=params.inference_batch_size, shuffle=False, num_workers=0)
    with torch.no_grad():
        raw = do_inference(network=net, params=params, dataloader=dl, device=params.device, compute_loss=False, inference_types=[params.inference])
    raw = list(raw.values())[0][params.inference]
    p = np.asarray(raw).astype(np.float16)  # do_inference(compute_loss=False) returns probabilities, (4, T, 64, 512)
    np.savez_compressed(f"{OUT}/{sid}_raw.npz", p=p)
    print(sid, p.shape, f"{time.time() - t:.0f} s", flush=True)
