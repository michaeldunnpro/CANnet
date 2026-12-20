"""Import Dotti et al.'s sparks_project code with stubs for its plotting-only dependencies."""
import os, sys, types
REPO = os.environ.get("DOTTI_REPO", os.path.expanduser("~/ext/sparks_project"))  # clone of github.com/dottipr/sparks_project
sys.path.insert(0, REPO)
sys.modules.setdefault("wandb", types.ModuleType("wandb"))
_tv, _tvt = types.ModuleType("torchvision"), types.ModuleType("torchvision.transforms")
_tvt.GaussianBlur = None
_tv.transforms = _tvt
sys.modules.setdefault("torchvision", _tv)
sys.modules.setdefault("torchvision.transforms", _tvt)
_vp, _vpc = types.ModuleType("vispy"), types.ModuleType("vispy.color")
_vpc.Colormap = object
_vp.color = _vpc
sys.modules.setdefault("vispy", _vp)
sys.modules.setdefault("vispy.color", _vpc)
import numpy as np
_cwd = os.getcwd()
os.chdir(REPO)
from config import TrainingConfig, config  # noqa: E402
from data.data_processing_tools import masks_to_instances_dict, process_raw_predictions  # noqa: E402
from evaluation.metrics_tools import get_matches_summary, get_metrics_from_summary, get_score_matrix  # noqa: E402
from utils.training_script_utils import init_dataset  # noqa: E402
PARAMS = TrainingConfig(training_config_file=os.path.join("config_files", "config_final_model.ini"))
os.chdir(_cwd)
TEST_IDS = ["05", "10", "15", "20", "25", "32", "34", "40", "45"]
DATA = os.path.join(REPO, "data", "sparks_dataset")


def load_movie(sid):
    """The test movie as their dataset class prepares it (x normalised), labels, instances."""
    ds = init_dataset(params=PARAMS, sample_ids=[sid], apply_data_augmentation=False, print_dataset_info=False,
                      load_instances=True)
    x = ds.get_movies()
    y = ds.get_labels()
    inst = ds.get_instances()
    pick = lambda d: d[0] if isinstance(d, (list, tuple)) else list(d.values())[0]  # noqa: E731
    return pick(x), pick(y), pick(inst)


# Newer SciPy refuses boolean arrays in find_objects (their code passes masks): same result as ints.
import data.data_processing_tools as _dpt  # noqa: E402
from scipy import ndimage as _ndi  # noqa: E402
_dpt.find_objects = lambda a, max_label=0: _ndi.find_objects(a.astype(np.int32) if a.dtype == bool else a, max_label)
import numpy as np  # noqa: E402,F811

# Newer SciPy returns sparse *arrays* without getnnz(): same IoMin computation on csr_matrix.
import evaluation.metrics_tools as _mt  # noqa: E402
from scipy import sparse as _sp  # noqa: E402


def _iomin_one_hot(y_vector, preds_array):
    yv, pa = _sp.csr_matrix(y_vector), _sp.csr_matrix(preds_array)
    pa.eliminate_zeros()
    yv.eliminate_zeros()
    assert yv.nnz != 0, "y_vector is empty"
    inter = _sp.csr_matrix(pa.multiply(yv))
    inter.eliminate_zeros()
    if inter.nnz == 0:
        return np.zeros(pa.shape[0])
    ia = np.diff(inter.indptr).astype(float)
    den = np.minimum(np.diff(pa.indptr), yv.nnz).astype(float)
    return np.divide(ia, den, out=np.zeros_like(den, dtype=np.float16), where=(den > 0))


_mt.compute_iomin_one_hot = _iomin_one_hot
