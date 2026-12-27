import os
import random
import tempfile
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from torch.utils.model_zoo import load_url
from ast import literal_eval

try:
    import folder_paths
except ImportError:
    folder_paths = None


HF_MODEL_NAME = "lllyasviel/Annotators"
DWPOSE_MODEL_NAME = "yzd-v/DWPose"
BDS_MODEL_NAME = "bdsqlsz/qinglong_controlnet-lllite"
DENSEPOSE_MODEL_NAME = "LayerNorm/DensePose-TorchScript-with-hint-image"
MESH_GRAPHORMER_MODEL_NAME = "hr16/ControlNet-HandRefiner-pruned"
SAM_MODEL_NAME = "dhkim2810/MobileSAM"
UNIMATCH_MODEL_NAME = "hr16/Unimatch"
DEPTH_ANYTHING_MODEL_NAME = "LiheYoung/Depth-Anything" #HF Space
DIFFUSION_EDGE_MODEL_NAME = "hr16/Diffusion-Edge"
METRIC3D_MODEL_NAME = "JUGGHM/Metric3D"

DEPTH_ANYTHING_V2_MODEL_NAME_DICT = {
    "depth_anything_v2_vits.pth": "depth-anything/Depth-Anything-V2-Small",
    "depth_anything_v2_vitb.pth": "depth-anything/Depth-Anything-V2-Base",
    "depth_anything_v2_vitl.pth": "depth-anything/Depth-Anything-V2-Large",
    "depth_anything_v2_vitg.pth": "depth-anything/Depth-Anything-V2-Giant",
    "depth_anything_v2_metric_vkitti_vitl.pth": "depth-anything/Depth-Anything-V2-Metric-VKITTI-Large",
    "depth_anything_v2_metric_hypersim_vitl.pth": "depth-anything/Depth-Anything-V2-Metric-Hypersim-Large"
}

temp_dir = tempfile.gettempdir()
annotator_ckpts_path = os.path.join(Path(__file__).parents[2], 'ckpts')
USE_SYMLINKS = False

try:
    annotator_ckpts_path = os.environ['AUX_ANNOTATOR_CKPTS_PATH']
except:
    warnings.warn("Custom pressesor model path not set successfully.")
    pass

try:
    USE_SYMLINKS = literal_eval(os.environ['AUX_USE_SYMLINKS'])
except:
    warnings.warn("USE_SYMLINKS not set successfully. Using default value: False to download models.")
    pass

try:
    temp_dir = os.environ['AUX_TEMP_DIR']
    if len(temp_dir) >= 60:
        warnings.warn(f"custom temp dir is too long. Using default")
        temp_dir = tempfile.gettempdir()
except:
    warnings.warn(f"custom temp dir not set successfully")
    pass

here = Path(__file__).parent.resolve()

def HWC3(x):
    assert x.dtype == np.uint8
    if x.ndim == 2:
        x = x[:, :, None]
    assert x.ndim == 3
    H, W, C = x.shape
    assert C == 1 or C == 3 or C == 4
    if C == 3:
        return x
    if C == 1:
        return np.concatenate([x, x, x], axis=2)
    if C == 4:
        color = x[:, :, 0:3].astype(np.float32)
        alpha = x[:, :, 3:4].astype(np.float32) / 255.0
        y = color * alpha + 255.0 * (1.0 - alpha)
        y = y.clip(0, 255).astype(np.uint8)
        return y


def make_noise_disk(H, W, C, F, rng=None):
    if rng:
        noise = rng.uniform(low=0, high=1, size=((H // F) + 2, (W // F) + 2, C))
    else:
        noise = np.random.uniform(low=0, high=1, size=((H // F) + 2, (W // F) + 2, C))
    noise = cv2.resize(noise, (W + 2 * F, H + 2 * F), interpolation=cv2.INTER_CUBIC)
    noise = noise[F: F + H, F: F + W]
    noise -= np.min(noise)
    noise /= np.max(noise)
    if C == 1:
        noise = noise[:, :, None]
    return noise


def nms(x, t, s):
    x = cv2.GaussianBlur(x.astype(np.float32), (0, 0), s)

    f1 = np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]], dtype=np.uint8)
    f2 = np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0]], dtype=np.uint8)
    f3 = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.uint8)
    f4 = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=np.uint8)

    y = np.zeros_like(x)

    for f in [f1, f2, f3, f4]:
        np.putmask(y, cv2.dilate(x, kernel=f) == x, x)

    z = np.zeros_like(y, dtype=np.uint8)
    z[y > t] = 255
    return z

def min_max_norm(x):
    x -= np.min(x)
    x /= np.maximum(np.max(x), 1e-5)
    return x


def safe_step(x, step=2):
    y = x.astype(np.float32) * float(step + 1)
    y = y.astype(np.int32).astype(np.float32) / float(step)
    return y


def img2mask(img, H, W, low=10, high=90):
    assert img.ndim == 3 or img.ndim == 2
    assert img.dtype == np.uint8

    if img.ndim == 3:
        y = img[:, :, random.randrange(0, img.shape[2])]
    else:
        y = img

    y = cv2.resize(y, (W, H), interpolation=cv2.INTER_CUBIC)

    if random.uniform(0, 1) < 0.5:
        y = 255 - y

    return y < np.percentile(y, random.randrange(low, high))

def safer_memory(x):
    # Fix many MAC/AMD problems
    return np.ascontiguousarray(x.copy()).copy()

UPSCALE_METHODS = ["INTER_NEAREST", "INTER_LINEAR", "INTER_AREA", "INTER_CUBIC", "INTER_LANCZOS4"]
def get_upscale_method(method_str):
    assert method_str in UPSCALE_METHODS, f"Method {method_str} not found in {UPSCALE_METHODS}"
    return getattr(cv2, method_str)

def pad64(x):
    return int(np.ceil(float(x) / 64.0) * 64 - x)

#https://github.com/Mikubill/sd-webui-controlnet/blob/main/scripts/processor.py#L17
#Added upscale_method, mode params
def resize_image_with_pad(input_image, resolution, upscale_method = "", skip_hwc3=False, mode='edge'):
    if skip_hwc3:
        img = input_image
    else:
        img = HWC3(input_image)
    H_raw, W_raw, _ = img.shape
    if resolution == 0:
        return img, lambda x: x
    k = float(resolution) / float(min(H_raw, W_raw))
    H_target = int(np.round(float(H_raw) * k))
    W_target = int(np.round(float(W_raw) * k))
    img = cv2.resize(img, (W_target, H_target), interpolation=get_upscale_method(upscale_method) if k > 1 else cv2.INTER_AREA)
    H_pad, W_pad = pad64(H_target), pad64(W_target)
    img_padded = np.pad(img, [[0, H_pad], [0, W_pad], [0, 0]], mode=mode)

    def remove_pad(x):
        return safer_memory(x[:H_target, :W_target, ...])

    return safer_memory(img_padded), remove_pad
    
def common_input_validate(input_image, output_type, **kwargs):
    if "img" in kwargs:
            warnings.warn("img is deprecated, please use `input_image=...` instead.", DeprecationWarning)
            input_image = kwargs.pop("img")
    
    if "return_pil" in kwargs:
            warnings.warn("return_pil is deprecated. Use output_type instead.", DeprecationWarning)
            output_type = "pil" if kwargs["return_pil"] else "np"
    
    if type(output_type) is bool:
        warnings.warn("Passing `True` or `False` to `output_type` is deprecated and will raise an error in future versions")
        if output_type:
            output_type = "pil"

    if input_image is None:
        raise ValueError("input_image must be defined.")

    if not isinstance(input_image, np.ndarray):
        input_image = np.array(input_image, dtype=np.uint8)
        output_type = output_type or "pil"
    else:
        output_type = output_type or "np"
    
    return (input_image, output_type)

def torch_gc():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def ade_palette():
    """ADE20K palette that maps each class to RGB values."""
    return [[120, 120, 120], [180, 120, 120], [6, 230, 230], [80, 50, 50],
            [4, 200, 3], [120, 120, 80], [140, 140, 140], [204, 5, 255],
            [230, 230, 230], [4, 250, 7], [224, 5, 255], [235, 255, 7],
            [150, 5, 61], [120, 120, 70], [8, 255, 51], [255, 6, 82],
            [143, 255, 140], [204, 255, 4], [255, 51, 7], [204, 70, 3],
            [0, 102, 200], [61, 230, 250], [255, 6, 51], [11, 102, 255],
            [255, 7, 71], [255, 9, 224], [9, 7, 230], [220, 220, 220],
            [255, 9, 92], [112, 9, 255], [8, 255, 214], [7, 255, 224],
            [255, 184, 6], [10, 255, 71], [255, 41, 10], [7, 255, 255],
            [224, 255, 8], [102, 8, 255], [255, 61, 6], [255, 194, 7],
            [255, 122, 8], [0, 255, 20], [255, 8, 41], [255, 5, 153],
            [6, 51, 255], [235, 12, 255], [160, 150, 20], [0, 163, 255],
            [140, 140, 140], [250, 10, 15], [20, 255, 0], [31, 255, 0],
            [255, 31, 0], [255, 224, 0], [153, 255, 0], [0, 0, 255],
            [255, 71, 0], [0, 235, 255], [0, 173, 255], [31, 0, 255],
            [11, 200, 200], [255, 82, 0], [0, 255, 245], [0, 61, 255],
            [0, 255, 112], [0, 255, 133], [255, 0, 0], [255, 163, 0],
            [255, 102, 0], [194, 255, 0], [0, 143, 255], [51, 255, 0],
            [0, 82, 255], [0, 255, 41], [0, 255, 173], [10, 0, 255],
            [173, 255, 0], [0, 255, 153], [255, 92, 0], [255, 0, 255],
            [255, 0, 245], [255, 0, 102], [255, 173, 0], [255, 0, 20],
            [255, 184, 184], [0, 31, 255], [0, 255, 61], [0, 71, 255],
            [255, 0, 204], [0, 255, 194], [0, 255, 82], [0, 10, 255],
            [0, 112, 255], [51, 0, 255], [0, 194, 255], [0, 122, 255],
            [0, 255, 163], [255, 153, 0], [0, 255, 10], [255, 112, 0],
            [143, 255, 0], [82, 0, 255], [163, 255, 0], [255, 235, 0],
            [8, 184, 170], [133, 0, 255], [0, 255, 92], [184, 0, 255],
            [255, 0, 31], [0, 184, 255], [0, 214, 255], [255, 0, 112],
            [92, 255, 0], [0, 224, 255], [112, 224, 255], [70, 184, 160],
            [163, 0, 255], [153, 0, 255], [71, 255, 0], [255, 0, 163],
            [255, 204, 0], [255, 0, 143], [0, 255, 235], [133, 255, 0],
            [255, 0, 235], [245, 0, 255], [255, 0, 122], [255, 245, 0],
            [10, 190, 212], [214, 255, 0], [0, 204, 255], [20, 0, 255],
            [255, 255, 0], [0, 153, 255], [0, 41, 255], [0, 255, 204],
            [41, 0, 255], [41, 255, 0], [173, 0, 255], [0, 245, 255],
            [71, 0, 255], [122, 0, 255], [0, 255, 184], [0, 92, 255],
            [184, 255, 0], [0, 133, 255], [255, 214, 0], [25, 194, 194],
            [102, 255, 0], [92, 0, 255]]

#https://stackoverflow.com/a/44873382
#Assume that the minimum version of Python ppl use is 3.9
def sha256sum(file_path):
    import hashlib
    h  = hashlib.sha256()
    b  = bytearray(128*1024)
    mv = memoryview(b)
    with open(file_path, 'rb', buffering=0) as f:
        while n := f.readinto(mv):
            h.update(mv[:n])
    return h.hexdigest()

def check_hash_from_torch_hub(file_path, filename):
    basename, _ = filename.split('.')
    _, ref_hash = basename.split('-')
    curr_hash = sha256sum(file_path)
    return curr_hash[:len(ref_hash)] == ref_hash

def _default_annotator_dir():
    if folder_paths is not None and "annotators" in folder_paths.folder_names_and_paths:
        paths = folder_paths.get_folder_paths("annotators")
        if paths:
            return paths[0]
    return annotator_ckpts_path


def _get_annotator_model_path(relative_path, ckpts_dir=None):
    if ckpts_dir is None:
        if folder_paths is not None and "annotators" in folder_paths.folder_names_and_paths:
            model_path = folder_paths.get_full_path("annotators", relative_path)
            if model_path is not None:
                return model_path
        ckpts_dir = _default_annotator_dir()
    return str(Path(ckpts_dir, relative_path))


def torch_load_weights(path, **kwargs):
    """Load trusted legacy checkpoints (non-zip pickle or pickled objects).

    Passes weights_only=False on PyTorch >= 1.13 (where the kwarg exists and
    defaults to True since 2.6). On older PyTorch versions the kwarg does not
    exist, so torch.load is called without it (their default is already False).
    """
    try:
        ver_parts = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2])
        supports_weights_only = ver_parts >= (1, 13)
    except ValueError:
        supports_weights_only = True
    if supports_weights_only:
        kwargs['weights_only'] = False
    return torch.load(path, **kwargs)


def torch_jit_script(fn):
    """``@torch.jit.script`` compatible decorator.

    Uses ``torch.jit.script`` when the public API still exists, and falls back
    to the plain Python function on PyTorch versions that removed it (e.g.
    torch 2.16, where ``torch.jit.script`` raises AttributeError); TorchScript
    compilation is an optimization only, so the eager function is equivalent.
    """
    script_fn = getattr(torch.jit, 'script', None)
    if script_fn is None:
        return fn
    return script_fn(fn)


def torch_jit_load(path, map_location=None, **kwargs):
    """``torch.jit.load`` compatible loader for legacy TorchScript files.

    Uses ``torch.jit.load`` when the public export still exists, and falls back
    to the internal ``torch.jit._serialization.load`` on PyTorch versions that
    removed the public export (e.g. torch 2.16); the internal loader still
    returns a RecursiveScriptModule for legacy TorchScript checkpoints.
    """
    load_fn = getattr(torch.jit, 'load', None)
    if load_fn is None:
        from torch.jit._serialization import load as load_fn
    if map_location is None:
        return load_fn(path, **kwargs)
    return load_fn(path, map_location=map_location, **kwargs)


def custom_torch_download(filename, ckpts_dir=None):
    """Download PyTorch models using PyTorch 2.7's built-in download mechanism."""
    model_url = "https://download.pytorch.org/models/" + filename
    
    # Use PyTorch's built-in model downloading with custom cache directory
    model_path = _get_annotator_model_path(os.path.join("torch", filename), ckpts_dir)
    local_dir = os.path.dirname(model_path)
    if not os.path.exists(local_dir):
        os.makedirs(local_dir, exist_ok=True)
    
    if not os.path.exists(model_path):
        print(f"Downloading {filename} from pytorch.org...")
        try:
            # Use PyTorch 2.7's load_url which handles caching, progress, and hash checking
            state_dict = load_url(model_url, model_dir=local_dir, file_name=filename, progress=True, check_hash=True)
            # The file is already saved by load_url, we just need the path
        except Exception as e:
            warnings.warn(f"Download failed with error: {e}")
            raise
    
    print(f"model_path is {model_path}")
    return model_path

def custom_hf_download(pretrained_model_or_path, filename, cache_dir=temp_dir, ckpts_dir=None, subfolder='', use_symlinks=USE_SYMLINKS, repo_type="model"):
    """Download a file of a Hugging Face repository into the annotator ckpts folder.

    Note: `use_symlinks` is kept in the signature for backwards compatibility but it
    has no effect anymore. huggingface_hub >= 1.0 removed the `local_dir_use_symlinks`
    argument and downloads a real file into `local_dir`, so nothing has to be cleaned
    up in `cache_dir` afterwards.
    """
    relative_path = os.path.join(pretrained_model_or_path, *subfolder.split('/'), filename)
    model_path = _get_annotator_model_path(relative_path, ckpts_dir)
    if os.path.exists(model_path):
        return model_path
    if ckpts_dir is None:
        ckpts_dir = _default_annotator_dir()
    local_dir = os.path.join(ckpts_dir, pretrained_model_or_path)

    if len(str(model_path)) >= 255:
        warnings.warn(f"Path {model_path} is too long, \n please change annotator_ckpts_path in config.yaml")

    if not os.path.exists(model_path):
        print(f"Failed to find {model_path}.\n Downloading from huggingface.co")
        print(f"cacher folder is {cache_dir}, you can change it by custom_tmp_path in config.yaml")
        if use_symlinks:
            warnings.warn(
                "USE_SYMLINKS is ignored: huggingface_hub >= 1.0 always downloads a real "
                "file into the ckpts folder and does not support symlinks anymore."
            )
        model_path = hf_hub_download(repo_id=pretrained_model_or_path,
            cache_dir=os.path.join(cache_dir, "ckpts", pretrained_model_or_path),
            local_dir=local_dir,
            subfolder=subfolder,
            filename=filename,
            etag_timeout=100,
            repo_type=repo_type
        )

    print(f"model_path is {model_path}")

    return model_path
