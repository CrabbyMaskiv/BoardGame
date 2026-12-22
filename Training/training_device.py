"""Select a PyTorch device before creating optimizers or CUDA contexts."""
import os
import torch


def select_device(request="auto"):
    if request not in ("auto", "cpu", "cuda"):
        raise ValueError(f"Unknown device: {request}")
    if request == "cpu":
        return torch.device("cpu")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if request == "cuda":
        raise RuntimeError("CUDA unavailable. Choose a GPU runtime with CUDA-enabled PyTorch or use --device cpu.")
    return torch.device("cpu")
