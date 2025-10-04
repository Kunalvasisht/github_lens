import torch
import os

print("torch version:", getattr(torch, "__version__", None))
print("USE_GPU env:", os.getenv("USE_GPU"))
print("OLLAMA_CLI env:", os.getenv("OLLAMA_CLI"))
print("OLLAMA_NUM_PARALLEL env:", os.getenv("OLLAMA_NUM_PARALLEL"))

cuda = torch.cuda.is_available()
print("cuda available:", cuda)
print("cuda device count:", torch.cuda.device_count())

if cuda and torch.cuda.device_count() > 0:
    print("device name:", torch.cuda.get_device_name(0))
    print("current device:", torch.cuda.current_device())
    if hasattr(torch.cuda, "memory_reserved"):
        print("memory reserved:", torch.cuda.memory_reserved(0))
        print("memory allocated:", torch.cuda.memory_allocated(0))
