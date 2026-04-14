
import torch, sys
print("CUDA available:", torch.cuda.is_available(), "CUDA:", torch.version.cuda)
if torch.cuda.is_available(): print("GPU:", torch.cuda.get_device_name(0))
try:
    import bitsandbytes as bnb
    print("bitsandbytes OK:", bnb.__version__)
except Exception as e:
    print("bnb import error:", e); sys.exit(1)
print("OK")