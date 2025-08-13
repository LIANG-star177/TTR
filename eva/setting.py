import torch
EMBEDDING_DEVICE = "cuda:5" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
USE_MY = False