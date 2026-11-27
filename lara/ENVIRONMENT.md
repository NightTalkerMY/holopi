# Frozen execution environment

The retained ranking-evidence manifest records the authoritative execution
environment:

- Python 3.10.11 on Windows 10
- NVIDIA GeForce RTX 4080 SUPER
- PyTorch 2.4.1 with CUDA 12.1 and cuDNN 90100
- NumPy 1.26.4
- SciPy 1.14.1
- sentence-transformers 5.2.2
- transformers 5.0.0
- rank-bm25 0.2.2
- cross-encoder revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`

Install the CUDA 12.1 PyTorch build appropriate for the target platform, then
install `code/requirements.txt`. The scoring and batching configurations pin
the exact Hugging Face model revision rather than resolving a moving branch.
