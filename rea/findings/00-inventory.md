# 00 - Inventory

Status: in progress. Observation only.

## Artifact

| Field | Value |
|-------|-------|
| Release | v4.1.3 (published 2026-10-15) |
| File | `X-AnyLabeling-v4.1.3-Linux-CUDA12` |
| Size | 700,880,920 bytes |
| SHA-256 | `0f3b5672b21d90d83c0308d697285d56a63297f9f5b57080a276e44321e9f789` |
| Hash check | matches published `SHA256SUMS.txt` |
| Type | ELF 64-bit x86-64, dynamically linked, stripped |
| Stored on | analysis server (`~/r3a/artifacts/v4.1.3/`), not in git |

Chosen because the 4090 server can run it and it is a single file. Windows/macOS/CPU/CUDA11/CUDA13 builds not fetched.

## Valid boundary facts
- Artifact identity above (version, size, hash, ELF type) - from the release page and `file`.
- Release notes (public) were read; they hint at features, not mechanics.


## Next (boundary only)
1. Run the build in an isolated container (no unpacking).
2. Trace filesystem, network, syscalls from outside; hook the ONNX Runtime boundary for model I/O.
3. Probe with inputs and read exports.
