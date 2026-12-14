# Security Policy

## Local-Only Execution & Privacy

PixelRestore runs 100% locally. It contains:
- No telemetry or analytics beacons.
- No automatic external uploads of user images, weights, or datasets.

## Safe Model Serialization

PixelRestore uses `safetensors` plus verified JSON metadata and SHA-256 checksums for model weights.
Untrusted Python `pickle`-based checkpoints (`.pt` / `.pth`) are **not** loaded automatically by `load_model()` or the CLI restoration commands.

## Input & Output Safeguards

- Image decompression limits (`PIL.Image.MAX_IMAGE_PIXELS` enforced and configurable) guard against decompression bombs.
- Configurable maximum input and output dimensions prevent uncontrolled RAM/VRAM allocation.
- Output paths are validated to avoid silent overwriting of original source images unless explicitly permitted.

## Known Restoration Caveats

Neural restoration models predict plausible high-frequency details from learned priors and may hallucinate textures or introduce artifacts. Restored outputs must not be treated as forensic proof or guaranteed ground-truth detail recovery.

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories on `waybe123/PixelRestore`.
