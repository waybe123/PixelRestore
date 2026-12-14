# Contributing to PixelRestore

Thank you for your interest in PixelRestore!

## Development Setup

```bash
git clone https://github.com/waybe123/PixelRestore.git
cd PixelRestore
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
```

## Code Quality Checks

Run linter and tests before opening a pull request:

```bash
ruff check src tests
pytest --cov=pixelrestore --cov-report=term-missing
```

## Guidelines

- Write all code, docstrings, and documentation in English.
- Include type hints for all public APIs.
- Keep dataset splitting leakage-free (split by source image ID, never by derived patches).
- Never commit credentials, user data, or large raw datasets.
- Do not fabricate benchmark or training results.
