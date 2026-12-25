# Contributing to Iris Agent

Thank you for your interest in contributing to Iris Agent!

## Development Setup

```bash
git clone https://github.com/Shrisal/Iris-Agent.git
cd Iris-Agent
pip install -e ".[dev,tui]"
python -m pytest -q
```

## Guidelines

- Keep changes minimal, focused, and well-tested.
- Add or update unit tests under `tests/` for new behavior.
- Never commit API keys, `.env` files, or local runtime caches.
- Run `python -m pytest -q` and ensure all tests pass before opening a pull request.
