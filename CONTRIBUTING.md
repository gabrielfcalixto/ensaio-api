# Contributing to Ensaio

Thanks for your interest in Ensaio. Issues and pull requests are welcome, in English or Portuguese.

Ensaio has two repositories:

- [ensaio-api](https://github.com/gabrielfcalixto/ensaio-api): Python backend (FastAPI, Demucs, BS-RoFormer, librosa)
- [ensaio-app](https://github.com/gabrielfcalixto/ensaio-app): Flutter app (mobile and desktop)

## Reporting bugs

Open an issue with:

- what you did, what you expected and what happened
- platform and version (OS, device, Python or Flutter version)
- for separation or analysis problems, the mode used (`balanced`, `hifi`, `demucs`) and, if
  possible, a short description of the song (genre, instruments)

Please do not upload copyrighted songs to issues.

## Development setup

You do not need a GPU or model downloads to work on most of the code. Run the backend with
`SEPARATOR=fake`, which copies the original audio to every stem:

```bash
pip install -r requirements-dev.txt
SEPARATOR=fake uvicorn app.main:app --reload --host 0.0.0.0
```

See the README of each repository for full setup instructions.

## Pull requests

1. Fork the repository and create a branch from `main`.
2. Keep each pull request focused on one change.
3. Add or update tests when you change behavior.
4. Make sure the checks pass:
   - backend: `SEPARATOR=fake DATA_DIR=/tmp/ensaio-test python -m pytest -q -s tests`
   - app: `flutter analyze` and `flutter test`
5. Describe what changed and why in the pull request.

## License

By contributing, you agree that your contributions are licensed under the MIT License.
