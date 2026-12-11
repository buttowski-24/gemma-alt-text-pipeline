# Gemma Alt-Text Pipeline

[![CI](https://github.com/buttowski-24/gemma-alt-text-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/buttowski-24/REPO/actions/workflows/ci.yml)

Generates alt-text and search keywords for images using the Gemma 3 multimodal model, running locally through Ollama. Results are saved as JSON.

## Usage

Requires [Ollama](https://ollama.com) with the `gemma3` model installed.

    python alt_text_pipeline.py image_list.txt output.json

`image_list.txt` has one image path per line (.png, .jpg, .jpeg, .webp). Files with names like `logo` or `icon` are skipped, and missing or unsupported files are reported as errors instead of being sent to the model.

## Output

    [{"image_path": "figure1.png",
      "alt_text": "A red bicycle against a brick wall.",
      "keywords": ["bicycle", "red", "wall"],
      "status": "ok"}]

## Tests

    pip install pytest
    pytest

The tests cover skip rules, parsing of the model's reply (including code fences and extra text), and error handling. The model call is replaced by a stand-in in tests, so they run without Ollama.
