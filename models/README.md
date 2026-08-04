# Local models (offline / on-prem)

Large model weights live here. They are **not** committed to git (see `.gitignore`)
and are **never downloaded at runtime** — the pipeline runs offline (G-2), so models
must be provisioned by hand into these folders.

## TrOCR handwriting model

Put the `microsoft/trocr-base-handwritten` snapshot in:

```
models/trocr-base-handwritten/
```

That folder must contain (downloaded on an internet-connected machine, then copied
here):

```
models/trocr-base-handwritten/
├── config.json
├── generation_config.json
├── preprocessor_config.json
├── tokenizer_config.json
├── vocab.json  /  merges.txt  /  tokenizer.json   (tokenizer files)
└── model.safetensors   (or pytorch_model.bin)     ← the ~1.3 GB weights
```

### How to download it (on a machine WITH internet + install rights)

```bash
pip install transformers torch          # or: pip install -r requirements-handwriting.txt
python -c "from transformers import TrOCRProcessor, VisionEncoderDecoderModel; \
  TrOCRProcessor.from_pretrained('microsoft/trocr-base-handwritten').save_pretrained('trocr-base-handwritten'); \
  VisionEncoderDecoderModel.from_pretrained('microsoft/trocr-base-handwritten').save_pretrained('trocr-base-handwritten')"
```

Then copy the whole `trocr-base-handwritten/` folder into this `models/` directory.

### How to turn it on

In `config/settings.yaml` under `extract:`:

```yaml
extract:
  handwriting_ocr_engine: trocr
  trocr_weights_path: models/trocr-base-handwritten   # or an absolute path
```

If `transformers`/`torch` are not installed, or this folder is empty, TrOCR reports
itself unavailable and handwritten pages fall back to Tesseract automatically — the
pipeline never crashes on a missing model.
