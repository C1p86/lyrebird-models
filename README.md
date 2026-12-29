# lyrebird-models

Models downloaded by the Lyrebird karaoke app.

## Lyrics alignment

A Core ML conversion of [omniASR-CTC-300M](https://huggingface.co/facebook/omniASR-CTC-300M) by Meta (Omnilingual ASR), used to find when each letter of known lyrics is sung.

Changes from the original: converted to Core ML with a fixed 24 second input (16 kHz mono, zero mean and unit variance), log-softmax output, weights quantised to 8 bits per channel. Needs iOS 18 or later.

The files are attached to the [releases](../../releases). They are the parts of a compiled `Letters.mlmodelc`:

| Asset | Path |
|---|---|
| `weight.bin` | `Letters.mlmodelc/weights/weight.bin` |
| `model.mil` | `Letters.mlmodelc/model.mil` |
| `metadata.json` | `Letters.mlmodelc/metadata.json` |
| `coremldata.bin` | `Letters.mlmodelc/coremldata.bin` |
| `analytics-coremldata.bin` | `Letters.mlmodelc/analytics/coremldata.bin` |
| `letters.json` | `letters.json`, from character to output index (0 is the CTC blank) |

`SHA256SUMS` lists the checksums. `convert.py` is the conversion script.

## License and attribution

The lyrics alignment model is a derivative work of **Omnilingual ASR** (`omniASR-CTC-300M`):

- Copyright 2025 (c) Meta Platforms, Inc. and affiliates.
- Licensed under the Apache License, Version 2.0. The full text is in [LICENSE](LICENSE) and the original notice in [COPYRIGHT](COPYRIGHT); both are attached to every release. It is also available at <http://www.apache.org/licenses/LICENSE-2.0>.
- Original model: <https://huggingface.co/facebook/omniASR-CTC-300M>. Source code: <https://github.com/facebookresearch/omnilingual-asr>. The original project does not include a NOTICE file.

**The files have been modified.** Changes made for Lyrebird:

- weights renamed to the Hugging Face Transformers wav2vec 2.0 layout, and converted from PyTorch to Core ML;
- input fixed at 24 seconds, and a log-softmax added to the output;
- weights quantised from 32 bit floating point to 8 bit integers;
- `letters.json` extracted from the original tokenizer, keeping only the single characters.

The converted model and the files in this repository are distributed under the same Apache License 2.0, on an "AS IS" basis, without warranties or conditions of any kind.

This project is not affiliated with, sponsored or endorsed by Meta. Names and trademarks belong to their owners and are used only to describe where the model comes from.

### Citation

```bibtex
@misc{omnilingualasr2025,
  title  = {Omnilingual ASR: Open-Source Multilingual Speech Recognition for 1600+ Languages},
  author = {{Omnilingual ASR Team} and Keren, Gil and Kozhevnikov, Artyom and Meng, Yen and others},
  year   = {2025},
  eprint = {2511.09690},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/2511.09690}
}
```
