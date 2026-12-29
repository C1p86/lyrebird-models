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

## License

Apache 2.0, like the original model. See [LICENSE](LICENSE). This project is not affiliated with Meta.
