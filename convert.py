"""omniASR-CTC-300M -> Core ML, 8 bit.

pip install torch==2.7.0 transformers==4.51.3 "numpy<2.3" coremltools sentencepiece
python convert.py omniASR-CTC-300M.pt omniASR_tokenizer.model out/
xcrun coremlcompiler compile out/Letters.mlpackage out/
"""
import json, sys
import coremltools as ct
import coremltools.optimize.coreml as cto
import numpy as np
import sentencepiece
import torch
from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

checkpoint, tokenizer, out = sys.argv[1:4]
SAMPLES = 24 * 16000

# The encoder is a wav2vec 2.0 large with layer norm: only the names differ.
PREFIXES = [
    ("encoder_frontend.feature_extractor.layers.", "wav2vec2.feature_extractor.conv_layers."),
    ("encoder_frontend.post_extract_layer_norm", "wav2vec2.feature_projection.layer_norm"),
    ("encoder_frontend.model_dim_proj", "wav2vec2.feature_projection.projection"),
    ("encoder_frontend.pos_encoder.conv.weight_g", "wav2vec2.encoder.pos_conv_embed.conv.parametrizations.weight.original0"),
    ("encoder_frontend.pos_encoder.conv.weight_v", "wav2vec2.encoder.pos_conv_embed.conv.parametrizations.weight.original1"),
    ("encoder_frontend.pos_encoder.conv", "wav2vec2.encoder.pos_conv_embed.conv"),
    ("encoder.layer_norm", "wav2vec2.encoder.layer_norm"),
    ("encoder.layers.", "wav2vec2.encoder.layers."),
    ("final_proj", "lm_head"),
]
PARTS = [
    ("self_attn_layer_norm", "layer_norm"), ("self_attn.output_proj", "attention.out_proj"), ("self_attn.", "attention."),
    ("ffn_layer_norm", "final_layer_norm"), ("ffn.inner_proj", "feed_forward.intermediate_dense"), ("ffn.output_proj", "feed_forward.output_dense"),
]


def rename(key):
    old, new = next(p for p in PREFIXES if key.startswith(p[0]))
    key = new + key[len(old):]
    if ".encoder.layers." in key:
        for old, new in PARTS:
            if old in key:
                return key.replace(old, new)
    return key


state = {rename(k): v.float() for k, v in torch.load(checkpoint, map_location="cpu", weights_only=True)["model"].items()}
config = Wav2Vec2Config(
    vocab_size=state["lm_head.weight"].shape[0], hidden_size=1024, num_hidden_layers=24, num_attention_heads=16, intermediate_size=4096,
    feat_extract_norm="layer", do_stable_layer_norm=True, conv_bias=True, attn_implementation="eager",
)
model = Wav2Vec2ForCTC(config)
print(model.load_state_dict(state, strict=False))
model.eval()
torch.nn.utils.parametrize.remove_parametrizations(model.wav2vec2.encoder.pos_conv_embed.conv, "weight")


class Letters(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = model

    def forward(self, audio):
        return torch.log_softmax(self.model(audio, return_dict=False)[0], -1)


with torch.no_grad():
    traced = torch.jit.trace(Letters().eval(), torch.randn(1, SAMPLES), check_trace=False)
converted = ct.convert(
    traced, inputs=[ct.TensorType(name="audio", shape=(1, SAMPLES), dtype=np.float32)], outputs=[ct.TensorType(name="letters", dtype=np.float32)],
    minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16, skip_model_load=True,
)
quantizer = cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel")
converted = cto.linear_quantize_weights(converted, cto.OptimizationConfig(global_config=quantizer))
converted.save(f"{out}/Letters.mlpackage")

pieces = sentencepiece.SentencePieceProcessor(model_file=tokenizer)
letters = {pieces.id_to_piece(i): i for i in range(pieces.get_piece_size())}
json.dump({k: i for k, i in letters.items() if len(k) == 1}, open(f"{out}/letters.json", "w"), ensure_ascii=False)
