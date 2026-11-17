# Saving and the Hub

Every model can save and load itself:

```python
from signalkit.models import AutoModel, create

model = create("patch_tst", in_channels=3, num_classes=4, seq_length=256, d_model=32,
               n_heads=4, n_layers=2)
model.save_pretrained("./my-model")          # config.json + model.safetensors + README.md
same = AutoModel.from_pretrained("./my-model")
print(type(same).__name__)

bigger_dropout = AutoModel.from_pretrained("./my-model", dropout=0.3)   # override config fields
```

Weights are saved as `model.safetensors`. If the `safetensors` package is
missing, they fall back to `pytorch_model.bin`. A model card with the config,
tags and paper link is written alongside.

## Hugging Face Hub

With the `hub` extra installed (`pip install "signalkit[hub]"`):

```py
model.push_to_hub("your-name/patchtst-har", private=True)
model = AutoModel.from_pretrained("your-name/patchtst-har", revision="main")

trainer.push_to_hub("your-name/patchtst-har")   # adds eval metrics and the preprocessor to the card
pipe = signalkit.pipeline("your-name/patchtst-har")
```

Authentication follows `huggingface_hub`: run `huggingface-cli login`, set
`HF_TOKEN`, or pass `token=`.
