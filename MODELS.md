# Models and resources

## Included in the Linux download

The installer verifies and extracts the resource archive. The paths below are relative to `~/.local/share/pathoecology-1.1/applications/1.1.1/`.

| Resource | Installed path |
|---|---|
| Joint spatial and whole-slide predictor, epoch 78 | `assets/models/best_joint.pt` |
| Tissue representation checkpoint | `assets/formal_core/training/best.pt` |
| Frozen eight-program projection | `assets/models/PCEP_B_ONLY_DMAX_MODEL.pkl` |
| Spatial feature definitions | `runtime/configs/locked_SEC330_feature_manifest.csv` |
| Endpoint models and contribution rankings | `runtime/configs/endpoint_models.json` |

The image predictor takes 1,536-dimensional Prov-GigaPath embeddings. Its 728 outputs have separate training coverage for whole-slide activity (696 pathways) and spatial activity (708 pathways). The eight PCEPs use contributions from the 696 supported whole-slide pathways across three tissue compartments. The SEC panel summarizes spatial organization using 330 descriptors.

The [resource manifest](resource_manifest.json) records file sizes and SHA-256 digests. The predictor retains its original checkpoint format identifier. To check the pathway order in a saved prediction, use the installed analysis environment from the extracted release folder.

```bash
root="$HOME/.local/share/pathoecology-1.1"
"$root/environments/1.1.1/analysis/bin/python" check_term_order.py /path/to/prediction.npz
```

## Upstream models

The installer obtains each model under your own provider access. See [UPSTREAM_MODELS.json](UPSTREAM_MODELS.json) for exact revisions and checksums.

| Provider | Use | Access |
|---|---|---|
| [Prov-GigaPath](https://huggingface.co/prov-gigapath/prov-gigapath) | Patch encoding | Request access from the provider |
| [CONCH](https://huggingface.co/MahmoodLab/CONCH) | Tissue characterization | Request access from the provider |
| [Qwen2.5-14B-Instruct](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct) | Local query planning and answer generation | Download under the provider's terms |

## Optional language model adapter

[PathoEcology-1.1.1-LoRA.zip](https://github.com/TransLee555/PathoEcology/releases/download/v1.1.1/PathoEcology-1.1.1-LoRA.zip) contains the final low-rank adapter after continual pretraining, supervised fine-tuning and group relative policy optimization. It targets the last 12 transformer layers of Qwen2.5-14B-Instruct with rank 16 and alpha 32.

The workbench uses the verified upstream Qwen model by default. The adapter is a separate research artifact. It is not loaded by the standard installer. Do not merge it into the verified installation. Loading an adapter changes the model and can change the answers.

To inspect the adapter in a separate environment, extract the ZIP and use a compatible installation of PyTorch, Transformers and PEFT. The adapter was saved with PEFT 0.21.3. Set `base_path` to a local copy of Qwen2.5-14B-Instruct at the revision in the model catalog.

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base_path = "/path/to/Qwen2.5-14B-Instruct"
base = AutoModelForCausalLM.from_pretrained(
    base_path, local_files_only=True, torch_dtype="auto"
)
model = PeftModel.from_pretrained(
    base, "./PathoEcology-1.1.1-LoRA", is_trainable=False
)
model.eval()
```

Use the base model's tokenizer and chat template. The adapter contains no base model weights, training examples or patient records.
