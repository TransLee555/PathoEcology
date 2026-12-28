"""Load the checked English writing adapter separately from the planner."""
import hashlib
from pathlib import Path

REVISION = 'cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8'
DIGESTS = {
    'adapter_config.json': '1922a5316979de873dbf1fbb5fde20169773e06ecc7d28b2b8ea4038e21e582a',
    'adapter_model.safetensors': '730909009e2e91b9f2c09aaa4fd58bcc745ae4512f44e9f788b280780ca64ac0',
}


def verify_adapter(folder, revision):
    if revision != REVISION:
        raise ValueError('The language adapter requires the catalogued Qwen revision.')
    folder = Path(folder)
    for name, digest in DIGESTS.items():
        path = folder / name
        if not path.is_file() or path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Check or reinstall the answer model resource {name}.')
    return folder


def attach_adapter(base, folder, revision):
    from peft import PeftModel
    from safetensors import safe_open
    import torch

    folder = verify_adapter(folder, revision)
    writer = PeftModel.from_pretrained(base, str(folder), local_files_only=True, is_trainable=False)
    # A missing or ignored projection must not quietly produce base-model answers.
    params = {k.replace('.default.', '.'): v for k, v in writer.named_parameters()
              if '.lora_A.' in k or '.lora_B.' in k}
    with safe_open(str(folder / 'adapter_model.safetensors'), framework='pt', device='cpu') as weights:
        if len(params) != 168 or set(params) != set(weights.keys()):
            raise RuntimeError('Incompatible Qwen adapter projections.')
        for name, param in params.items():
            if not torch.equal(param.detach().cpu(), weights.get_tensor(name).to(param.dtype)):
                raise RuntimeError('The loaded adapter differs from the release.')
    return writer.eval()
