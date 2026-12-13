# Provider support matrix

| Provider | Mode | CPU | GPU | Automated submit | Status poll | Artifact collect | Cost model |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Local | local | yes | if present | n/a (`--confirm-local`) | local | local | free |
| Kaggle | submit (official CLI) | yes | yes | yes | yes | yes (`kaggle kernels output`) | free tier |
| Colab | manual notebook | yes | yes | no | manual | manual download | free tier |
| Hugging Face ZeroGPU | manual Space | no | yes | no | no | manual | free tier |
| GitHub Actions | submit (`gh`) | yes | no (hosted CPU) | yes | yes | via Actions artifacts | free tier (public) |
| Lightning AI | manual handoff | yes | yes | no | no | manual | unknown |
| Paperspace | manual handoff | yes | yes | no | no | manual | unknown |

## Planning outcomes

- `eligible`: adapter capabilities satisfy the manifest (local still requires confirmation).
- `conditional`: provider may accept it, but live capacity/quota is account-controlled.
- `manual`: user must act in the provider UI.
- `incompatible`: requirements cannot be expressed by the adapter.

## Important limits

- Kaggle accelerator choice and quota are account/provider controlled; the planner never promises a specific GPU.
- Kaggle CPU/RAM fields are planning metadata, not reservations.
- GitHub-hosted runners do not provide GPUs.
- Free Colab prohibits SSH/remote-control and distributed workers; use the notebook workflow only.
- Lightning/Paperspace costs are treated as `UNKNOWN`, so paid/unknown paths are rejected by the default policy.
- GitHub Actions free minutes depend on repository visibility and account allowances.

See [`PROVIDERS.md`](PROVIDERS.md) for integration details, credentials, and limitations.
