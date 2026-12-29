# Install PathoEcology 1.1.5

The installer creates a launcher and separate analysis and tiling environments in `~/.local/share/pathoecology-1.1`. Use an ordinary, dedicated Linux account. No root access is needed for the application.

## Before you begin

Run the following checks on a Linux x86-64 workstation.

```bash
uname -sm
python3.10 --version
python3.10 -m pip --version
nvidia-smi
df -h "$HOME"
```

The English answer adapter is included and enabled automatically. For an upgrade, use the new Linux package and its matching resources.

Use CPython 3.10 with venv, an NVIDIA driver compatible with CUDA 11.8 and a current browser. The bundled scan extension was built for the RTX A6000 generation. Test a small de-identified slide on your hardware before processing a cohort. The local language model is Qwen2.5-14B-Instruct. GPU memory requirements depend on available memory and context length.

Reserve at least 100 GB for the installation, with extra space for downloads, temporary files, slides and results. The upstream models alone occupy about 35 GB. Request access to CONCH and Prov-GigaPath using the links in [MODELS.md](MODELS.md). Use a personal Hugging Face read token with access to both models. Enter it at the hidden prompt on the connected machine. Do not put credentials in scripts or issue reports.

## Connected installation

Download **PathoEcology-1.1.5-Linux.zip** and **SHA256SUMS** from the [release](https://github.com/TransLee555/PathoEcology/releases/tag/v1.1.5). Run the commands in the folder containing those files. The first checksum applies to the downloaded ZIP and the second to its contents.

```bash
sha256sum --check --ignore-missing SHA256SUMS
unzip PathoEcology-1.1.5-Linux.zip
cd PathoEcology-1.1.5-Linux
bash setup.sh check
bash setup.sh install
bash setup.sh doctor
```

A successful installation shows `PASS` for release integrity and `true` for installed resources, provisioned upstream models, analysis and tiling. If any check fails, resolve it before opening a slide. You can repeat the installation to resume provisioning.

## Offline installation

**On the connected computer**, use a matching Linux x86-64 system with Python 3.10. Check and extract the release ZIP as above. From the extracted folder, run the following command with an empty destination on approved storage.

```bash
bash setup.sh stage /mnt/approved-media/pathoecology
```

Transfer the verified ZIP, its checksum file and the complete staged directory within your authorized installation scope. The staged directory contains provider-controlled weights. Keep it private.

**On the isolated workstation**, check and extract the same ZIP. From its extracted folder, run the following commands. Change the media path if the mount point differs.

```bash
bash setup.sh check
bash setup.sh install /mnt/approved-media/pathoecology
bash setup.sh doctor
bash setup.sh start
```

## Start and stop

Open [the workbench](http://127.0.0.1:8808/en) in a browser on that computer. A running service responds at [the health endpoint](http://127.0.0.1:8808/api/health). Press Ctrl+C in the terminal to stop a foreground server. For desktop use with systemd, stop the foreground instance first, then run `bash setup.sh enable`. Use `bash setup.sh stop` to disable and stop that user service.

Keep the service bound to 127.0.0.1. Other processes on the same host may reach the service. Use a dedicated account and protect temporary files, browser downloads, logs and backups. For strict isolation, disconnect the network after provisioning. Session cleanup does not remove exported files or backups.

## Troubleshooting

| Symptom | What to check |
|---|---|
| Python 3.10 cannot be found | Run `PYTHON310=/absolute/path/to/python3.10 bash setup.sh install`. Use the same setting for staging. |
| Model download denied | Check access approval for both gated repositories and the permissions of your Hugging Face token. |
| Checksum mismatch | Stop, download a fresh copy and extract it into a new directory. Keep the ZIP and staged media from the same release. |
| Port 8808 is busy | Stop any existing foreground instance or check `systemctl --user status pathoecology`. |
| Insufficient GPU memory | Close other GPU workloads and use **Release GPU memory** between questions and slide analysis. |
| A saved report does not load | Reanalyze the original de-identified slide in a new case. Preserve older results separately. |

For a support request, include the version, installation step and redacted error text. Keep slide images, patient identifiers, case folders and credentials private.
