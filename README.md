# PathoEcology

Explore a whole-slide H&E image, see where inferred pathway activity varies and ask questions about the tissue regions behind an answer. PathoEcology runs on a local Linux workstation. Once provisioned, it can analyze slides and answer questions offline.

**[Download PathoEcology 1.1.3 for Linux](https://github.com/TransLee555/PathoEcology/releases/download/v1.1.3/PathoEcology-1.1.3-Linux.zip)** · [Checksums and weights](https://github.com/TransLee555/PathoEcology/releases/tag/v1.1.3) · [Installation guide](INSTALL.md) · [Source code](package_source/src/pathoecology/payload/runtime/)

The Linux download includes the trained English answer adapter. Setup obtains the upstream Qwen model separately.

## Which file do I need?

| Goal | Start here |
|---|---|
| Use the workbench | Download **PathoEcology-1.1.3-Linux.zip**. It includes the installer, trained image predictor, tissue analysis weights, frozen projections, spatial descriptors and reference data. |
| Inspect the trained weights | The [model guide](MODELS.md) lists file locations, loading instructions and the English answer adapter. |
| Review the code | Open the [source guide](package_source/SOURCE_BUILD.md). GitHub's automatic source archives omit the large model files and native scan extension. |
| Install on an isolated computer | Follow the [offline instructions](INSTALL.md#offline-installation) to prepare the dependencies and upstream models on an authorized computer. |

## Quick start

Use Linux x86-64, Python 3.10 with pip and venv, an NVIDIA GPU with a CUDA 11.8-compatible driver, and at least 100 GB of free space plus storage for your slides. You will need access to [CONCH](https://huggingface.co/MahmoodLab/CONCH) and [Prov-GigaPath](https://huggingface.co/prov-gigapath/prov-gigapath). See [upstream models](MODELS.md) before starting.

After downloading the Linux ZIP and checking its [SHA-256 digest](https://github.com/TransLee555/PathoEcology/releases/download/v1.1.3/SHA256SUMS), open a terminal in the download folder.

```bash
unzip PathoEcology-1.1.3-Linux.zip
cd PathoEcology-1.1.3-Linux
bash setup.sh check
bash setup.sh install
bash setup.sh start
```

Open **[http://127.0.0.1:8808/en](http://127.0.0.1:8808/en)** on the same workstation. For later sessions, run only `bash setup.sh start` from the extracted directory.

## Your first slide

1. Select **Breast**, **Bowel**, **Kidney** or **Lung**. Choose a de-identified slide, click **Load slide locally**, then **Start analysis**.
2. Open a pathway map and compare high-scoring regions with the underlying H&E image. Use **Compare** and **Export CSV** to save candidate regions for independent assays.
3. Ask in English, *Which areas of this slide should I review more closely?* Then try *What evidence supports an immune-associated interpretation, and where is it located?* Follow the cited records back to the slide.
4. Open **[Clinical models · 26](CLINICAL_MODELS.md)** to inspect five-fold results, search the feature rankings and compare a slide with reference groups. Choose **Cohort associations** to look up a single feature.
5. Save any authorized exports before choosing **Delete data and exit**. Closing the browser tab alone leaves local case data on disk.

## Clinical models and associations

The workbench includes all 130 fitted models for the 26 study endpoints. The [clinical guide](CLINICAL_MODELS.md) explains the selected splits, fold-to-fold variation, required clinical inputs and limits of interpretation. The browser supports slide comparisons for matching tissue types. The liver model requires precomputed inputs.

## What the results mean

The predictor infers pathway activities from morphology. The report also shows eight pan-cancer ecological programs (PCEPs) and 330 spatial ecological configuration (SEC) descriptors. The [model guide](MODELS.md) explains why the available pathways differ between slide scores and spatial maps.

**For research use only.** Confirm biological hypotheses with independent measurements. Do not use the output for diagnosis, treatment selection or individual prognosis. Use a dedicated account, keep the service on loopback and keep patient data and access tokens out of GitHub issues.

[License](LICENSE.txt) · [Third-party components](THIRD_PARTY.md) · [Troubleshooting](INSTALL.md#troubleshooting)
