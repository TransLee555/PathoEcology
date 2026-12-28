# Component and data sources

The [PathoEcology license](LICENSE.txt) covers the authors’ software. Third-party components and data retain their own terms.

- The spatial encoder uses [2DMamba](https://github.com/AtlasAnalyticsLab/2DMamba).
- The pathway predictor uses the attention pattern from [SurvPath](https://github.com/mahmoodlab/SurvPath) to connect pathway tokens and histology patches. The original predictor used the [upstream attention layer](https://github.com/mahmoodlab/SurvPath/blob/main/models/layers/cross_attention.py). The local PyTorch implementation uses the same learned parameters from the PathoEcology checkpoint.
- Whole-slide processing includes components from [CellViT](https://github.com/TIO-IKIM/CellViT) and [CONCH](https://github.com/mahmoodlab/CONCH). Their notices are provided in the resource archive under `assets/vendor/CellViT/LICENSE` and `assets/vendor/CONCH_main/LICENSE`.
- The viewer uses [OpenSeadragon](https://openseadragon.github.io/license/).
- Reference data include [Reactome](https://reactome.org/), [Gene Ontology](https://geneontology.org/), [MSigDB](https://www.gsea-msigdb.org/gsea/msigdb/), [OmniPath](https://omnipathdb.org/), [Open Targets](https://platform.opentargets.org/), [DGIdb](https://www.dgidb.org/), [UniProt](https://www.uniprot.org/), [PubChem](https://pubchem.ncbi.nlm.nih.gov/) and [Drugs@FDA](https://www.accessdata.fda.gov/scripts/cder/daf/). A drug–target link alone does not establish an indication or patient eligibility.
- [Model providers and access](MODELS.md) explains how to provision upstream weights. Those weights are excluded from this distribution.

The workbench uses [PEFT](https://github.com/huggingface/peft) under the Apache License 2.0 to load the English answer adapter.
