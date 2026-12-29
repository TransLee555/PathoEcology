# Component and data sources

The [PathoEcology license](LICENSE.txt) covers the authors’ software. Third-party components and data retain their own terms.

- The spatial encoder uses [2DMamba](https://github.com/AtlasAnalyticsLab/2DMamba).
- Whole-slide processing includes components from [CellViT](https://github.com/TIO-IKIM/CellViT) and [CONCH](https://github.com/mahmoodlab/CONCH). Their notices are provided in the resource archive under `assets/vendor/CellViT/LICENSE` and `assets/vendor/CONCH_main/LICENSE`.
- The viewer uses [OpenSeadragon](https://openseadragon.github.io/license/).
- Reference data include [Reactome](https://reactome.org/), [Gene Ontology](https://geneontology.org/), [MSigDB](https://www.gsea-msigdb.org/gsea/msigdb/), [OmniPath](https://omnipathdb.org/), [Open Targets](https://platform.opentargets.org/), [DGIdb](https://www.dgidb.org/), [UniProt](https://www.uniprot.org/), [PubChem](https://pubchem.ncbi.nlm.nih.gov/) and [Drugs@FDA](https://www.accessdata.fda.gov/scripts/cder/daf/). A drug–target link alone does not establish an indication or patient eligibility.
- [Model providers and access](MODELS.md) explains how to provision upstream weights. Those weights are excluded from this distribution.

The workbench uses [PEFT](https://github.com/huggingface/peft) under the Apache License 2.0 to load the English answer adapter.

## Open Targets

The Linux distribution includes the Open Targets Platform 26.03 [disease table](https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/26.03/output/disease/) and all 43 [direct association partitions](https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/26.03/output/association_overall_direct/). Both are read offline. Each association links a target and a disease by identifier. The workbench checks the disease label and its place in the ontology against the cancer site. For a retrieved candidate, the answer context identifies the matched disease and keeps the direct association score separate from the context-adjusted score and the slide-derived rank. Drug records retain their source indications.
