# Component and data sources

The [PathoEcology license](LICENSE.txt) covers the authors’ software. Third-party components and data retain their own terms.

- The image pathway model uses [2DMamba](https://github.com/AtlasAnalyticsLab/2DMamba) and attention layers from [SurvPath](https://github.com/mahmoodlab/SurvPath).
- Whole-slide processing includes components from [CellViT](https://github.com/TIO-IKIM/CellViT) and [CONCH](https://github.com/mahmoodlab/CONCH). Their notices are provided in the resource archive under `assets/vendor/CellViT/LICENSE` and `assets/vendor/CONCH_main/LICENSE`.
- The viewer uses [OpenSeadragon](https://openseadragon.github.io/license/).
- Reference data include [Reactome](https://reactome.org/), [Gene Ontology](https://geneontology.org/), [MSigDB](https://www.gsea-msigdb.org/gsea/msigdb/), [OmniPath](https://omnipathdb.org/), [Open Targets](https://platform.opentargets.org/), [DGIdb](https://www.dgidb.org/), [UniProt](https://www.uniprot.org/), [PubChem](https://pubchem.ncbi.nlm.nih.gov/) and [Drugs@FDA](https://www.accessdata.fda.gov/scripts/cder/daf/). A drug–target link alone does not establish an indication or patient eligibility.
- [Model providers and access](MODELS.md) explains how to provision upstream weights. Those weights are excluded from this distribution.
