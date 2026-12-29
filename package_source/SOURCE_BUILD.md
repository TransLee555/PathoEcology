# Source guide

The workbench and the command line share the same Python modules. Start with [the launcher](src/pathoecology/cli.py) and [installation manager](src/pathoecology/installation.py).

| Task | Entry point |
|---|---|
| Start a local server | [run.py](src/pathoecology/payload/run.py) |
| Analyze a slide | [run_pipeline.py](src/pathoecology/payload/run_pipeline.py) |
| Load the joint predictor | [predict.py](src/pathoecology/payload/runtime/predictor/predict.py) |
| Inspect pathway and patch attention | [pathway_attention.py](src/pathoecology/payload/runtime/predictor/pathway_attention.py) |
| Project ecological programs | [programs.py](src/pathoecology/payload/runtime/spatial/programs.py) |
| Compute spatial features | [spatial](src/pathoecology/payload/runtime/spatial) |
| Score a slide with the study models | [clinical/endpoint_models.py](src/pathoecology/payload/runtime/clinical/endpoint_models.py) |
| Resolve Open Targets identifiers | [opentargets_loader.py](src/pathoecology/payload/runtime/therapeutics/opentargets_loader.py) |
| Trace target scores and disease support | [target_scorer.py](src/pathoecology/payload/runtime/therapeutics/target_scorer.py) |
| Inspect the planning instructions | [semantic_task_dispatch.py](src/pathoecology/payload/runtime/vqa/planning/semantic_task_dispatch.py) |
| Inspect the query schema | [atlas_runtime.py](src/pathoecology/payload/runtime/vqa/evidence/atlas_runtime.py) |
| Trace answer generation | [grounded_dialogue.py](src/pathoecology/payload/runtime/vqa/answers/grounded_dialogue.py) |

See the [runtime guide](src/pathoecology/payload/runtime) for the full source layout.

## Rebuild the distribution wheel

For normal use, follow [the installation guide](../INSTALL.md). The repository contains the workstation source. The native CUDA scan extension and model resources are distributed in the [Linux release](https://github.com/TransLee555/PathoEcology/releases/tag/v1.1.5). The Python source alone cannot run a slide analysis.

To verify the wheel build on Linux with CPython 3.10, unpack the official ZIP and run the following command from this directory. The build script retrieves only the native extension from the supplied wheel, checks its SHA-256 digest and packages the local Python source and interface.

```bash
python3.10 build_wheel.py /path/to/PathoEcology-1.1.5-Linux/pathoecology-1.1.5-cp310-cp310-linux_x86_64.whl
```

The output is written to `dist/`. The manifest checks the unmodified distribution. The build does not retrain a model or recreate the data used in the manuscript.
