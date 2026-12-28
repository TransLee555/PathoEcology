# Source guide

The workbench and the command line share the same Python modules. Start with [the launcher](src/pathoecology/cli.py) and [installation manager](src/pathoecology/installation.py).

| Task | Entry point |
|---|---|
| Start a local server | [run.py](src/pathoecology/payload/run.py) |
| Analyze a slide | [run_pipeline.py](src/pathoecology/payload/run_pipeline.py) |
| Load the joint predictor | [joint_gft.py](src/pathoecology/payload/runtime/joint_gft.py) |
| Inspect pathway and patch attention | [pathway_attention.py](src/pathoecology/payload/runtime/experiments/bowel_baseline/pathway_attention.py) |
| Project ecological programs | [pcep_b8.py](src/pathoecology/payload/runtime/pathoeco_online/scripts/pcep_b8.py) |
| Compute spatial features | [frozen_sec](src/pathoecology/payload/runtime/frozen_sec) |
| Score a slide with the study models | [endpoint_models.py](src/pathoecology/payload/runtime/endpoint_models.py) |
| Inspect the planning instructions | [semantic_task_dispatch.py](src/pathoecology/payload/runtime/vqa/semantic_task_dispatch.py) |
| Inspect the query schema | [atlas_runtime.py](src/pathoecology/payload/runtime/vqa/atlas_runtime.py) |
| Trace answer generation | [grounded_dialogue.py](src/pathoecology/payload/runtime/vqa/grounded_dialogue.py) |

## Rebuild the distribution wheel

For normal use, follow [the installation guide](../INSTALL.md). The repository contains the workstation source. The native CUDA scan extension and model resources are distributed in the [Linux release](https://github.com/TransLee555/PathoEcology/releases/tag/v1.1.3). The Python source alone cannot run a slide analysis.

To verify the wheel build on Linux with CPython 3.10, unpack the official ZIP and run the following command from this directory. The build script retrieves only the native extension from the supplied wheel, checks its SHA-256 digest and packages the local Python source and interface.

```bash
python3.10 build_wheel.py /path/to/PathoEcology-1.1.3-Linux/pathoecology-1.1.3-cp310-cp310-linux_x86_64.whl
```

The output is written to `dist/`. The manifest checks the unmodified distribution. The build does not retrain a model or recreate the data used in the manuscript.
