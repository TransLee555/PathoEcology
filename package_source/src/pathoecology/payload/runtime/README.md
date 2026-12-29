# Workbench source

For installation, see the [setup guide](../../../../../INSTALL.md). The browser and command line share the same analysis pipeline and question answering service.

## Follow a slide

1. [Analyze the slide](pipeline/analyze_slide.py) with the patch encoders and tissue classifier in [slides](slides/).
2. [Predict pathway activity](predictor/predict.py) using the [network](predictor/pathway_network.py) and [pathway–patch attention](predictor/pathway_attention.py).
3. [Project the ecological programs](spatial/programs.py) and [compute spatial descriptors](spatial/descriptors.py). The [method notes](spatial/methods.md) explain the two feature sets.
4. [Build the case](pipeline/build_case.py) using [reports](reporting/), [target and drug evidence](therapeutics/) and the [case schemas](pipeline/schemas/).
5. [Inspect the clinical models](clinical/endpoint_models.py) and their [endpoint definitions](configs/endpoint_models.json).

## Follow a question

Start at [DialogueSession](vqa/service.py). The [web interface](workbench/web/) and [command line](vqa/cli.py) both call this service.

| Directory | Responsibility |
| --- | --- |
| [vqa/planning](vqa/planning/) | Interpret the question and conversational context |
| [vqa/evidence](vqa/evidence/) | Execute a query against the case atlas and retrieve supporting records |
| [vqa/spatial](vqa/spatial/) | Locate tissue regions and perform spatial comparisons |
| [vqa/answers](vqa/answers/) | Compose an answer and check the cited evidence |
| [workbench](workbench/main.py) | Serve the interface and expose the local API |

[Configuration files](configs/) define the pathway panel and reference data. [Vendor code](vendor/) retains the upstream spatial encoder layout. See [third-party credits](../../../../../THIRD_PARTY.md) and [wheel build instructions](../../../../SOURCE_BUILD.md).
