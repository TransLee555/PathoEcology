# Explore clinical evidence

Open **Clinical models · 26** in the workbench. You can browse study results before loading a slide.

## Find a model

Choose a tissue or search for a phenotype such as *pCR*. Click its row to see the sample size, reported performance and five fitted models. The table shows the number of retained image features, ridge penalty, image weight and held-out performance in each fold.

- **Binary endpoints** use logistic regression. Performance is the area under the receiver operating characteristic curve (AUROC).
- **Survival endpoints** combine standardized Cox image and clinical scores. Performance is the concordance index (C-index). Comparisons are within cohorts, except that the pCR AUROC pools centers.
- **Model selection** used recursive feature elimination on a shared panel of 696 pathway scores, eight PCEPs and 330 spatial descriptors. Each endpoint used the configuration and five-fold split with the highest observed mean among the candidates. The mean and sample standard deviation summarize those five folds. Selection on the same held-out results can inflate performance. These numbers are internal study estimates.

The leading feature is the highest-ranked image feature across the model's five folds. Search the full list by name or identifier. For each feature, the analysis reset its standardized value to zero while keeping other inputs fixed. Magnitude is the mean absolute change in held-out score, relative to the largest change for that endpoint. Direction uses the mean change signed by the side of the training center on which the feature lies. This measures model sensitivity and does not establish causality.

## Compare an analyzed slide

1. Complete a slide analysis. Open **Clinical models · 26** in the same tab and choose an endpoint for the selected tissue.
2. Select **Calculate slide scores**. For survival endpoints, fill in all listed clinical values for a combined result. Leave all fields blank to see only the standardized image score. The combined C-index does not describe the image score alone.
3. Inspect the five-fold range. The fold with the highest held-out metric is shown first to match the case illustration. Switch folds to see how scores and contributions vary.
4. For pCR, compare the slide with each group's mean in the selected fold. The values for non-pCR show how much 1 minus the pCR score decreases when a feature is reset. The changes are calculated separately and need not add up to the total score.

Reference groups are defined by observed outcomes in the held-out fold. New slides use the training-average intercept for classification. The reference means are descriptive. They do not set a decision threshold. Scores are uncalibrated. Do not use them to select therapy or estimate individual prognosis.

The workbench supports new slides from breast, bowel, kidney and lung. The liver endpoint is included for study review and analysis of compatible precomputed features only. The original liver analysis used a kidney tissue context as a proxy. Do not label a new liver slide as kidney tissue.

## Import liver features

Open **Liver · Recurrence-free survival** and download the blank JSON template. Keep the feature identifiers and tissue label unchanged. Supply raw values before preprocessing. Use JSON `null` only for unavailable spatial measurements. Leave the clinical section unchanged for image-only analysis or complete all ten fields using the coding below. Select the completed file and click **Calculate scores**. Use a compatible precomputed panel without patient identifiers. The local server computes the five results in memory.

## Look up an association

Choose **Cohort associations** to search all 26,676 single-feature tests. These records report odds ratios or hazard ratios and confidence intervals for available observations. The number of evaluable cases varies by feature. The associations and the rankings from multivariable models answer different questions.

## Use saved inputs in Python

The installed analysis environment contains NumPy. Run the following example from the installed application's `runtime` directory. The `formal` directory must contain aligned outputs from the same slide.

```python
from endpoint_models import profile, read_bundle, score

organ, features = read_bundle("/path/to/online_inference/formal")
model = profile("pCR", detailed=True)
result = score("pCR", organ, features)
print(model["mean"], model["sd"])
print([fold["score"] for fold in result["folds"]])
```

The function accepts raw feature values keyed by the exact identifiers in `catalog()["features"]`. Use `None` for missing spatial measurements. The scorer applies the signed log transform and uses the stored training-fold medians, clipping limits, means and scales. Keep all 1,034 keys. Input files and clinical measurements stay on the workstation.

The optional fourth argument is a dictionary of clinical measurements. See `profile(endpoint)["inputs"]` for its keys. Use stage I–IV as 1–4 and numeric pathologic T, N and M categories. Breast receptor status and bowel invasion variables use 0 for absent and 1 for present. For precomputed liver features, use the original cohort coding for sex (0 or 1), age in years, cirrhosis, intrahepatic metastasis, macroscopic portal vein tumor thrombus, tumor count, microscopic vascular invasion, differentiation (well, moderate or poor as 0, 1 or 2), raw AFP in µg/L and albumin in g/L. Do not infer undocumented clinical codes from the image. The bundled model file contains aggregate statistics and parameters only.
