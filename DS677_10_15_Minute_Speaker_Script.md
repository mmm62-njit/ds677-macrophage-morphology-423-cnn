# DS 677 Milestone 3 speaker script

**Estimated delivery time:** 13–14 minutes, including pauses to read the charts  
**Audience:** Flow-cytometry and applied machine-learning practitioners  
**Use:** Live presentation for the existing nine-slide deck. This script is separate from the unchanged video narration.

## Slide 1 - Six-class macrophage classification with a CNN
**Target time: 1 minute 5 seconds**

Good afternoon. I’m presenting a six-class macrophage morphology study built around the combined 423-feature set. I approached the question as an applied flow-cytometry problem. Can a model use the available brightfield and morphology descriptors to reproduce six fluorescence-derived class labels, and can a convolutional neural network improve on the archived XGBoost benchmark?

The headline is straightforward. The CNN reached a mean macro-F1 of 0.4522 on the event-level cross-validation, while XGBoost reached 0.4635 under the same split protocol. The CNN did not exceed the baseline. That result is useful because it keeps the engineering conclusion tied to the measured evidence. Today I’ll explain the feature set, the validation design, what changed when entire source groups were held out, and what I would require before considering this workflow for routine laboratory use.

The cover image is illustrative artwork and does not depict study micrographs.

## Slide 2 - The 423 inputs combine three feature blocks
**Target time: 1 minute 25 seconds**

The cohort contains 11,425 labeled events from 11 source groups. Each event has 423 numeric predictors. The input consists of 32 FCS brightfield-intensity values, 32 ACS base morphology features, and 359 expanded ACS image descriptors.

The targets are six fluorescence-derived gates, labeled M0, M1, M2a, M2b, M2c, and M2d. Fluorescence channels are used to define the labels, and they are excluded from the model inputs. That separation matters. If a target-defining measurement entered the predictor matrix, the score could reflect label leakage instead of a morphology signal.

From an industry perspective, I also want to distinguish the number of events from the number of independent sources. The 11,425 events do not represent 11,425 independent acquisition conditions. Events share source groups, so the validation design needs to respect that hierarchy when the intended use includes new samples or new batches.

Class support is uneven. M1 has 625 labeled events, while M2b has 3,600. That imbalance is why the study reports macro-F1 alongside per-class performance rather than relying on accuracy alone.

## Slide 3 - The model is a 1D CNN over ordered descriptors
**Target time: 1 minute 45 seconds**

The network operates on a fixed 423-value engineered feature vector created by the upstream feature-extraction workflow. Raw microscope images are outside this modeling step. The pipeline applies a signed log1p transformation, estimates scaling parameters from the training fold only, and clips scaled values to the range from -8 to 8. Fitting preprocessing on training data prevents test-fold values from influencing the transformation.

The classifier combines one-dimensional residual convolution blocks with 32, 48, and 64 channels, learned feature identities, and a dense skip branch. The skip path gives the classifier a direct route from the input features, while the convolution blocks learn local patterns along the ordered descriptor vector. The final layer produces six class scores.

The training recipe uses class-weighted cross-entropy, AdamW, dropout, early stopping, and an ensemble of three initializations. Class-score offsets are tuned on the inner training-side validation partition. The selected model adds no Gaussian noise during training.

There is an important modeling assumption here. A convolution treats nearby positions in the fixed feature order as potentially related. Engineered morphology columns do not form a spatial image grid. Learned feature identities and the dense path preserve access to individual features, while the column order remains part of the model definition. In a production pipeline, I would version that ordering and test the model whenever feature extraction or column mapping changes.

## Slide 4 - The CNN narrowed the gap, but XGBoost stayed ahead
**Target time: 1 minute 25 seconds**

This comparison uses five shuffled, stratified event folds with the same 423-feature input and the same split seed. The residual CNN averaged 0.4522 macro-F1, with a fold standard deviation of 0.0121. XGBoost averaged 0.4635, with a standard deviation of 0.0074. The difference is 0.0112 macro-F1 in favor of XGBoost.

That is an absolute difference on the zero-to-one F1 scale. The two standard deviations describe variation across these five splits. They are not confidence intervals, and this study was not designed to establish a formal statistical significance claim.

The validation unit matters. An event-level split can place events from the same source sample in both training and test folds. The model can therefore encounter source-specific patterns on both sides of the evaluation. This comparison matches the archived event-fold benchmark, while performance on a truly new source sample remains a separate question.

For an industry review, the conclusion is that the more complex neural model has not shown a performance advantage over the current tree-based baseline on this protocol.

## Slide 5 - The archived XGBoost score reproduced exactly
**Target time: 1 minute 15 seconds**

Before treating the CNN comparison as meaningful, I reproduced the archived XGBoost result. The local run matched all five stored fold scores exactly, with a zero difference in the mean macro-F1. The configuration uses 500 trees, maximum depth five, a learning rate of 0.05, and the remaining sampling and regularization settings listed here.

That reproduction acts as a pipeline check. It gives us a stable reference point for comparing a new model against the project’s earlier result. It does not make the source data more representative, and it does not replace external validation. It does reduce one avoidable source of uncertainty, which is whether the baseline comparison came from a materially different split or parameter setup.

The final CNN runs used Wulver A100 batch jobs, with aggregate outputs and scheduler logs archived alongside the code. In an industry laboratory, a new architecture needs to justify its operational complexity against a reproducible baseline. Here, the baseline remains the stronger event-fold model.

## Slide 6 - New-source scores vary across CNN variants
**Target time: 1 minute 40 seconds**

This slide changes the validation question. Instead of splitting individual events, the evaluation holds out complete source groups. That is closer to asking whether a model can transfer to a source it did not see during training.

Only two held-out folds are available, and only four classes are shared across those folds. On that restricted comparison, the selected no-noise CNN averaged 0.3225 macro-F1, the fixed-parameter XGBoost comparison averaged 0.3279, and the Gaussian-noise CNN averaged 0.3440.

I would treat those values as descriptive. Two folds are too few to characterize source-to-source variability with confidence. The CNN class offsets are tuned on training-side validation data, while XGBoost uses its archived prediction rule. In addition, M2c and M2d each have only one source group, so this dataset cannot test how those classes perform on an independent held-out source.

The direction of the result is still operationally important. Event-level performance does not guarantee transfer across sources. For a flow-cytometry deployment, sample preparation, acquisition settings, run day, reagent lot, and instrument configuration can all create shifts that an event-random split will not expose. Those factors need direct testing in the validation plan.

## Slide 7 - Gaussian noise slightly lowered the event-fold mean
**Target time: 1 minute 15 seconds**

The experiment adds standardized Gaussian noise with sigma 0.035 to CNN training features. The folds, architecture, preprocessing, and three-seed ensemble stay fixed. The event-fold mean changes from 0.4522 to 0.4499, a decrease of 0.0023. Across the two source-held-out folds, the mean changes from 0.3225 to 0.3440, an increase of 0.0215.

I would not call that result evidence that the CNN is robust to acquisition shift. The perturbation tests sensitivity to this particular training-time feature noise. It does not simulate instrument drift, changes in scatter or intensity scaling, compensation differences, staining variation, sample handling, or a change in feature extraction.

The source-held-out increase is a reasonable hypothesis for a broader experiment. It should be evaluated with more independent sources, pre-specified comparisons, and an external acquisition batch. The current two-fold result is too limited to support a general robustness claim.

## Slide 8 - Performance remains uneven across the six classes
**Target time: 1 minute 30 seconds**

The mean event-fold class F1 values are approximately 0.46 for M0, 0.28 for M1, 0.48 for M2a, 0.59 for M2b, 0.42 for M2c, and 0.48 for M2d. The held-out support totals are shown beneath the chart. M1 is the smallest class with 625 events, while M2b has 3,600.

Macro-F1 gives every class equal weight in the overall score. That helps prevent a high-support class from dominating the summary. The class-level view also shows why the average cannot be the only acceptance criterion. M1 performance is materially weaker than M2b, and the two classes carry very different support.

In a laboratory workflow, the acceptable error profile depends on the downstream decision. A false negative and a false positive may have different consequences for each gate. Before using a classifier to support triage or screening, I would review per-class precision and recall, inspect the confusion matrix, define when the system should abstain, and set acceptance criteria with the assay owner. The current analysis provides an initial performance profile, not a validated release decision.

## Slide 9 - The evidence does not support the working claim
**Target time: 1 minute 45 seconds**

The study began with the claim that a residual CNN using the full 423-feature set could exceed the archived XGBoost result. The measured event-fold results do not support that claim. XGBoost remains ahead by 0.0112 macro-F1. The source-held-out comparison is less settled because it covers only two folds and four shared classes.

The next experiments should add independent source groups, especially for M2c and M2d. I would pre-specify the class-level endpoints and decision thresholds, reserve an external acquisition batch, and compare the CNN and XGBoost under the same grouped validation design. For an industry assessment, I would also measure sample-level repeatability and the amount of analyst review needed, alongside classification metrics. Any screening use should follow successful external validation and documented quality controls.

The administrative checklist on this slide is separate from the experiment. The public repository contains the report and project materials. The Canvas report upload and course-discussion video post remain course-site actions. This project handoff leaves those actions untouched, and no video has been uploaded.

Thank you. The main takeaway is that the full-feature CNN is reproducible and technically testable, but it has not surpassed the baseline or demonstrated reliable transfer to new sources. The next decision should follow stronger source-level evidence, not the model architecture alone.
