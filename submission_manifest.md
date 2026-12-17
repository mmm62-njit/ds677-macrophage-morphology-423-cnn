# DS 677 Milestone 3 submission manifest

Author: Mohamed Moustafa

Public repository: https://github.com/mmm62-njit/ds677-macrophage-morphology-423-cnn

Report PDF: https://github.com/mmm62-njit/ds677-macrophage-morphology-423-cnn/blob/main/DS677_Final_Report_423.pdf

## Published materials

The public repository is hosted under the author's personal GitHub account because the DS 677 organization was not available as a repository owner. Its root contains the report PDF, presentation slides, the live 13–14-minute speaker script, primary CNN source, requirements, README, this manifest, and a complete source archive. The source archive preserves the project's folder structure and includes the demo, report assets, aggregate results, and Wulver scripts and logs. Private feature rows, event-level predictions, and the narrated video are excluded from GitHub.

GitHub issue [#1](https://github.com/mmm62-njit/ds677-macrophage-morphology-423-cnn/issues/1) requests review and tags the verified instructor account, @ikoutis. The grader's GitHub handle was not available, so the grader is mentioned in the issue body but is not tagged. The repository history does not demonstrate a meaningful commit for each project week, and no historical commits were invented.

## Project summary

The CNN uses all 423 combined ACS and FCS predictors, with 32 FCS brightfield features, 32 ACS base features, and 359 expanded ACS descriptors. Fluorescence-derived labels are targets only. The selected three-seed residual 1D CNN reached 0.4522 mean macro-F1 across five event folds, with a fold standard deviation of 0.0121. The reproduced XGBoost reference reached 0.4635, with a fold standard deviation of 0.0074. The CNN is 0.0112 below that reference on the event split.

The matched sigma 0.035 training-noise CNN reached 0.4499 event-fold macro-F1 and 0.3440 on the source-held-out folds. The selected no-noise CNN reached 0.3225 on those source folds. XGBoost reached 0.3279. The source result is descriptive because it covers two folds and four shared classes. M2c and M2d each have only one source group.

Wulver jobs 1789793 and 1789888 completed in batch mode on A100 GPUs. Aggregate outputs and scheduler logs are included. Private feature CSVs and event-level predictions are excluded.

## Course-site requirements left incomplete

The Canvas assignment report upload was left untouched, following the user's direction to disregard that upload. The video was not uploaded, and no video URL was posted in the course discussion. The assignment's discussion-post requirement therefore remains incomplete.

The local submission ZIP includes the narrated MP4 and synchronized captions and narration support files. These files were left unchanged and are excluded from the GitHub repository. Some of that unchanged video-support text retains an earlier instructor-confirmation sentence. The public report, slide deck, code, README, and this manifest do not claim instructor approval.

The repository's personal-account location and commit history without demonstrated weekly cadence are visible limitations for course requirements that expect course-organization hosting or weekly commit history.
