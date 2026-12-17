# DS 677 Milestone 3 — 423-feature macrophage morphology CNN

Author: Mohamed Moustafa

This public repository contains the final report, presentation, primary CNN implementation, dependency list, and a source archive with the complete reproducible project tree. The model uses all 423 combined ACS and FCS predictors across six morphology classes.

- [Final report (PDF)](DS677_Final_Report_423.pdf)
- [Presentation slides](DS677_CNN423_Presentation.pptx)
- [10–15 minute live speaker script](DS677_10_15_Minute_Speaker_Script.md)
- [Complete project source archive](DS677_Milestone3_CNN423_Source.zip)
- [Primary CNN implementation](cnn_423.py)
- [Python requirements](requirements.txt)
- [Submission status and course checklist](submission_manifest.md)

The selected residual 1D CNN reached 0.4522 mean macro-F1 across five event folds. The reproduced XGBoost reference reached 0.4635. The CNN did not exceed that baseline. The report discusses source-held-out results and limitations.

The source archive includes code, aggregate metrics, Wulver batch scripts and logs, report assets, the demo notebook, the final slide deck, and the live speaker script. It excludes the narrated video and synchronized captions and narration, private feature rows, event-level predictions, and temporary run archives. Full event-level reproduction requires separately authorized feature files.

The repository is hosted under the author's personal GitHub account because the DS 677 course organization was not selectable as a repository owner. The course-site report upload and video-discussion post were left untouched.
