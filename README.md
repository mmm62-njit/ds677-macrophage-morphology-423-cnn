# DS 677 Milestone 3 — 423-feature macrophage morphology CNN

Author: Mohamed Moustafa

This public repository contains the final report, presentation, primary CNN implementation, dependency list, and a source archive with the complete reproducible project tree. The model uses all 423 combined ACS and FCS predictors across six morphology classes.

- [Final report (PDF)](DS677_Final_Report_423.pdf)
- [Video presentation (MP4)](https://github.com/mmm62-njit/ds677-macrophage-morphology-423-cnn/releases/download/milestone3-video/DS677_CNN423_Presentation.mp4)
- [Presentation slides](DS677_CNN423_Presentation.pptx)
- [Complete project source archive](DS677_Milestone3_CNN423_Source.zip)
- [Primary CNN implementation](cnn_423.py)
- [Python requirements](requirements.txt)
- [Submission status and course checklist](submission_manifest.md)

The selected residual 1D CNN reached 0.4522 mean macro-F1 across five event folds. The reproduced XGBoost reference reached 0.4635. The CNN did not exceed that baseline. The report discusses source-held-out results and limitations.

The source archive includes code, aggregate metrics, Wulver batch scripts and logs, report assets, the demo notebook, and the final slide deck. The narrated MP4 is available as a GitHub release asset. Synchronized narration files, private feature rows, event-level predictions, and temporary run archives are excluded. Full event-level reproduction requires separately authorized feature files.

The repository is hosted under the author's personal GitHub account because the DS 677 course organization was not selectable as a repository owner. The Canvas report upload was left untouched as requested. The video-discussion post is still pending.
