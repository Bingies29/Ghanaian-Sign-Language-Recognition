# Datasheet

Fill one block per dataset on the day you obtain it. Never copy numbers from a paper: count them yourself.

| Field | WLASL100 poses | ASL Citizen subset | GhSL Lexicon | Live GhSL keypoints |
|---|---|---|---|---|
| Source and link | | | | Partner site (CHECK) |
| Licence or consent | CC BY-NC 4.0 (videos C-UDA) | Microsoft Research licence | CC BY 4.0 | Signer consent, form 09 |
| Date obtained | | | | |
| Checksum (SHA-256 or md5) | | | 40d58ec4f1a4f8bf9ad7f9c2ed893e6e (md5, Zenodo) | Per file in 08_device records |
| Instances, signs, signers (counted) | | | | |
| Split | Official train / val / test (counts CHECK) | Pretraining only | One reference per sign | Leave one signer out; 3 adapt + 2 test reps per sign |
| Pose estimator | Apple Vision (paper) or MediaPipe (P3) | MediaPipe | OpenPose | MediaPipe on the Pi |
| Missing-landmark rate | | | | Per signer, from 02_prepare.py |
| Who may see it | Group | Group | Anyone | Group and supervisor only |
