# Model card (fill after the frozen run)

- **Model:** SPOTER pose transformer (6 + 6 layers, 9 heads, 108 dimensions), pretrained on an ASL Citizen sign subset, adapted to K GhSL classroom signs.
- **Intended use:** helping a teacher of the deaf decide which classroom signs the device may voice. Not a replacement for an interpreter. Adults only in this study.
- **Input:** 54 body and hand keypoints per frame, from MediaPipe on a Raspberry Pi 5. No video is stored.
- **Evaluation:** leave one signer out, 10 to 15 adult deaf signers, top-1 and top-5 with signer-level intervals. See Tables 3 to 5.
- **Known limits:** small signer sample, one region's signing (CHECK), lighting and missing hands, signs outside the K-sign list are not recognised.
- **Ethics:** HuSSREC approval (CHECK reference), consent in GhSL and writing, keypoints only, restricted-access data.
- **Results:** filled from `06_results/tables` after the frozen run. Never from the demo.
