# Known differences

Anything the rebuild or the matched comparator could not match. Each row goes into the paper.

| # | Item | Paper says | Code or this study does | Effect and handling |
|---|---|---|---|---|
| 1 | Pose estimator | Apple Vision API on macOS (Section 4.1) | MediaPipe Holistic through spoter-pose | Measured on WLASL100 by pipeline P3 (same videos, same seeds) |
| 2 | Checkpoint selection | Not stated | Released train.py picks the checkpoint with the best TEST accuracy | P1 keeps it, P2 selects on validation. The gap is reported in test videos (Table 1) |
| 3 | Epochs | 350 (Section 5.1) | train.py default is 100 | Always pass 350 |
| 4 | Weight initialisation | All weights uniform [0, 1) (Section 5.1) | torch.rand only for the positional vector and class query; PyTorch defaults elsewhere | Code behaviour kept. CHECK in the cloned code |
| 5 | Positional encoding | Learned, added element-wise (Section 4.4) | One vector added to every frame (INFERRED from the released file) | Wiring test: frame order does not change the output. CHECK in the cloned code |
| 6 | Metric label | Top-1 macro (Section 5.2) | Values fit instance (micro) accuracy on 258 test videos (INFERRED) | Scorer reports both |
| 7 | Frozen phase | Not in SPOTER | Main model freezes the encoder for 30 epochs; a random encoder cannot be frozen in the matched model | Matched model trains all 150 epochs at the full rate |
| 8 | Components | Not in SPOTER | Hands-only and body-only share the pretrained encoder | Listed here and in the paper |
| 9 | Lexicon references (L2b a) | Not in SPOTER | GhSL Lexicon is OpenPose; live data are MediaPipe | L2b (b) uses device references from training signers |
| 10 | --gaussian_std | 0.001 (Section 5.3) | Declared as an integer in train.py | Never pass it on the command line |
| 11 | SPOTER commit | Paper cites the repository, no tag | Pinned on day 1 | Write the hash here: CHECK |
