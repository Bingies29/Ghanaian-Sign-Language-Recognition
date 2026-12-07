# Falsification log

Fixed BEFORE any GhSL data exist. Changes only with a dated row and your supervisor's initials, and never after results.

## Fixed plan (copy of proposal 6.5b)

- Replicate unit: signer (seeds averaged within signer, at least 5 seeds).
- Primary test: Wilcoxon signed-rank over signers, main minus matched model at k = 0, with a 95% signer bootstrap interval.
- Family P (Holm over 7): L1, L2, L2b lexicon, L2b device, L3 all joints, L4 paper schedule, L5 matched.
- Family S (Holm within): matched at k = 1, 2, 3; hands only; body only.
- Margin: max(5.0 top-1 points, 2 x seed SD of the WLASL100 rebuild). SD measured in week 2: CHECK ____
- Equivalence: 90% signer bootstrap interval inside plus or minus the margin.
- Positive control: planted gain of the margin, detected before any null verdict.

## Pre-committed outcomes

| Outcome | Rule | Claim | Title |
|---|---|---|---|
| Gain | Lower 95% bound above 0, point at or above the margin, Family P passes | ASL pretraining lifts GhSL recognition on unseen signers on a Pi | Cross-Lingual Pretraining Lifts Recognition of Ghanaian Sign Language Classroom Signs on Unseen Signers |
| Equivalent | 90% interval inside the margin | A from-scratch model is enough on the device | American Sign Language Pretraining Adds No Practical Gain for Ghanaian Classroom Signs on a Low-Cost Device |
| Inconclusive | Interval spans 0 and the margin | Not settled; report the signers needed | A Signer-Level Benchmark for Ghanaian Sign Language Classroom Signs and the Evidence Needed to Judge Pretraining |
| Worse | Upper 95% bound below 0 | Negative transfer | When American Sign Language Pretraining Hurts: Negative Transfer to Ghanaian Classroom Signs |

If a simple rung ties the main model, the claim moves to top-5 ranking, the k needed to reach the threshold, cost on the Pi and the trust list.

## Dated entries

| Date | What happened | Why | Initials |
|---|---|---|---|
| | | | |
