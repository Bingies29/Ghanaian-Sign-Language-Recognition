"""Train and test the SPOTER arms with leave-one-signer-out folds.

Arms (same architecture, same folds, same seeds, same inner signer, same checkpoint rule):
  main_pretrained   pretrained on the source language, encoder frozen first, then fine-tuned (k = 0, 1, 2, 3)
  L5_matched        the same model without pretraining, same GhSL epochs and rule (k = 0, 1, 2, 3)
  L4_paper_scratch  from scratch with the paper's longer schedule (k = 0)
  L5_hands_only, L5_body_only   main recipe with the other joints set to zero (k = 0)

Run: python 04_src/04_train_spoter.py <settings.yaml> [--limit-folds N]
Output: per-instance logs in 05_experiments/logs/, self-check accuracies in 05_experiments/selfcheck.json
Next: python 04_src/05_tables_from_logs.py <settings.yaml>
"""
import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config, loso_folds, mask_joints, save_json, say, set_seed, top5_string, write_log  # noqa: E402
from model import accuracy, adapt, build_model, fit, predict_logits  # noqa: E402

PROC = ROOT / "02_data" / "processed"


def log_rows(method, seed, held, k, meta_rows, logits, labels):
    rows = []
    for (_, m), lg in zip(meta_rows.iterrows(), logits):
        rows.append({"method": method, "seed": seed, "held_signer": held, "k": k, "instance": int(m.instance),
                     "signer": m.signer, "sign": int(m.sign), "rep": int(m.rep), "pred": int(labels[lg.argmax()]),
                     "top5": top5_string(lg, labels), "conf": round(float(np.exp(lg.max()) / np.exp(lg).sum()), 5),
                     "logits": " ".join(f"{v:.4f}" for v in lg)})
    return rows


def main():
    cfg = load_config()
    limit = None
    if "--limit-folds" in sys.argv:
        limit = int(sys.argv[sys.argv.index("--limit-folds") + 1])
    t0 = time.time()
    meta = pd.read_csv(PROC / "meta.csv")
    X = np.load(PROC / "ghsl_norm.npz")["X"]
    src = np.load(PROC / "source_norm.npz")
    labels = sorted(meta.sign.unique().tolist())
    lab_idx = {g: i for i, g in enumerate(labels)}
    y_all = np.array([lab_idx[g] for g in meta.sign])
    tr = cfg["train"]
    lr = float(tr["lr"])
    ks = [int(k) for k in tr["k_values"]]
    logs = {n: [] for n in ("main_pretrained", "L5_matched", "L4_paper_scratch", "L5_hands_only", "L5_body_only", "main_inner")}
    selfcheck = {}
    folds = loso_folds(meta.signer.unique())[:limit] if limit else loso_folds(meta.signer.unique())

    for seed in [int(s) for s in cfg["seeds"]]:
        set_seed(seed)
        # Pretraining once per seed, on the source language only
        src_labels = sorted(set(src["sign"].tolist()))
        pre = build_model(cfg, len(src_labels))
        pre, _ = fit(cfg, pre, src["X"], np.array([src_labels.index(g) for g in src["sign"]]), int(tr["pretrain_epochs"]), lr, seed)
        say(f"Seed {seed}: pretraining done ({time.time() - t0:.0f} s).")

        for held, inner in folds:
            tr_rows = meta[~meta.signer.isin([held, inner])]
            in_rows = meta[meta.signer == inner]
            te_rows = meta[(meta.signer == held) & (meta.role == "test")]
            ad_all = meta[(meta.signer == held) & (meta.role == "adapt")].sort_values(["sign", "rep"])
            Xtr, ytr = X[tr_rows.instance], y_all[tr_rows.instance]
            Xin, yin = X[in_rows.instance], y_all[in_rows.instance]
            Xte, yte = X[te_rows.instance], y_all[te_rows.instance]

            # main: pretrained encoder, new head, frozen then fine-tuned
            main = copy.deepcopy(pre)
            main.replace_head(len(labels))
            main, _ = fit(cfg, main, Xtr, ytr, int(tr["finetune_epochs"]), lr, seed, Xin, yin,
                          freeze_epochs=int(tr["freeze_epochs"]), lr_factor=float(tr["finetune_lr_factor"]))
            # matched comparator: same architecture from scratch, same GhSL epochs, same selection rule
            set_seed(seed)
            matched = build_model(cfg, len(labels))
            matched, _ = fit(cfg, matched, Xtr, ytr, int(tr["scratch_epochs"]), lr, seed, Xin, yin)

            for name, mdl in (("main_pretrained", main), ("L5_matched", matched)):
                for k in ks:
                    ad = ad_all.groupby("sign").head(k) if k > 0 else ad_all.iloc[0:0]
                    m_k = adapt(cfg, mdl, X[ad.instance], y_all[ad.instance], seed) if k > 0 else mdl
                    lg = predict_logits(m_k, Xte)
                    logs[name] += log_rows(name, seed, held, k, te_rows, lg, labels)
                    selfcheck.setdefault(f"{name}@k{k}", []).append([int((lg.argmax(1) == yte).sum()), len(yte)])
            logs["main_inner"] += log_rows("main_inner", seed, held, 0, in_rows, predict_logits(main, Xin), labels)

            # L4: the paper's own schedule from scratch, selected on the inner signer only
            set_seed(seed)
            paper = build_model(cfg, len(labels))
            paper, _ = fit(cfg, paper, Xtr, ytr, int(tr["paper_epochs"]), lr, seed, Xin, yin)
            logs["L4_paper_scratch"] += log_rows("L4_paper_scratch", seed, held, 0, te_rows, predict_logits(paper, Xte), labels)

            # components: hands only and body only (pretrained encoder shared; listed in known_differences.md)
            for keep, name in (("hands", "L5_hands_only"), ("body", "L5_body_only")):
                Xm = lambda A: np.stack([mask_joints(a, keep) for a in A]).astype(np.float32)  # noqa: E731
                comp = copy.deepcopy(pre)
                comp.replace_head(len(labels))
                comp, _ = fit(cfg, comp, Xm(Xtr), ytr, int(tr["finetune_epochs"]), lr, seed, Xm(Xin), yin,
                              freeze_epochs=int(tr["freeze_epochs"]), lr_factor=float(tr["finetune_lr_factor"]))
                logs[name] += log_rows(name, seed, held, 0, te_rows, predict_logits(comp, Xm(Xte)), labels)
            say(f"Seed {seed}, held-out signer {held}: main k=0 accuracy {accuracy(main, Xte, yte):.2f} "
                f"(own check; the scorer makes the tables) [{time.time() - t0:.0f} s]")

    for name, rows in logs.items():
        out = write_log(rows, name, cfg)
        say(f"Wrote {out.relative_to(ROOT)} ({len(rows)} rows)")
    save_json({k: [sum(a for a, _ in v), sum(b for _, b in v)] for k, v in selfcheck.items()}, ROOT / "05_experiments" / "selfcheck.json")
    say(f"Training finished in {time.time() - t0:.0f} s. Next: python 04_src/05_tables_from_logs.py " + cfg["_config_path"])


if __name__ == "__main__":
    main()
