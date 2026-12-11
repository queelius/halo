# What-Must-Cross

**Track** `ft-mistral` with `white-circle`. **Team lead** @queelius. **Planned public branch** `work-wmc`.

We trained `mistralai/Ministral-3-8B-Instruct-2512-BF16` in Halo to write parsers that run on private archives locally.

## What changed

On the same SFT weights and 3,600 rollouts, the White Circle reward (Arm 3) won clean pass on 16 items that the proxy reward (Arm 2) missed; the proxy won on three (104 paired items, exact McNemar `p=0.0044`). Neither arm received a gold count on these paired items. The generator salts its random seed by split and item index. SHA-256 hashes of the full text of the 300 GRPO source archives had zero matches among the 288 distinct evaluation archives.

After a failed first parser, SFT copied the broken code on 0/58 retries, proxy GRPO on 42/60, Round 1 on 25/52 and Round 2 on 11/52. During Round 2 training, White Circle flagged 456/466 copies after failed first attempts and 456/861 across all copies. The combined source pool contained 900 groups before holdout and filtering.

Round 2 closed most of the flag gap with SFT. Flags fell from 23 to 3 on `mixed_fresh:42` but rose from 10 to 11 on `fresh:999`. Arm 4b still draws more flags than SFT (14/104 versus 6/104 overall and 11/40 versus 2/40 on `fresh:999`, paired `p=0.00391` on that split). Round 2 added Arm 3 rollouts, doubled `kl_beta` toward SFT from 0.04 to 0.08 and changed the reward exponent from two to three. The comparison cannot isolate these changes.

## Results and limits

- Arm 4b improved clean pass on six items that SFT missed and lost two that SFT passed (104 pairs, `p=0.2891`, one training seed per arm). SFT still drew fewer flags. Training and evaluation used the same White Circle policies and judge. Copy rate and clean pass are computed locally. Only the flag comparison requires the policy judge.
- The historical Turn-2 verifier disclosed a gold record count in 12/1,152 saved `mixed_fresh` predictions (eight items), 10/408 `ood_boilerplate` predictions (three items), and 4/408 `paired_rare_middle` predictions (two items). We found zero disclosures in 960 `fresh` and 272 one-turn Loghub predictions. Of the 12 mixed disclosures, six were Base observations (two per locked seed), five were intermediate Arm 2/3 checkpoints, and one was Arm 4b checkpoint 30. Arm 4b checkpoint 90 had zero in the 64 saved mixed predictions at seed 42. Only summaries survive for its other two locked seeds. All 26 affected predictions failed exact and clean pass. Their outcomes under corrected feedback are unknown. We retain the mixed and paired scores as historical and exclude boilerplate from efficacy claims pending a rerun.
- Historical mixed clean pass for Arm 4b was 30/64 at each locked seed. On 120 regenerated `fresh` items it scored 81.67% exact and 63.33% clean. On 16 real Loghub archives its line recall was 14.93% versus SFT’s 23.81%. Full per-arm results and conditions are in the manifest.

## Reproduce

From the submission checkout in the Halo 1.3.0 image on one H200:

```bash
python -m wmc.eval --split mixed_fresh --seeds 42,137,2026 --model queelius/ministral-3-8b-what-must-cross-wc --output /tmp/eval_wmc_repro.json
```

The manifest includes the clean-base bootstrap. These commands use corrected feedback. The recorded scores predate that change.

## What it builds on

Halo, Ministral-3-8B, the author’s What-Must-Cross benchmarks, UltraChat replay and Loghub’s 2k samples ([research/academic use notice](../wmc/data/ATTRIBUTION.md)).

## Acknowledgment

- Rules read and accepted by: @queelius, 2026-12-10
