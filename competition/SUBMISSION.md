# What a longer circuit proof reveals

At 4,096 tokens, the base Muse Glimmer model gives the right verdict on 96% of test circuits. Our trained model gives it on 73.33%. Yet the share with a fully checked proof rises from 22.67% to 44.67%, and the average response shrinks from 2,193 to 972 tokens. The earlier 49-point verdict gain at 1,600 tokens mostly reflects the base model running out of room. Across 450 test circuits, it got 96/98 parseable verdicts right. Pooling test and extrapolation gives 113/115 across 720 circuits.

**Team lead:** @queelius · **Track:** ft-meta · **Model:** `meta-models/Muse-Glimmer-30B` · **Public fork branch for final submission:** `queelius/halo:work`

## How training changed the proofs

We built integration problems and faulty circuits backward from known answers. Muse Glimmer wrote forward solutions, which we checked by symbolic differentiation or gate simulation. In an early training set the answer leaked into the hidden reasoning channel on every test circuit we inspected. We removed those hints from the training traces, kept natural-length explanations and added 499 general replay turns from UltraChat. This produced the supervised model, Arm 2 v3.

For Arm 3c, we let that model generate up to 3,072 tokens per rollout. The reward gives more credit for a correct verdict with valid elimination steps, and full credit for a complete certificate. Filtering left 373 distinct groups. Resampling them for balance yielded 616 training rows. Reported seed-42 OOD scores informed our choice of checkpoint 30. We reserved the fresh seed 999 for evaluation after selection.

## What generalized

Across seeds 42, 137 and 2026, combined strict accuracy rose from 296/876 (33.79%) to 543/876 (61.99%) at 1,600 tokens. Each run used the same 142 integrals and 150 newly generated circuits. The circuit strict rate reached 44.00%, compared with 41.33% after supervised training and 37.33% for our shorter-rollout GRPO baseline, Arm 3b. Arm 3b still scored higher on OOD calculus (82.16% versus 80.98%).

On fresh circuits, Arm 3c improved on base but trailed supervised training in strict accuracy (26.67% versus 36.67%). Fresh calculus also trailed base, and general sanity fell four points to 140/150. These checks limit what we can infer about general reasoning from the original benchmark.

## Reproduction and credit

Run the following in the submission checkout on one H200 in Halo’s `vllm-0.32.0-1.3.0` image for the champion side of the three-seed comparison. The manifest gives the pinned base model and a separate seed-42 smoke command.

```bash
python rpsdg/scripts/eval_vllm.py --model queelius/muse-glimmer-30b-self-rpsdg-grpo --revision 1c1abc77de7df45dca2575f3cd9d13487dc51ae6 --split all --seeds 42,137,2026 --output /tmp/rpsdg_champion.json
```

The four training steps in `finetune.command` train the SFT adapter, merge checkpoint 142, run Halo offline GRPO for 60 steps, then merge checkpoint 30 into the SFT weights. Both merges write under `/tmp/rpsdg_outputs`. We used Modal for compute, OpenRouter for the comparison panel, and prepared the Lovable trace explorer. The prior reverse-process work introduced the calculus split and circuit formulation. This entry uses Meta’s model, Halo, SymPy and UltraChat. [Prior work, concept DOI](https://doi.org/10.5281/zenodo.24990069)

## Acknowledgment

- Rules read and accepted by: @queelius, 2026-12-10
