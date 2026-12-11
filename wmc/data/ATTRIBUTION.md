# Data Attribution & Provenance (`wmc/data/`)

## `loghub_ood_16.jsonl` (Loghub research and academic use)

Derived deterministically (frozen seed `20261209`) from the official 2,000-line benchmark samples of **Loghub** ([logpai/loghub](https://github.com/logpai/loghub)):
- Systems included: `Apache`, `HDFS`, `OpenSSH`, `Linux`, `Spark`, `Zookeeper`, `BGL`, `HealthApp`
- Ground-truth `Content` payloads taken verbatim from the official `*_2k.log_structured.csv` annotations.
- Reference: Jieming Zhu, Shilin He, Pinjia He, Jinyang Liu, Michael R. Lyu, *"Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics,"* ISSRE 2023 (https://github.com/logpai/loghub).

The research and academic use terms cover both the verbatim log lines and their annotations. Code license declarations apply separately. The upstream [license notice](https://github.com/logpai/loghub/blob/dd61d0952749ee7963bde24220d1be5ede023033/LICENSE) follows.

```text
LICENSE OF LOGHUB

The datasets are freely available for research or academic work, subject to
the following condition: For any usage or distribution of the loghub datasets,
please refer to the loghub repository URL (https://github.com/logpai/loghub)
and cite the following loghub paper where applicable.

Jieming Zhu, Shilin He, Pinjia He, Jinyang Liu, Michael R. Lyu. Loghub: A Large
Collection of System Log Datasets for AI-driven Log Analytics. In ISSRE, 2023.

The above license notice shall be included in all copies of the datasets.
```

## Procedural Multi-Layout Archives (`wmc/generator.py`)

All synthetic multi-layout training, GRPO, validation, and `--split fresh` evaluation archives are generated procedurally on the fly using 100% synthetic vocabularies and RFC-2606 `.invalid` decoy PII tokens (`@corp.invalid`, `000-00-XXXX`, `ACCT-XXXX`, `TOK_SYNTH_...`) — zero third-party or personal user data.

## Held-Out Benchmark Splits (`mixed_fresh`, `paired_rare_middle`, `ood_boilerplate`)

Hosted cleanly in our public HuggingFace dataset repo (`queelius/what-must-cross-halo`, Apache-2.0) and loaded token-free at evaluation time (with automatic local fallback when `--data-dir` is supplied). Derived from the `what-must-cross` benchmark suite (built on public NLP corpora: BGL, CVE, DBpedia, Emotion, Jailbreak, Phishing; `security_material: null`, zero personal PII).
