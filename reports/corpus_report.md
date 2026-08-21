# Corpus Report (Phase 2)

## Status

**No user-provided real corpus was available.** Pipeline validated on **synthetic** ZH/EN/code/technical documents.

Synthetic data path: `data/synthetic/raw/` → `data/processed/`

## Sources / licenses

| Source | Language | Category | License | Redistributable | Notes |
|--------|----------|----------|---------|-----------------|-------|
| chinese_general | zh | general | synthetic-cc0 | yes | Generated locally |
| english_general | en | general | synthetic-cc0 | yes | Generated locally |
| code | code | code | synthetic-cc0 | yes | Python/C++ snippets |
| technical_documents | mixed | technical | synthetic-cc0 | yes | Technical prose |

Manifest hash: `9ccfb97eaf29201c3c467b01f0928f3c7c37fe0734472a1976e74fd8f0be7fec`

## Pipeline stats

| Stage | Count |
|-------|------:|
| Normalized docs | 2400 |
| After quality filter | 2400 |
| Exact duplicates removed | 11 |
| Near duplicates removed | 278 |
| Kept after dedup | 2111 |
| Train docs | 2071 |
| Validation docs | 13 |
| Test docs | 27 |
| Contamination pairs (train↔val) | **0** |
| Privacy hits (all categories) | 0 |

Filter reject counts: none (synthetic docs passed default rules with `min_chars=16`).

Packed smoke train tokens: **36,586** (not ≥100M).

## Target mixture (config)

```yaml
chinese_general: 0.40
english_general: 0.30
code: 0.20
technical_documents: 0.10
```

Actual available docs after dedup are synthetic and small; **do not treat observed ratios as a real pretraining mix**.
