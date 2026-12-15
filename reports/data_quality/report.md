# Data quality report

- **Dataset:** [Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) (license `cc-by-nc-4.0`)
- **Revision:** `ddf1c81a5475992c4fa6752bf1e8b4e31f07bbeb`, split `train` (`train.parquet`)
- **Generated:** 2026-12-15T15:19:42+00:00 by `resolve-ai-inspect`

All figures are computed from the data by `resolve_ai.data.inspection`.

## Key findings

- 61,765 records and 16 columns.
- The split stacks 3 source files: aa_dataset-tickets-multi-lang-5-2-50-version.csv (28,587 rows, 0 empty columns); dataset-tickets-german_normalized_50_5_2.csv (13,178 rows, 11 empty columns); dataset-tickets-multi-lang-4-20k.csv (20,000 rows, 1 empty columns).
- Columns missing in at least 20% of rows: answer (21.35%), type (21.34%), version (53.72%), tag_1 (21.34%), tag_2 (21.43%), tag_3 (21.71%), tag_4 (28.78%), tag_5 (55.26%), tag_6 (78.59%), tag_7 (90.34%), tag_8 (96.0%).
- Exact duplicate rows: 0. Normalised subject + body duplicates: 8,309 redundant rows in 8,308 groups.
- 0 of 8,308 duplicate groups (0.0%) disagree on a label (type 0, queue 0, priority 0).
- type: 4 classes, majority 'Incident' 40.02%, imbalance ratio 3.89, 0 classes under 1%.
- queue: 52 classes, majority 'Technical Support' 22.97%, imbalance ratio 61.68, 42 classes under 1%.
- priority: 5 classes, majority 'medium' 37.85%, imbalance ratio 13.11, 0 classes under 1%.
- 'language' is strongly associated with labels: queue V=0.479.
- 'source_file' is strongly associated with labels: queue V=0.707, priority V=0.347.
- tag_1 alone predicts type with 56.2% in-sample accuracy vs 40.02% baseline.
- 8,308 duplicate groups span more than one source file; a random split would put copies in both train and test.
- Queue tiers: non_it 48.18%, it_core 37.31%, it_adjacent 14.51%.

## 1. Structure

61,765 records × 16 columns (57.2 MB in memory).

| Column | Dtype | Non-null | Missing | Missing % | Unique |
|---|---|---|---|---|---|
| subject | str | 56,466 | 5,299 | 8.58 | 46,635 |
| body | str | 61,763 | 2 | 0.0 | 53,364 |
| answer | str | 48,576 | 13,189 | 21.35 | 40,139 |
| type | str | 48,587 | 13,178 | 21.34 | 4 |
| queue | str | 61,765 | 0 | 0.0 | 52 |
| priority | str | 61,765 | 0 | 0.0 | 5 |
| language | str | 61,765 | 0 | 0.0 | 2 |
| version | float64 | 28,587 | 33,178 | 53.72 | 3 |
| tag_1 | str | 48,587 | 13,178 | 21.34 | 211 |
| tag_2 | str | 48,528 | 13,237 | 21.43 | 350 |
| tag_3 | str | 48,356 | 13,409 | 21.71 | 591 |
| tag_4 | str | 43,990 | 17,775 | 28.78 | 831 |
| tag_5 | str | 27,636 | 34,129 | 55.26 | 956 |
| tag_6 | str | 13,225 | 48,540 | 78.59 | 920 |
| tag_7 | str | 5,968 | 55,797 | 90.34 | 755 |
| tag_8 | str | 2,472 | 59,293 | 96.0 | 512 |

## 2. Source files

| File | Rows | Languages | Version | Classes (type/queue/priority) | Empty cols |
|---|---|---|---|---|---|
| aa_dataset-tickets-multi-lang-5-2-50-version.csv | 28,587 | en: 16,338, de: 12,249 | 400: 18,599, 52: 9,119, 51: 869 | 4/10/3 | - |
| dataset-tickets-german_normalized_50_5_2.csv | 13,178 | de: 13,178 | <missing>: 13,178 | 0/42/5 | answer, type, version, tag_1, tag_2, tag_3, tag_4, tag_5, tag_6, tag_7, tag_8 |
| dataset-tickets-multi-lang-4-20k.csv | 20,000 | en: 11,923, de: 8,077 | <missing>: 20,000 | 4/10/3 | version |

## 3. Text quality

| Column | Missing | Empty | Whitespace-only | Unusable % |
|---|---|---|---|---|
| subject | 5,299 | 0 | 0 | 8.58 |
| body | 2 | 0 | 0 | 0.0 |
| answer | 13,189 | 0 | 0 | 21.35 |

## 4. Duplicates

Normalisation: case-folded, whitespace collapsed; missing subject treated as ''.

| Check | Redundant rows | Rows in groups | Groups | Redundant % |
|---|---|---|---|---|
| exact_rows | 0 | 0 | 0 | 0.0 |
| subject_body_exact | 8,306 | 16,612 | 8,306 | 13.45 |
| subject_body_normalised | 8,309 | 16,617 | 8,308 | 13.45 |
| body_normalised | 8,418 | 16,817 | 8,399 | 13.63 |

### Conflicting labels among duplicates

8,308 groups of normalised subject + body duplicates.

| Label | Conflicting groups | Rows in them | % of groups |
|---|---|---|---|
| type | 0 | 0 | 0.0 |
| queue | 0 | 0 | 0.0 |
| priority | 0 | 0 | 0.0 |
| any | 0 | 0 | 0.0 |

## 5. Distributions

### Scope: all (61,765 records)

**language** (2 classes, 0 missing)

| Value | Count | % |
|---|---|---|
| de | 33,504 | 54.24 |
| en | 28,261 | 45.76 |

**type** (4 classes, 13,178 missing)

| Value | Count | % |
|---|---|---|
| Incident | 19,444 | 31.48 |
| Request | 13,950 | 22.59 |
| <missing> | 13,178 | 21.34 |
| Problem | 10,196 | 16.51 |
| Change | 4,997 | 8.09 |

**queue** (52 classes, 0 missing)

| Value | Count | % |
|---|---|---|
| Technical Support | 14,186 | 22.97 |
| Product Support | 8,960 | 14.51 |
| Customer Service | 7,420 | 12.01 |
| IT Support | 5,725 | 9.27 |
| Billing and Payments | 4,874 | 7.89 |
| Returns and Exchanges | 2,438 | 3.95 |
| Service Outages and Maintenance | 1,912 | 3.1 |
| Sales and Pre-Sales | 1,490 | 2.41 |
| Human Resources | 914 | 1.48 |
| General Inquiry | 668 | 1.08 |
| Pets & Animals/Pet Services | 386 | 0.62 |
| News | 383 | 0.62 |
| IT & Technology/Security Operations | 365 | 0.59 |
| Autos & Vehicles/Sales | 364 | 0.59 |
| Health/Medical Services | 362 | 0.59 |
*37 more values in report.json.*

**priority** (5 classes, 0 missing)

| Value | Count | % |
|---|---|---|
| medium | 23,378 | 37.85 |
| high | 21,925 | 35.5 |
| low | 12,765 | 20.67 |
| critical | 1,914 | 3.1 |
| very_low | 1,783 | 2.89 |

**version** (3 classes, 33,178 missing)

| Value | Count | % |
|---|---|---|
| <missing> | 33,178 | 53.72 |
| 400 | 18,599 | 30.11 |
| 52 | 9,119 | 14.76 |
| 51 | 869 | 1.41 |

### Scope: en (28,261 records)

**language** (1 classes, 0 missing)

| Value | Count | % |
|---|---|---|
| en | 28,261 | 100.0 |

**type** (4 classes, 0 missing)

| Value | Count | % |
|---|---|---|
| Incident | 11,213 | 39.68 |
| Request | 8,163 | 28.88 |
| Problem | 5,895 | 20.86 |
| Change | 2,990 | 10.58 |

**queue** (10 classes, 0 missing)

| Value | Count | % |
|---|---|---|
| Technical Support | 8,149 | 28.83 |
| Product Support | 5,305 | 18.77 |
| Customer Service | 4,269 | 15.11 |
| IT Support | 3,333 | 11.79 |
| Billing and Payments | 2,897 | 10.25 |
| Returns and Exchanges | 1,402 | 4.96 |
| Service Outages and Maintenance | 1,106 | 3.91 |
| Sales and Pre-Sales | 843 | 2.98 |
| Human Resources | 553 | 1.96 |
| General Inquiry | 404 | 1.43 |

**priority** (3 classes, 0 missing)

| Value | Count | % |
|---|---|---|
| medium | 11,570 | 40.94 |
| high | 10,917 | 38.63 |
| low | 5,774 | 20.43 |

**version** (3 classes, 11,923 missing)

| Value | Count | % |
|---|---|---|
| <missing> | 11,923 | 42.19 |
| 400 | 10,441 | 36.94 |
| 52 | 5,346 | 18.92 |
| 51 | 551 | 1.95 |

## 6. Tags

- 2,150 unique tags, 238,762 assignments; 13,178 tickets have no tags.
- Tags used once: 1,098; used under 10 times: 1,770.
- Case-variant groups: 27; tags with surrounding whitespace: 1.
- Fill rate by column (%): tag_1: 78.66, tag_2: 78.57, tag_3: 78.29, tag_4: 71.22, tag_5: 44.74, tag_6: 21.41, tag_7: 9.66, tag_8: 4.0.
- Case-variant examples: API / Api; Cost Analysis / Cost analysis; CyberAttack / Cyberattack; Data Breach / Data breach; Data Inconsistency / Data inconsistency.

| Tag | Tickets | % of tickets |
|---|---|---|
| Tech Support | 24,556 | 39.76 |
| IT | 24,327 | 39.39 |
| Performance | 20,003 | 32.39 |
| Feedback | 14,704 | 23.81 |
| Bug | 14,063 | 22.77 |
| Documentation | 13,222 | 21.41 |
| Security | 11,789 | 19.09 |
| Feature | 10,129 | 16.4 |
| Disruption | 7,105 | 11.5 |
| Outage | 6,262 | 10.14 |
| Technical | 5,805 | 9.4 |
| Network | 5,583 | 9.04 |
| Product | 5,100 | 8.26 |
| Resolution | 4,174 | 6.76 |
| Sales | 3,959 | 6.41 |

## 7. Class imbalance

Scope: **all**

| Label | Classes | Majority | Minority | Ratio | Norm. entropy | <1% classes |
|---|---|---|---|---|---|---|
| type | 4 | Incident (19,444) | Change (4,997) | 3.89 | 0.928 | 0 |
| queue | 52 | Technical Support (14,186) | Real Estate (230) | 61.68 | 0.723 | 42 |
| priority | 5 | medium (23,378) | very_low (1,783) | 13.11 | 0.79 | 0 |

Scope: **en**

| Label | Classes | Majority | Minority | Ratio | Norm. entropy | <1% classes |
|---|---|---|---|---|---|---|
| type | 4 | Incident (11,213) | Change (2,990) | 3.75 | 0.931 | 0 |
| queue | 10 | Technical Support (8,149) | General Inquiry (404) | 20.17 | 0.852 | 0 |
| priority | 3 | medium (11,570) | low (5,774) | 2.0 | 0.963 | 0 |

## 8. Text lengths

| Column | Unit | Count | Mean | p5 | Median | p95 | p99 | Max |
|---|---|---|---|---|---|---|---|---|
| subject | chars | 56,466 | 47.4 | 22.0 | 45.0 | 80.0 | 101.0 | 675 |
| subject | words | 56,466 | 5.5 | 3.0 | 5.0 | 9.0 | 12.0 | 77 |
| body | chars | 61,763 | 419.2 | 80.0 | 415.0 | 759.0 | 947.4 | 2,259 |
| body | words | 61,763 | 57.4 | 11.0 | 57.0 | 102.0 | 138.0 | 281 |
| answer | chars | 48,576 | 395.7 | 111.0 | 389.0 | 716.0 | 896.0 | 1,779 |
| answer | words | 48,576 | 58.5 | 16.0 | 58.0 | 100.0 | 134.0 | 226 |

Texts under 5 words: subject 19,074, body 413, answer 231.

## 9. Potential data leakage

- **answer**: 48,576 rows (78.65%). Answers are written after resolution; they must not be triage inputs.
- **tags → type**: tag_1 lookup 56.2% vs baseline 40.02% (in-sample); 5 tags with ≥50 tickets are ≥90% one type: Pricing → Request (99.05%), Discount → Request (100.0%), Inquiry → Request (93.64%), Upgrade → Change (92.86%), Promotion → Request (98.63%).
- **tags → queue**: tag_1 lookup 36.91% vs baseline 29.2% (in-sample); 7 tags with ≥50 tickets are ≥90% one queue: Billing → Billing and Payments (96.62%), Payment → Billing and Payments (99.34%), Refund → Billing and Payments (96.6%), Subscription → Billing and Payments (95.63%), Discount → Billing and Payments (97.53%).
- **tags → priority**: tag_1 lookup 44.65% vs baseline 40.46% (in-sample); 0 tags with ≥50 tickets are ≥90% one priority.
- **type named in subject/body**: 15.38% of labelled rows.
- **queue named in subject/body**: 0.49% of labelled rows.
- **priority named in subject/body**: 0.52% of labelled rows.
  (Whole-word match of the label value. Everyday words such as 'change' or 'request' inflate this, so read it as an upper bound.)
- **Split contamination**: rows in duplicate groups: 16,617; groups spanning multiple languages: 1; groups spanning multiple source files: 8,308.

Cramér's V between metadata and labels (≥0.3 is strong):

| Metadata | type | queue | priority |
|---|---|---|---|
| language | 0.014 | 0.479 | 0.234 |
| version | 0.013 | 0.28 | 0.137 |
| source_file | 0.004 | 0.707 | 0.347 |

## 10. Domain relevance (IT support)

Method: queue tiers from configs/inspection.toml; keyword hits in subject + body.

| Tier | Rows | % |
|---|---|---|
| non_it | 29,760 | 48.18 |
| it_core | 23,045 | 37.31 |
| it_adjacent | 8,960 | 14.51 |

- it_core: IT & Technology/Hardware Support, IT & Technology/Network Infrastructure, IT & Technology/Security Operations, IT & Technology/Software Development, IT Support, Service Outages and Maintenance, Technical Support
- it_adjacent: Product Support

IT keyword hit rate: 55.16% overall; by tier: it_core: 69.87, non_it: 44.18, it_adjacent: 53.81.

| Queue | Tier | Rows | Keyword hit % |
|---|---|---|---|
| Technical Support | it_core | 14,186 | 70.87 |
| Product Support | it_adjacent | 8,960 | 53.81 |
| Customer Service | non_it | 7,420 | 49.06 |
| IT Support | it_core | 5,725 | 67.91 |
| Billing and Payments | non_it | 4,874 | 37.48 |
| Returns and Exchanges | non_it | 2,438 | 49.71 |
| Service Outages and Maintenance | it_core | 1,912 | 72.86 |
| Sales and Pre-Sales | non_it | 1,490 | 43.83 |
| Human Resources | non_it | 914 | 61.05 |
| General Inquiry | non_it | 668 | 42.81 |
| Pets & Animals/Pet Services | non_it | 386 | 37.56 |
| News | non_it | 383 | 42.56 |
| IT & Technology/Security Operations | it_core | 365 | 31.51 |
| Autos & Vehicles/Sales | non_it | 364 | 34.89 |
| Health/Medical Services | non_it | 362 | 47.24 |
