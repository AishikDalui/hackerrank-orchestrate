# Evaluation and Operational Report

## Measured quality on labelled samples

The GPT-4o strategy was evaluated on all 20 rows in `dataset/sample_claims.csv`.
Local retrieval and the persistent cache were disabled during this evaluation to
prevent a labelled row from retrieving itself.

| Field | Result |
|---|---:|
| Claim status accuracy | 85.0% (17/20) |
| Issue type accuracy | 85.0% (17/20) |
| Object part accuracy | 100.0% (20/20) |
| Evidence-standard accuracy | 100.0% (20/20) |
| Valid-image accuracy | 100.0% (20/20) |
| Severity accuracy | 85.0% (17/20) |
| Risk flags mean F1 | 88.29% |
| Supporting image IDs mean F1 | 96.67% |

Detailed row-level mismatches are saved in `evaluation_metrics.json`.

## Strategy comparison

### Strategy A: VLM-only

Every row is sent to GPT-4o with the claim conversation, all submitted images,
relevant evidence requirements, user history, strict allowed values, and text-only
calibration examples. This produced the measured sample accuracy above and remains
the fallback for novel claims.

### Strategy B: hybrid local-first routing (selected)

The final system checks three routes in order:

1. An exact SQLite cache keyed by normalized claim text, risk context, object type,
   and exact image bytes.
2. A dependency-free local nearest-neighbour gate combining TF-IDF-like word and
   character features with perceptual image hashes. Reuse requires text similarity
   >= 0.88, image similarity >= 0.95, combined similarity >= 0.92, and neighbour
   margin >= 0.04.
3. GPT-4o for every uncertain or novel case.

On the 44 novel test claims, the local similarity gate accepted 0 rows and rejected
44. This is the desired conservative behavior because the test images were not true
near-duplicates of the labelled image database. After the initial VLM run populated
SQLite, an identical 44-row rerun used 44 cache hits, 0 API calls, completed in 0.1s,
and produced a byte-identical CSV. Offline unit tests also verify exact-neighbour
acceptance, cache round trips, and that a second identical claim skips the API.

## Operational analysis

| Run | Calls | Images | Input tokens | Output tokens | Runtime | Estimated cost |
|---|---:|---:|---:|---:|---:|---:|
| Sample evaluation | 20 | 29 | 129,466 | 2,591 | not recorded | $0.3496 |
| Test, first pass | 44 | 82 | 293,543 | 5,778 | 547.9s | $0.7916 |
| Test, exact-cache rerun | 0 | 0 sent | 0 | 0 | 0.1s | $0.0000 |

Cost uses the tracker's explicit pricing assumption of $2.50 per million input
tokens and $10.00 per million output tokens. Image token usage is included in API
input-token totals.

Processing is sequential to bound memory and request concurrency. The first test
run encountered RPM/TPM 429 responses after bursts; the OpenAI SDK honored server
retry intervals and all 44 calls eventually succeeded. The application also has
three outer retries with exponential backoff for rate limits, timeouts, connection
errors, and 5xx responses. Successful rows are committed to SQLite immediately, so
restarting a partially completed run avoids paying for completed rows again.

Images are resized to a maximum 1024-pixel dimension and JPEG-compressed before
upload. The system does not batch unrelated claims because each claim has distinct
images, user context, and evidence rules. For a stricter account limit, increase
`REQUEST_DELAY` in `config.py`; cache and local routes never incur that delay.

## Final verification

- `dataset/output.csv` contains 44 data rows and all 14 required columns in order.
- Original input fields match `dataset/claims.csv` exactly.
- Every enum, boolean, risk flag, and supporting image ID is valid.
- No system-error fallback rows are present.
- Final status distribution: 20 supported, 19 contradicted, and 5 not enough information.
