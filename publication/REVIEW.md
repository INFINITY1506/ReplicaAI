# Pre-submission review · ReplicaAI v0.11.0

**Working title** — Do rank agreement and passage length improve evidence retrieval on QASPER?

**Scope** — Short empirical research note on passage retrieval. The primary result is inconclusive. Keep MiniLM as the default. Avoid claims of equivalence, novelty, general scientific discovery or improved answer accuracy.

## Evidence record

The private release contains the three-page [paper](manuscript.pdf), [editable source](manuscript.html), [paired outcomes](paired.csv), [frozen plan](../discoveries/e1000000000000000000000000000001/plan.json) and [per-question evidence](../discoveries/e1000000000000000000000000000001/results.json). Print the HTML with Chromium at A4, 100% scale, background graphics on, browser headers and footers off.

- The offline verifier checks snapshot hashes, local reservation, split IDs, selection from stored scores, per-row rule replay, hit rates, MRR, paired counts, exact test and the 10,000-draw primary interval. Rank zero in the CSV means no match within five.
- Full replay additionally loads the checksum-verified QASPER archives, reconstructs development labels, evaluates all rules against cached development rankings and repeats neural retrieval on test papers. The local replay matched 888 labels, three development summaries and 408 test records. It shares the original implementation and hardware. Independent replication remains open.
- The local full suite passed all 53 tests. A separate Python 3.12 installation and Linux CI passed 52 tests and skipped one optional PyTorch shape check. CI runs the offline audit only.
- The paper uses the locally frozen primary analysis. The digest establishes consistency with this release. It cannot establish an independent registration date or exclude earlier access to public data. Pretrained model exposure to the corpus is unknown.
- The study uses QASPER v0.3. Model revisions and checksums are in setup_retrieval.py. The recorded development environment used PyTorch 2.12.0.dev20260302+cu128, CUDA and Transformers 4.57.6. Floating-point changes may affect ordering. Investigate any mismatch before making replication claims.

## Before submission or public distribution

- [ ] Obtain human author approval of the paper, code, citations and statistical interpretation. Add names, affiliations, contributions, contact, funding and conflict declarations as required by the venue.
- [ ] Review venue anonymity and AI disclosure requirements. Qwen2.5 14B proposed the three signal pairs. AI assistance also covered software development, validation and manuscript drafting. Human authors must take responsibility for the work.
- [ ] Check source and derived-data redistribution terms, including titles, identifiers, annotations and generated outputs. Choose a software license with the rights holder. No license grant is assumed here.
- [ ] Have a separate reviewer run the audit on a clean checkout. Record any numerical differences. Use fresh independent data for new confirmatory hypotheses.
- [ ] Keep the repository private through deployment. Review history and attached assets before making it public. Replace private references with a stable archival identifier if available and check the target venue's formatting and submission policy.

## Draft cover note

Dear Editors,

We present a paired study of a lightweight reranking rule for scientific passages. The selected rule corrected 20 misses and displaced 18 correct choices across 408 papers. The estimated gain was small and uncertain. The accompanying artifacts let reviewers inspect the comparison at question level, recompute the primary analysis offline and replay retrieval with the original model revisions. We hope these findings help readers assess when adding ranking signals merits a change in retrieval practice.
