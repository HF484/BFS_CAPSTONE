# Demo walkthrough

Guided tour of the running system. Prerequisites: `.env` configured
(real Gemini for live runs), then:

```bash
scripts/run_demo.sh     # API on :8000, UI on :8501
```

Open **http://localhost:8501** — the banner reads *"Synthetic data only.
Decision support for a human analyst."*

## Steps

1. **Cases** (analyst) — the case index lists seeded disputes with
   allegation type and status. `docs/screenshots/cases.png`
2. **Case detail** (analyst) — pick `BFS-FRD-1001`: complaint text,
   AI-generated intake (marked "verify against the complaint"), and the
   four-source reconciliation table with verdicts + evidence IDs.
   `docs/screenshots/case_detail.png`
3. **Investigate** (analyst) — choose a runtime and run it; the result
   shows full priority/route/status, reasons, narrative, warnings and
   the run trace (steps, tool calls, model calls with latency).
   `docs/screenshots/investigate.png`
4. **Human review** (analyst) — a freshly seeded case paused at the
   gate; approve or reject with a required rationale. The page states
   no refund/freeze/fraud decision is made.
   `docs/screenshots/human_review.png`
5. **Compare** (analyst) — runs both runtimes in comparison mode and
   shows identical business results side-by-side plus trace metrics.
   `docs/screenshots/compare.png`
6. **Audit** (analyst) — the case's full audit trail.
   `docs/screenshots/audit.png`
7. **Submit complaint** (customer) — file a dispute as the configured
   customer (transaction ID, allegation, location, complaint text).
   `docs/screenshots/submit_complaint.png`
8. **My case status** (customer) — only that customer's cases, with
   status. `docs/screenshots/my_case_status.png`

## Notes

- Analyst pages require the analyst token; customer pages the customer
  token — both come from environment variables and are never shown.
- Live investigations call real Gemini and can take 1–2 minutes.
- Screenshots were captured with headless Chromium against a freshly
  seeded database on 2026-12-22.
