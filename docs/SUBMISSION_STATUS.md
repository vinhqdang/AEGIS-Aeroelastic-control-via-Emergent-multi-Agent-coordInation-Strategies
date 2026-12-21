# Manuscript submission status

Manuscript: "Closed-Form Energy-Based Credit Assignment for Multi-Agent
Reinforcement Learning Control of Distributed Flutter Suppression"
(previously "Physics-Exact Credit Assignment for Multi-Agent Flutter Suppression")

## Current status

**Array (Elsevier), ARRAY-D-26-05954: revision R1 submitted 2026-12-21
after major revision (Reviewers 2, 3, 5, 6). Awaiting decision.**

Revision R1 as submitted (commit `25d9553` on `main`):
- Corresponding author changed to Minh Ngoc Dinh (minh.dinh@maeducation.com);
  Quang-Vinh Dang is the submitting author. The change was stated to the
  editor in the "Respond to Reviewers" box.
- Uploaded: revised manuscript (`paper/array.pdf`, 57 pp.), marked-changes
  manuscript and supplement against the original submission
  (`paper/array_marked_changes.pdf`, `paper/array_supplemental_marked_changes.pdf`,
  built by `scripts/make_marked_changes.sh`), supplement, response letter,
  highlights, cover letter, and a flat LaTeX source (single `array.tex` with
  tables and bibliography inlined, figures as PNG; the system rejects zip
  files with subfolders).
- A plain-text reply was also posted to each reviewer's comment box.
- Main additions beyond the first revision draft: all reward variants trained
  directly on the linearised UVLM plant and design A re-tuned on it
  (Section 5.9, `scripts/train_uvlm_agents.py`, `scripts/structured_uvlm_retune.py`,
  `scripts/run_uvlm_trained_eval.py`, `scripts/uvlm_trained_stats.py`).
- Code tag `array-revision-1` is cited in the paper and response but was not
  on GitHub at submission; it has to be created on GitHub pointing at
  `25d9553` (tag pushes are refused from the automated session).

Revision package (all in `paper/`): `array.tex`/`.pdf` (revised manuscript),
`array_supplemental.tex`/`.pdf`, `response_to_reviewers.tex`/`.pdf`
(point-by-point response), `highlights.tex`/`.pdf`, `cover_letter.txt`/`.pdf`.
Revision data: `results/revision_runs/` (290 run files), statistics and
tables in `paper/revision/`, produced by `scripts/revision_stats.py`,
`scripts/revision_main_table.py`, `scripts/objective_matched_dlqg.py`,
`scripts/linearized_stability.py`, `scripts/robustness_revision.py`,
`scripts/phase_function_analysis.py`, `scripts/credit_sensitivity_structured.py`
and `scripts/revision_learning_curves.py`. Code tag cited in the paper:
`array-revision-1`.

Original submission: 2026-09-12.

Submitted as an Article Transfer Service transfer from JSV-D-26-02695, with
the full four-author byline restored (Quang-Vinh Dang, Hai Dang Nguyen,
Ngoc Minh La, Minh Ngoc Dinh). Manuscript source: `paper/array.tex`.

Outstanding item on the author side: the Authorship Change Request form and
written confirmation from all four authors, required by Array's editorial
policy since the three prior submissions listed Quang-Vinh Dang alone.

## History

| Venue | Outcome |
|---|---|
| Control Engineering Practice | Submitted; not accepted (no rejection letter retained) |
| Results in Engineering | Desk-rejected |
| Journal of Fluids and Structures | Desk-rejected |
| Journal of Guidance, Control, and Dynamics (AIAA) | Desk-rejected 2026-09-05 — outside scope, insufficiently narrow to guidance/control/flight-control |
| AIAA Journal | Desk-rejected 2026-09-09 — outside scope, too applied for a fundamentals/methods journal |
| Journal of Sound and Vibration (Elsevier) | Desk-rejected 2026-09-12 — outside scope; suggested a control journal or aircraft specialist journal |
| **Array (Elsevier)** | **Submitted 2026-09-12 via Article Transfer Service from JSV; major revision; R1 submitted 2026-12-21** |

Read together, the three most recent rejections agree on what the paper
actually is: a multi-agent RL/credit-assignment method validated on an
aeroelastic control problem, not a contribution to guidance-and-control,
aerospace fundamentals, or vibration phenomena in their own right. Array's
scope (AI/ML/robotics, control and signal processing, interdisciplinary
applications) was chosen on that basis.
