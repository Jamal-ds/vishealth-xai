# Proposed human-centred visualization evaluation (not conducted)

Research question: Does a signed attribution bar chart paired with explicit baseline and model context improve explanation interpretation relative to a feature importance chart alone?

Design: within-subject, counterbalanced comparison with fictional profiles and matched tasks. Condition A: global importance only; condition B: signed local contributions plus baseline context; condition C: signed local contributions and global view. Predefine recruitment criteria, accessibility checks, hypotheses, sample-size planning and analysis before recruitment. Seek institutional ethics review where applicable and obtain informed consent.

Tasks: identify the model output direction, identify the largest signed contribution, distinguish model association from causation, compare subgroup errors, and identify uncertainty limitations. Assess answer accuracy, response time, confidence, and perceived workload. Record whether participants confuse attribution magnitude with causal effect.

Analysis: report paired differences with uncertainty intervals, errors by condition, and qualitative observations; include order effects and missing responses. Do not claim results without conducting the experiment.

Accessibility: test colour contrast, keyboard navigation, readable axis labels, and text equivalents. Use signs and labels, not colour alone. Report limitations of the interface and participant sample.

No participants were recruited and no user-study findings are claimed.

## Implemented demonstration workflow (v2)

Run `streamlit run study_app.py` locally. An anonymous session code and one of four encoding/profile orders are assigned; the pilot does not transmit responses automatically. Participants compare signed bars and lollipops on two different fictional profiles, with randomized encoding/profile order. Tasks identify the largest positive and most negative feature contribution and distinguish model association from causation. Responses record accuracy, confidence (1–5), and elapsed task time (includes interaction overhead). At completion the session can be exported to CSV or cleared.

This software is a demonstration and requires institutional ethics review or determination, consent materials, recruitment criteria, sample-size justification and accessibility testing before actual participant data collection. The random assignment is not guaranteed balanced in small samples; use a controlled allocation schedule and record order for a formal study. Profile difficulty may differ: counterbalance and pilot task equivalence.

Pre-specify primary outcome as proportion of correct responses to the two attribution tasks, and secondary outcomes as causal-interpretation accuracy, task time and confidence. Analyse paired within-person differences with uncertainty intervals, consider profile and order effects, and report missing data. Do not pool pilot development interactions with participant data. No human study has been conducted.
