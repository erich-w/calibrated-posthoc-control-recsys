# Positioning Table: STEER-P1 vs. Related Controllable-Recommendation Work

Verification method: CTRL-Rec and "Give Users the Wheel" (DPR) were read directly from their
arXiv PDFs (full text, not just abstracts). StyleCSR (IJCNN 2025) is closed-access with no
open-access copy anywhere (confirmed via Unpaywall: `is_oa: false`, `has_repository_copy: false`,
`oa_locations: []`; also tried IEEE Xplore direct, ResearchGate, Semantic Scholar API, and the
IJCNN special-session listing — all blocked or empty). Only its title/venue/authors and a
Google-indexed abstract snippet from the IEEE Xplore page could be verified. Fields that could not
be confirmed for StyleCSR are marked **NOT VERIFIED — abstract only**, not guessed.

| | **CTRL-Rec** (arXiv:2510.12742) | **StyleCSR** (IJCNN 2025, DOI 10.1109/IJCNN64981.2025.11229221) | **"Give Users the Wheel" / DPR** (arXiv:2602.18929) | **STEER-P1 (this project)** |
|---|---|---|---|---|
| **Paper / venue** | Carroll, Foote, Feng, Williams, Dragan, Knox, Milli. "CTRL-Rec: Controlling Recommender Systems With Natural Language." arXiv preprint, Oct 2025. | Wen, Shen, Zhu, Wei, Shen, Sun (Tongji Univ.). "StyleCSR: Style-controllable Sequential Recommendation with Prompt Tuning." IJCNN 2025. | Lyu, Luo, Zhang, Hou, Wu, Tang, Liu, Guo, He. "Give Users the Wheel: Towards Promptable Recommendation Paradigm" (proposes **DPR**, Decoupled Promptable Sequential Recommendation). arXiv preprint, Mar 2026. | Control-token SASRec, CFG-style steering |
| **Control interface** | Free-form natural-language request (e.g. *"I want posts that teach me something,"* *"never show me angry content"*). Distilled at train time into an LLM-embedding scoring function; only 1 LLM embedding call/request at inference. | NOT VERIFIED — abstract states users give natural-language "instructions" (e.g. about popularity/similarity of results) that are mapped to prompts and fused with the behavior sequence via prompt tuning; no further detail accessible. | Natural-language prompt, but internally reduced to a **discrete binary indicator** c ∈ {+, −} (positive desire vs. negative constraint) via a zero-shot BART-large-mnli classifier before being fused. | A single categorical control token (genre) prepended/injected into the sequence; no NL layer. |
| **Control granularity** | Arbitrary compositional NL (can implicitly combine multiple attributes/logic in one request); output is a continuous scalar match score, but the *blend weight* `w_control` (Eq. 2, linear interpolation between base engagement score and stated-preference score) is fixed at 0.995 in all reported experiments — never varied. | NOT VERIFIED — abstract implies control over result-distribution properties (popularity, similarity) but doesn't specify single- vs multi-attribute or continuous vs discrete. | Effectively **single-attribute, discrete** in practice: one target genre to amplify (positive) or one to suppress (negative) per instance, despite NL surface form. | Single categorical attribute (genre); the CFG weight `w` is **continuous and swept** across a range at inference. |
| **Where control enters the pipeline** | **Ranking/scoring stage**: `score = score_base(u,i) + w_control · v(u,i,r)`, a linear combination of two independently computed scores (engagement signal + LLM-distilled request-compatibility signal). Not a generative/decoding-time mechanism. | NOT VERIFIED — abstract suggests prompts are "fused with user historical behavior sequences," consistent with input/representation-level fusion, but stage is not confirmed. | **Retrieval/representation stage**: a Mixture-of-Experts cross-attention "Fusion module" modulates the user's latent representation h_u before it is dot-producted against item embeddings for scoring. Representation-level fusion, not logit-level. | **Inference-time logit/decoding stage**: classifier-free-guidance-style extrapolation between conditioned and null-conditioned forward passes of the *same* generative SASRec model — no auxiliary scoring network or fusion module. |
| **Evaluation type** | (a) Large-scale "reachability" experiment on MovieLens (cosine-similarity distance reduction, % overlap); (b) human study, n=19 real Letterboxd users, Likert-scale + behavioral (watched/liked) measures, qualitative interviews. No offline HR/NDCG reported as the primary metric; no LLM-as-judge at evaluation time (LLMs used only to generate training data). | NOT VERIFIED — no accessible detail on evaluation protocol. | Offline HR/NDCG/Recall on standard splits; comparison against LLM-based recommenders/rerankers (Qwen2.5-7B, Llama-2-7b, DeepSeek-V3, GPT-5.2, RecGPT-7B); plus an LLM-as-a-Judge protocol (DeepSeek-V3-simulated users, separate LLM judge scoring 1–10 on Intent Fulfillment / History Alignment / Overall). No human user study. | Offline HR/NDCG plus explicit control-satisfaction metric, swept against `w`. |
| **Datasets** | MovieLens-32M (training: 220k simulated preferences, ~87k movies) + Letterboxd (human study). | NOT VERIFIED. | MovieLens-1M and MIND (with SASRec/GRU4Rec backbones). | (project's own datasets — not covered by this search) |
| **Reports an accuracy-vs-control tradeoff frontier (continuous sweep)?** | **No.** `w_control` is a continuous interpolation coefficient that *could* be swept, but every experiment fixes it at 0.995; no curve of accuracy/engagement vs. control strength is plotted. | **Cannot verify** — abstract gives no indication either way; full text inaccessible. | **No.** All ablations are discrete (3-stage vs 2-stage training, two-tower vs single-tower architecture, positive-only vs negative-only loss) — no continuous control-strength parameter is swept, no Pareto/tradeoff curve is shown. | **Yes — this is the core contribution.** A continuous CFG weight `w` is swept and the resulting accuracy-vs-control-satisfaction frontier is the paper's central plot. |

## Synthesis

All three related papers put a **continuous-looking control signal** somewhere in their pipeline
(CTRL-Rec's `w_control` blend coefficient, StyleCSR's prompt-tuned style fusion, DPR's fused latent
representation), but none of them **sweep** that signal and report the resulting accuracy-vs-control
frontier as an experimental artifact — CTRL-Rec fixes its blend weight at a single value (0.995) for
every reported result, and DPR's ablations are all discrete on/off architectural choices, not a
continuous knob. Architecturally, both confirmed papers inject control by combining or fusing two
separately-computed representations/scores (a linear score blend for CTRL-Rec; a cross-attention
fusion of latent user vectors for DPR) — neither uses classifier-free-guidance-style extrapolation
between a single model's conditioned and null-conditioned logit distributions, which is the
mechanism STEER-P1 uses. StyleCSR could not be verified beyond its title, authors, venue, and a short
abstract snippet (no open-access copy exists), so its relationship to a tradeoff-frontier claim
remains unconfirmed and should be treated as an open risk, not a cleared one, until someone with IEEE
Xplore access can pull the full text. Subject to that caveat, the novelty claim — an explicit,
swept accuracy-vs-control-satisfaction frontier obtained via inference-only CFG-style logit
extrapolation in sequential rec — appears not to be scooped by these three papers.
