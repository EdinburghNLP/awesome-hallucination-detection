# awesome-hallucination-detection

[![Awesome](https://cdn.rawgit.com/sindresorhus/awesome/d7305f38d29fed78fa85652e3a63e154dd8e8829/media/badge.svg)](https://github.com/EdinburghNLP/awesome-hallucination-detection) [![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0) [![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/EdinburghNLP/awesome-hallucination-detection/pulls) [![Papers](https://img.shields.io/badge/Papers-145-blue.svg)](https://github.com/EdinburghNLP/awesome-hallucination-detection) [![Maintained](https://img.shields.io/badge/Maintained-yes-green.svg)](https://github.com/EdinburghNLP/awesome-hallucination-detection)

## Papers and Summaries

### [ConfidenceBench: Evaluating Confidence Calibration in Large Language Models](https://arxiv.org/abs/2607.20526)
- **Metrics:** Brier score, accuracy
- **Datasets:** ConfidenceBench (200 private multiple-choice questions: spatial reasoning, high-precision mathematics, word lookup, unknowable questions)
- **Comments:** Tests whether LLMs know when they are likely to be wrong. Models give an answer plus a verbalized confidence (no logit access needed, so it works for closed models), scored with the Brier score. Across 15 frontier LLMs, accuracy and calibration diverge: the most accurate model is not the best calibrated, and several models score worse than a calibrated-random baseline. EIML workshop @ ICML 2026. [Leaderboard](https://confidencebench.com) · [Code](https://github.com/mattffc/confidencebench).

### [Argument Strength at Scale: Bayesian Relevance vs. Conditional Probability in Large Language Models](https://arxiv.org/abs/2612.12407)
- **Metrics:** Average Precision (AP), explained variance (pseudo-$`R^2`$)
- **Datasets:** PopQA
- **Comments:** Compares Bayesian relevance (whether the premise support the answer) with the conditional probability $P(Y\mid X)$ as a signal for separating correct from incorrect answers. Across 27 LLMs (135M–72B), relevance has higher AP than probability in 26 of 27 models, with the largest gap in smaller models. In larger LLMs, probability reflects more of the relevance dimension, but only part of it: relevance adds information beyond probability in every model tested, up to 72B. Limited to short, templated factual prompts. ([Code](https://github.com/carlomarxdk/argument-strength-at-scale) and [Project page](https://savcisens.com/argstr/)) (arXiv 2026)

### [The Trilemma of Truth in Large Language Models](https://aclanthology.org/2026.emnlp-main.7/)
- **Metrics:** Matthews correlation coefficient (MCC), normalized interaction effect
- **Datasets:** True/false/neither statements across three domains: city–country, medicine–disease, word definitions ([HF](https://huggingface.co/datasets/carlomarxdk/trilemma-of-truth))
- **Comments:** Introduces `sAwMIL` (Sparse-Aware Multiple-Instance Learning), a multiclass-representation probe. It combines multiple-instance learning with conformal prediction to classify statements as true, false, or neither. Across 16 open-source LLMs (base and instruct variants), shows that common probing methods fail to give a reliable, transferable veracity direction, and that LLMs encode a distinct third "neither" signal. ([Code](https://github.com/carlomarxdk/trilemma-of-truth)) (EMNLP 2026)

### [PremiseCheck: Efficient Fact-Checking of Human and AI Peer Reviews](https://arxiv.org/abs/2610.21046)
- **Metrics:** AUROC, cost, latency
- **Datasets:** ReviewFact (peer-review comments across NLP, machine learning, and the natural sciences)
- **Comments:** Introduces **ReviewFact**, a benchmark labeling factual errors in human and AI peer-review comments across NLP, machine learning, and the natural sciences, and **PremiseCheck**, a framework where an LLM rewrites each review comment into explicit premises without reading the paper and a lightweight decision model verifies each premise against the paper. When checking each review comment independently, reaches AUROC comparable to GPT-5.5 across all three fields at about half its cost, and on NLP reviews at a quarter of its cost and less than half its latency. ([Code](https://github.com/OpenLAIR/PremiseCheck)) (arXiv 2026)

### [TriLens: Per-Layer Logit-Lens Entropy for White-Box Hallucination Detection](https://aclanthology.org/2026.findings-emnlp.1803/)
- **Metrics:** AUROC
- **Datasets:** HaluEval-QA, SQuAD2.0, HotpotQA, TriviaQA
- **Comments:** A white-box hallucination detector that records logit-lens entropy from self-attention outputs, feed-forward outputs, and residual streams at every decoder layer. The resulting 3L-dimensional representation is used by lightweight supervised probes, without sampling multiple generations or retaining high-dimensional hidden states as probe features. Evaluated on four English QA benchmarks. ([Code](https://github.com/TosakaUCW/TriLens)) (EMNLP 2026 Findings)

### [SPARK: Adaptive Parametric Knowledge Participation for Faithful Retrieval-Augmented Generation](https://arxiv.org/abs/2606.27786)
- **Metrics:** Token-level F1 (MRQA), Exact Match (ConFiQA), MMLU accuracy (general capability)
- **Datasets:** MRQA (HotpotQA, SearchQA, NewsQA, NQ, TriviaQA, SQuAD), ConFiQA (QA, MR, MC), MMLU
- **Comments:** Targets *unfaithful* RAG generation caused by context–memory knowledge conflicts, where the LLM falls back on inconsistent parametric knowledge instead of the retrieved evidence. Rather than localizing and editing knowledge-related parameters, **SPARK** treats parametric knowledge control as a latent *participation policy*: a lightweight policy (~0.01% extra parameters) adaptively scales the contribution of every FFN sublayer at each decoding step while the backbone stays frozen. The policy is trained with reinforcement learning using a faithfulness-oriented reward. Improves faithfulness over decoding-intervention and fine-tuning baselines on Qwen3-1.7B/8B while preserving general capabilities. Code: [OpenBMB/SHIFT](https://github.com/OpenBMB/SHIFT).

### [INTRYGUE: Induction-Aware Entropy Gating for Reliable RAG Uncertainty Estimation](https://arxiv.org/abs/2603.21607)
- **Metrics:** AUROC, inference time
- **Datasets:** RAGTruth (MS MARCO long-form QA and CNN/DM summarization), CoQA, XSum
- **Comments:** Shows that predictive entropy can produce false uncertainty alarms in RAG because induction heads have two opposing effects: they causally support context-grounded answers, but also co-activate entropy neurons that inflate predictive entropy. Introduces **INTRYGUE**, a training-free method that gates predictive entropy with an attention-based estimate of induction-head activity. Across four RAG-style benchmarks and six open-source LLMs (4B–13B), INTRYGUE matches or outperforms strong information- and sampling-based uncertainty baselines in most settings, with relative AUROC gains of up to **7.8%** over the next-best baseline and runtime comparable to standard predictive entropy. ([Code](https://github.com/kuleshovaai/intrygue)) (EMNLP 2026 Oral)

### [Hallucination Detection in LLMs with Topological Divergence on Attention Graphs](https://aclanthology.org/2026.acl-long.704/)
- **Metrics:** AUROC, inference time
- **Datasets:** RAGTruth (MS MARCO long-form QA and CNN/DM summarization), CoQA, SQuAD, XSum
- **Comments:** Introduces **TOHA** (TOpology-based HAllucination detector), which represents attention maps as weighted graphs and measures Manifold Topology Divergence (**MTop-Div**) between response and prompt subgraphs. A small probe set identifies hallucination-aware attention heads whose topology-based scores transfer across datasets and models. These heads are often also among the model's strongest induction (token-copying) heads; using only the top copying heads yields a competitive fully unsupervised variant that requires no annotated hallucination data. Across question-answering and summarization tasks and five open-source LLMs, TOHA achieves state-of-the-art or competitive hallucination-detection performance while requiring little labeled data and computational overhead. ([Code](https://github.com/sb-ai-lab/TOHA)) (ACL 2026)

### [ParamMute: Suppressing Knowledge-Critical FFNs for Faithful Retrieval-Augmented Generation](https://arxiv.org/abs/2502.15543)
- **Metrics:** Context Recall (ConR), Memory Recall (MemR), Memorization Ratio (MR = MemR / (MemR + ConR))
- **Datasets:** CoFaithfulQA (released on HF as CoConflictQA), ConFiQA, FaithEval
- **Comments:** Studies *unfaithful* RAG generation, where outputs contradict relevant and accurate retrieved context because internal parametric knowledge dominates. Activation analysis identifies a subset of **mid-to-deep FFN layers** that are disproportionately activated in unfaithful responses (unfaithfulness-associated FFNs), and suppressing them causally reduces reliance on parametric memory. Proposes **ParamMute**, which suppresses these FFNs and calibrates the model toward retrieved knowledge, and introduces **CoFaithfulQA**, a benchmark of conflicts between internal knowledge and accurate external evidence. ParamMute substantially improves faithfulness on CoFaithfulQA and ConFiQA. ([Code](https://github.com/OpenBMB/ParamMute)) (NeurIPS 2025)

### [Enoki: Efficient Multi-Level Hallucination Detection](https://huggingface.co/papers/2609.00581)
- **Metrics:** AUROC, AUPRC, Span Coverage F1, FLOPs.
- **Datasets:** EnokiQA, HalluEntity, MuSHROOM, RAGTruth, PsiloQA, FactCheckBench, ANAH.
- **Comments:** Introduces **Enoki**, an Open Information Extraction (OpenIE) framework for multi-granular hallucination detection that unifies claim-level verification and span-level localization through text-anchored relational facts, eliminating the need for separate claim-to-span alignment. Enoki provides three fact extraction approaches: (1) [**Enoki-Encoder**](https://huggingface.co/s-nlp/enoki-openie-encoder), a ModernBERT-based extractor trained with Iterative Grid Labeling (IGL) and permutation-invariant Hungarian matching to directly extract relational triples without autoregressive decoding, distilling an LLM-based extractor into an efficient encoder; (2) **Enoki-LLM**, an LLM-based OpenIE approach with incremental fact decomposition for precise localization; and (3) **Enoki-Rule**, a deterministic dependency-based extractor enhanced through agent-assisted rule evolution with automated validation. The framework demonstrates strong fine-grained hallucination detection performance and reports **FLOPs-based computational cost alongside latency**, enabling accuracy–efficiency comparisons across extraction approaches. The paper also introduces [**EnokiQA**](https://huggingface.co/datasets/s-nlp/EnokiQA), a long-form QA dataset with 3,990 labeled examples containing aligned claim-level and span-level hallucination annotations, plus 19,594 unlabeled examples. ([Code](https://github.com/s-nlp/Enoki)) (2026)

### [Mitigating Hallucinations in Large Language Models via Decoder Layer Skipping](https://arxiv.org/abs/2606.00819)
- **Metrics:** TruthfulQA MC1 and MC2, FACTOR multiple-choice accuracy.
- **Datasets:** TruthfulQA, FACTOR (News and Wiki).
- **Comments:** **DeLask** uses cosine similarity between gradients at consecutive decoding steps to flag layers where the gradient direction reverses. It partially skips these layers by mixing their hidden states with those of preceding layers. On LLaMA3-8B, the paper reports 41.74% MC1 and 58.76% MC2 on TruthfulQA. (ICASSP 2026)


### [Verifiable Rewards Beyond Math and Code: Lightweight Corpus-Grounded Process Supervision for Factual Question Answering](https://arxiv.org/abs/2605.29648)
- **Metrics:** Exact Match (EM); training cost / wall-clock speedup (×) vs. neural-verifier baselines
- **Datasets:** Five knowledge-intensive / factual QA benchmarks (incl. TriviaQA; 30 model×benchmark cells over six 3B–14B instruction-tuned models)
- **Comments:** Proposes **CorVer** (Corpus Verify), a lightweight, plug-in *process reward* for RL fine-tuning (**GRPO**) of LLMs on factual QA that replaces neural verifiers (NLI, LLM-as-judge, retrieve-and-grade) with a **corpus-grounded** signal derived from **Wikipedia co-occurrence counts**. A small (0.5B) extractor turns each generated sentence into entity/claim spans whose corpus co-occurrence — queried via an **Infini-gram** index — yields sentence-level credit, which is mapped to **token-level advantages** and combined with response-level judge and format rewards in a GRPO update. Beats the raw baseline in every one of 30 cells (six instruction-tuned models, 3B–14B; five QA benchmarks), with an average **+4.1 EM on TriviaQA**, and outperforms four neural-verifier baselines in 18/20 cells at **4.8–8.4× lower training cost**. Code at https://github.com/shichengf/CorVer. (arXiv 2026)

### [REFUTE: Scientific Critique & Epistemic Calibration Benchmark](https://bgpt.pro/refute)
- **Metrics:** Truth Score (composite), critique skill, calibration/Brier, forced-choice flaw accuracy, planted-flaw soundness accuracy, missing-evidence refusal rate
- **Datasets:** REFUTE v3 (`BGPT-OFFICIAL/refute`; 320 scored questions from recent science paper summaries)
- **Comments:** Open Apache-2.0 benchmark from BGPT for whether LLMs critique recent science summaries without quietly overclaiming. Core finding: scientific-sounding ≠ scientifically honest — critique skill and calibration dissociate. Current complete board tops out around 74.5 Truth Score. Judge-free Inspect / lm-eval adapters. Complements factuality/hallucination suites by testing overclaim correction and missing-evidence refusal on science summaries. ([Site](https://bgpt.pro/refute), [Dataset](https://huggingface.co/datasets/BGPT-OFFICIAL/refute), [Leaderboard](https://huggingface.co/spaces/BGPT-OFFICIAL/refute-leaderboard), [Preprint package](https://github.com/connerlambden/refute-inspect/releases/tag/v3.0.0-preprint)) (2026)

### [QuCo-RAG: Quantifying Uncertainty from the Pre-training Corpus for Dynamic Retrieval-Augmented Generation](https://arxiv.org/abs/2512.19134)
- **Metrics:** Exact Match (EM), token-level F1
- **Datasets:** HotpotQA, 2WikiMultihopQA, ASQA (long-form), PubMedQA (biomedical)
- **Comments:** Proposes **QuCo-RAG**, a dynamic RAG framework that determines *when* to retrieve by quantifying uncertainty from **objective pre-training-corpus statistics** rather than ill-calibrated model-internal signals (logits, entropy). Two-stage detection: (1) *Pre-Generation Knowledge Assessment* — queries entity frequencies in the pre-training corpus and triggers retrieval when entities are low-frequency (long-tail knowledge risk); (2) *Runtime Claim Verification* — extracts knowledge triplets from each generated sentence and verifies entity co-occurrence in the corpus, where zero co-occurrence triggers retrieval and regeneration. Both stages leverage **Infini-gram** for millisecond-latency queries over a 4-trillion-token corpus. On OLMo-2 (7B/13B/32B, matched corpus), achieves **+5–12 EM** over state-of-the-art dynamic-RAG baselines including DRAGIN. Cross-model transfer to Llama-3, Qwen2.5, GPT-4.1, and GPT-5-chat — which have undisclosed pre-training data — yields **up to +14 EM** by exploiting web-scale corpus overlap. Best performance on ASQA long-form QA and PubMedQA, while internal-signal methods show limitations in either efficiency or effectiveness. Code at https://github.com/ZhishanQ/QuCo-RAG. (Findings of ACL 2026)


### [Cognometry v0: 8-Benchmark Cross-Validated Hallucination Detection in Production LLMs](https://doi.org/10.5281/zenodo.19703527)
- **Metrics:** AUC (held-out test, 3-seed averaged)
- **Datasets:** HaluEval-QA, HaluEval-Dialog, HaluEval-Summarization, TruthfulQA, HaluBench-DROP, HaluBench-PubMedQA, HaluBench-FinanceBench, HaluBench-RAGTruth
- **Comments:** Introduces **cognometry** as the empirical measurement of cognitive states in LLMs. Ships a 9-signal pooled LR (text claim risk, entity verification, knowledge grounding, four response-novelty variants, NLI contradiction via DeBERTa-v3-base-mnli-fever-anli) cross-validated on 8 public benchmarks. Achieves AUC **0.998** on HaluEval-QA and **0.994** on TruthfulQA, with below-chance results on HaluBench-DROP (0.424) and FinanceBench (0.492) declared openly as **documented failure modes** in the weights module itself — DROP because extractive-span errors pass NLI entailment, FinanceBench because arithmetic errors on verbatim-copied numbers pass novelty. First open-source hallucination detector cross-validated at this breadth in the literature. Ships as `pip install styxx[nli]` + `@trust` decorator. 591 tests, 3-seed reproducer committed. MIT code, CC-BY-4.0 calibrated weights. Companion manifesto defines three falsifiable laws of cognometry (vitals exist, transfer, are causally actionable) with cross-validated numerical support. (Zenodo 2026)


### [The Hidden Life of Tokens: Reducing Hallucination of Large Vision-Language Models via Visual Information Steering](https://arxiv.org/abs/2502.03628)
- **Metrics:** CHAIRs, CHAIRi, POPE Accuracy/F1, MMHal-Bench GPT-4 score, MME score
- **Datasets:** MSCOCO 2014 (CHAIR, 500 images), POPE (COCO subset), MMHal-Bench (96 image-question pairs), MME
- **Comments:** Introduces **VISTA**, a training-free inference-time framework that combats hallucination in LVLMs by steering visual information in the activation space. Reveals three phenomena during LVLM generation: gradual visual information loss, early excitation of semantically meaningful tokens, and hidden genuine information in vocabulary rankings. Reinforces visual grounding at inference time by leveraging early-layer logits, reducing hallucinations by ~40% across four architectures (LLaVA-1.5, MiniGPT-4, Shikra, InstructBLIP) under three decoding strategies. (ICML 2025)

### [Look Twice Before You Answer: Memory-Space Visual Retracing for Hallucination Mitigation in Multimodal Large Language Models](https://arxiv.org/abs/2410.03577)
- **Metrics:** CHAIRs, CHAIRi, POPE Accuracy/F1, HallusionBench (fACC, qACC, aACC), MME, MMBench, MM-Vet, LLaVA-Bench, VizWiz-VQA
- **Datasets:** POPE (MSCOCO, A-OKVQA, GQA), CHAIR, HallusionBench, MME, MMBench, MM-Vet, LLaVA-Bench, VizWiz-VQA
- **Comments:** Proposes **MemVR**, a training-free decoding approach inspired by human cognition: when the model exhibits uncertainty during generation, visual tokens are reinjected as key-value memory through the Feed Forward Network, analogous to "looking twice" at an image when memory fades. Significantly reduces hallucinations while preserving general capabilities across eight benchmarks and multiple MLLM architectures (LLaVA-1.5, Qwen-VL, GLM4V). (ICML 2025)

### [Robust Multimodal Large Language Models Against Modality Conflict](https://arxiv.org/abs/2507.07151)
- **Metrics:** ROUGE-L F1, Hallucination Rate, LLM-Judge Score (0–4)
- **Datasets:** MMMC (Multimodal Modality Conflict, 20K image-question-answer triples from Visual Genome), HallusionBench, MMBench, MMStar, MMMU, MathVista, OCRBench, AI2D, MMVet, MME
- **Comments:** Formally defines **modality conflict**—where contradictions between visual and textual inputs trap MLLMs in a dilemma—as a primary driver of hallucinations. Introduces the **MMMC** dataset with object, attribute, and relationship conflicts, and evaluates three mitigation strategies: prompt engineering, supervised fine-tuning, and reinforcement learning. Finds that RL provides the most robust defense, training the model to prioritize visual evidence over misleading textual cues. (ICML 2025)

### [GLSim: Detecting Object Hallucinations in LVLMs via Global-Local Similarity](https://arxiv.org/abs/2508.19972)
- **Metrics:** AUROC, AUPR
- **Datasets:** MSCOCO (5K validation images, 80 object classes), Objects365 (5K validation images, 365 object classes)
- **Comments:** Proposes **GLSim**, a training-free hallucination detection framework that combines complementary global and local embedding similarity signals between image and text modalities. By extracting continuous hallucination likelihood scores from intermediate-layer embeddings, GLSim captures both contextual and fine-grained perspectives. Outperforms competitive baselines across multiple LVLMs (LLaVA-1.5, MiniGPT-4, Shikra, InstructBLIP, Qwen2.5-VL) without requiring external supervision or judge models. (NeurIPS 2025)

### [Intervene-All-Paths: Unified Mitigation of LVLM Hallucinations across Alignment Formats](https://arxiv.org/abs/2511.17254)
- **Metrics:** POPE Accuracy/F1, MCQ-POPE Accuracy/Macro-F1, CHAIRs, CHAIRi, MME (Existence, Count, Position, Color)
- **Datasets:** POPE (COCO, A-OKVQA, GQA), MCQ-POPE, CHAIR (COCO), MME
- **Comments:** Demonstrates that LVLM hallucinations stem from three interacting causal pathways: image-to-input-text, image-to-output-text, and text-to-text. Proposes a training-free, head-level intervention framework that identifies critical **hallucination heads** across all pathways and applies targeted corrections customized for different question-answer formats (yes/no, multiple-choice, open-ended). Achieves consistent hallucination reduction across diverse alignment types. (NeurIPS 2025)

### [One SPACE to Rule Them All: Jointly Mitigating Factuality and Faithfulness Hallucinations in LLMs](https://arxiv.org/abs/2506.11088)
- **Metrics:** TruthfulQA (MC1, MC2, Truthfulness, Informativeness, True*Info), PDTB DISQ Score (Targeted, Counterfactual, Consistency, Overall)
- **Datasets:** TruthfulQA, PDTB (Penn Discourse TreeBank)
- **Comments:** Exposes a critical zero-sum dynamic: interventions targeting factuality often degrade faithfulness, and vice versa. **SPACE** resolves this by showing that both hallucination types share overlapping subspaces within neural representations. Uses dual-task feature modeling, spectral clustering, and attention head saliency scoring to identify and edit shared activation subspaces, enabling concurrent mitigation of both hallucination types without sacrificing instruction-following capability. (NeurIPS 2025)

### [Reasoning Models Hallucinate More: Factuality-Aware Reinforcement Learning for Large Reasoning Models](https://arxiv.org/abs/2505.24630)
- **Metrics:** Pass@1 Accuracy (reasoning), Truthfulness ratio (TruthfulQA), Accuracy (HaluEval-QA), Truthfulness ratio (HalluQA)
- **Datasets:** TruthfulQA (817 samples), HaluEval-QA (10K samples), HalluQA (450 samples), GSM8K (1,319 samples), MATH-500, AIME 2024, AIME 2025
- **Comments:** Reveals that reasoning models (using CoT) actually hallucinate **more** than base models on complex factual questions, as extended generation provides more surface area for factuality drift. Introduces **FSPO** (Factuality-aware Step-wise Policy Optimization), an RL fine-tuning algorithm that incorporates explicit factuality verification at each reasoning step, dynamically adjusting token-level advantage values to maintain factual correctness throughout the reasoning trace. (NeurIPS 2025)

### [The Illusion of Progress: Re-evaluating Hallucination Detection in LLMs](https://aclanthology.org/2025.emnlp-main.1761/)
- **Metrics:** AUROC, PR-AUC, Precision, Recall, F1, ROUGE-L F1
- **Datasets:** NQ-Open (3,610 QA pairs), TriviaQA (3,842 examples), SQuADv2 (4,150 examples)
- **Comments:** Demonstrates that ROUGE-based evaluation systematically overestimates hallucination detection performance in QA. Through comprehensive human studies, shows that ROUGE exhibits alarmingly low precision, and several established detection methods (Perplexity, EigenScore, eRank) suffer performance drops of up to **45.9% AUROC** when evaluated with human-aligned LLM-as-Judge metrics instead of ROUGE. Reveals that simple length-based heuristics can match or exceed sophisticated detectors like Semantic Entropy, exposing a fundamental flaw in current evaluation practices. (EMNLP 2025)

### [Bold Claims or Self-Doubt? Factuality Hallucination Type Detection via Belief State](https://aclanthology.org/2025.findings-emnlp.527/)
- **Metrics:** Truthful Rate, OH (Overconfident Hallucination detection rate), UH (Unaware Hallucination detection rate), AUC
- **Datasets:** TriviaQA, NQOPEN, ALCUNA
- **Comments:** Introduces the concept of **belief state**—a measure of model confidence based on answer repetition consistency across multiple samples—to categorize factuality hallucinations into two types: **Overconfident** (model confidently lies) and **Unaware** (model guesses due to missing knowledge). Proposes **BAFH**, a lightweight framework that trains a feedforward classifier on hidden states to determine belief states and classify hallucination types. Evaluated across eight LLMs (Gemma-2, Llama-3.1, Mistral) against MIND and SAR baselines. (EMNLP 2025 Findings)

### [Exploring the Generalizability of Factual Hallucination Mitigation via Enhancing Precise Knowledge Utilization](https://aclanthology.org/2025.findings-emnlp.211/)
- **Metrics:** Accuracy across 21 domains
- **Datasets:** FactualBench (181K Chinese factual QA pairs spanning 21 domains)
- **Comments:** Proposes **PKUE**, which mitigates factual hallucinations by strengthening the LLM's internal mapping between queries and parametric knowledge. Fine-tunes the model on self-generated responses to precise factual questions via preference optimization, rather than using post-hoc corrections that may overfit to specific prompt templates. Introduces **FactualBench**, a large-scale Chinese factual QA dataset, and demonstrates broad generalization across factual tasks, general tasks, and multilingual settings. (EMNLP 2025 Findings)

### [Towards Faithful Natural Language Explanations: A Study Using Activation Patching in Large Language Models](https://aclanthology.org/2025.emnlp-main.529/)
- **Metrics:** Accuracy, CaF (Causal Faithfulness, with variants CaF(M), CaF(T), CaF(L)), CC-SHAP, CFF (Counterfactual Faithfulness), Plausibility
- **Datasets:** CoS-E (Commonsense Reasoning), e-SNLI (Natural Language Inference), ComVE (Commonsense Validation and Explanation)
- **Comments:** Introduces **Causal Faithfulness (CaF)**, a metric that uses activation patching to measure the divergence between the causal effects underlying the model's answer and its natural language explanation. Unlike prior faithfulness tests based on input perturbations (which are prone to out-of-distribution issues), CaF operates on internal hidden states via Symmetric Token Replacement. Finds that alignment-tuned models produce more faithful explanations than base models, and that faithfulness and plausibility are positively correlated. Evaluates six Gemma-2 models (2B–27B). (EMNLP 2025)

### [InteGround: On the Evaluation of Verification and Retrieval Planning in Integrative Grounding](https://aclanthology.org/2025.findings-emnlp.732/)
- **Metrics:** Accuracy, Groundedness verification scores
- **Datasets:** Data repurposed from four domains (claim verification, multi-hop QA)
- **Comments:** Introduces **integrative grounding**, a task requiring LLMs to retrieve and verify multiple interdependent pieces of evidence for complex queries. Finds that when external information is incomplete, LLMs default to hallucinating rationalizations using internal knowledge. Shows that premise abduction with logical constraints and zero-shot self-reflection outperform undirected retrieval planning in constraining hallucination cascades in complex RAG scenarios. (EMNLP 2025 Findings)

### [Hallucination Detection in LLMs Using Spectral Features of Attention Maps](https://arxiv.org/abs/2502.17598)
- **Metrics:** AUROC, Precision, Recall, Cohen's Kappa
- **Datasets:** NQ-Open, TriviaQA, CoQA, SQuADv2, HaluEval-QA, TruthfulQA, GSM8K
- **Comments:** Approaches the LLM as a dynamic graph and analyzes structural properties of internal attention mechanisms. Extracts **spectral features** (eigenvalues) from attention maps to predict when the model is fabricating information: factual retrieval produces stable eigen-structures, while hallucination leads to diffuse, chaotic patterns. Creates a white-box hallucination detector that operates independently of the generated semantic content, evaluated across seven QA benchmarks. (EMNLP 2025)

### [PruneCD: Contrasting Pruned Self Model to Improve Decoding Factuality](https://arxiv.org/abs/2509.16598)
- **Metrics:** TruthfulQA (MC1, MC2, %Truth, %Info), FACTOR, StrategyQA Accuracy
- **Datasets:** TruthfulQA, FACTOR (News, Wiki), StrategyQA
- **Comments:** Addresses limitations of early-exit contrastive decoding by constructing the "amateur" model via **dynamic layer pruning** rather than simple truncation. Removing specific intermediate reasoning layers produces a better-calibrated contrastive prior with more informative logits, steering generation away from factually incorrect but high-probability tokens while maintaining fluency. Achieves consistent factuality improvements with minimal inference overhead. (EMNLP 2025)

### [Re-FRAME the Meeting Summarization SCOPE: Fact-Based Summarization and Personalization via Questions](https://arxiv.org/abs/2509.15901)
- **Metrics:** ROUGE (R-1, R-2, R-L), BERTScore F1, MESA (8 dimensions including hallucination), P-MESA (7 personalization dimensions), Balanced Accuracy, Cohen's kappa
- **Datasets:** QMSum (ICSI, AMI, WPCP meetings), FAME (500 English, 300 German synthetic meetings)
- **Comments:** Tackles meeting-summary hallucinations by introducing the **FRAME** pipeline and **SCOPE** protocol. FRAME extracts salient facts and scores them thematically; SCOPE forces the model to structurally justify context selection via a nine-question reasoning trace before generating the summary. Introduces **P-MESA**, a multi-dimensional personalized evaluation framework, and shows that on QMSum and FAME, FRAME reduces hallucination and omission by 2 out of 5 points on MESA, while SCOPE improves knowledge fit and goal alignment over prompt-only baselines. (EMNLP 2025 Findings)

### [CCHall: A Novel Benchmark for Joint Cross-Lingual and Cross-Modal Hallucinations Detection in Large Language Models](https://arxiv.org/abs/2505.19108)
- **Metrics:** Accuracy, Macro-F1
- **Datasets:** CCHall (built from AMBER, GQA, XM3600, xFlickr&Co; 9 languages across 3 resource levels: high—French, Spanish, Portuguese; medium—Czech, Dutch, Swedish; low—Croatian, Welsh, Swahili)
- **Comments:** Introduces **CCHall**, the first benchmark for the joint intersection of **cross-lingual and cross-modal hallucinations**. Evaluates leading models (GPT-4o, Gemini-1.5, Llama-3.2-Vision) in scenarios where a model might correctly identify an object visually in English but hallucinate its properties when generating in another language. Categorizes hallucinations into four types: non-hallucination, cross-lingual only, cross-modal only, and joint cross-lingual/cross-modal. (ACL 2025)

### [Hallucination Detox: Sensitivity Dropout (SenD) for Large Language Model Training](https://arxiv.org/abs/2410.15460)
- **Metrics:** SelfCheckGPT, FactScore, EigenScore, Efficient EigenScore (EES), Semantic Entropy, Perplexity, HaluEval Accuracy, ROUGE-1 (XSum)
- **Datasets:** HELM (50K Wikipedia articles), MedHALT, LegalBench, HaluEval, XSum
- **Comments:** Proposes **Sensitivity Dropout (SenD)**, a training protocol that reduces hallucination variance by deterministically dropping sensitive embedding indices with high variability during training. Pairs this intervention with **Efficient EigenScore (EES)**, an unsupervised metric that approximates EigenScore at 2x speed. Improves test-time reliability and factual accuracy across Pythia and Llama models without hurting downstream task performance. (ACL 2025)

### [ETF: An Entity Tracing Framework for Hallucination Detection in Code Summaries](https://arxiv.org/abs/2410.14748)
- **Metrics:** Precision, Recall, F1, Accuracy (instance-level and entity-level), Jaccard Similarity
- **Datasets:** Custom dataset (411 summaries from 7 LLMs, 9,933 entity-level samples, sourced from CodeXGLUE Java Code-To-Text)
- **Comments:** Introduces **ETF**, the first hallucination detection framework tailored for **code summarization**. Detects intrinsic and extrinsic hallucinations by tracing code entities (variables, methods, classes) from source code to generated summaries using static analysis principles. Identifies fabricated entities (extrinsic hallucinations) and incorrect entity attributions (intrinsic hallucinations). Provides a novel annotated dataset with 4,354 human-reviewed entity tuples (Cohen's Kappa: 0.72). (ACL 2025)

### [Localizing and Mitigating Errors in Long-form Question Answering](https://arxiv.org/abs/2407.11930)
- **Metrics:** Human preference rate, span-level error annotation (5 error types)
- **Datasets:** HaluQuestQA (698 QA pairs, 1.8K span-level expert annotations)
- **Comments:** Introduces **HaluQuestQA**, a dataset with expert span-level annotations of specific hallucination and omission errors in complex long-form QA answers. Trains an automated feedback model on these annotations to detect problematic spans, then applies **Error-Informed Refinement** to rewrite hallucinated or incomplete spans. Achieves an **84% human preference rate** over baseline generations. (ACL 2025 Findings)

### [Can Hallucination Correction Improve Video-Language Alignment?](https://arxiv.org/abs/2502.15079)
- **Metrics:** Accuracy (VELOCITI), Mean Average Precision (SSv2-Temporal, SSv2-Events), GPT-Evaluated Score (MSRVTT-QA)
- **Datasets:** VELOCITI, SSv2-Temporal, SSv2-Events, MSRVTT-QA, VideoCon (115K training triplets)
- **Comments:** Flips the traditional mitigation paradigm by leveraging **hallucination correction as a self-training objective** to actively improve video-language alignment. The **HACA** framework learns to identify and rewrite hallucinated spatial and temporal descriptions during self-training, treating hallucinations as informative training signals rather than noise. Leads to significant improvements in zero-shot video-caption binding and complex text-to-video retrieval. (ACL 2025 Findings)

### [Monitoring Decoding: Mitigating Hallucination via Evaluating the Factuality of Partial Response during Generation](https://arxiv.org/abs/2503.03106)
- **Metrics:** Exact Match (TriviaQA, NQ-Open), Truth/Info/Truth×Info scores (TruthfulQA), Accuracy (GSM8K), Latency (ms/token), Throughput (token/s)
- **Datasets:** TruthfulQA (817 questions), TriviaQA (1,200 samples), NQ-Open (1,000 samples), GSM8K (1,319 samples)
- **Comments:** Introduces a real-time, token-by-token monitoring framework that continuously scores the factuality of the partial response during generation. When an imminent hallucination is detected mid-generation, the decoding trajectory is dynamically altered to enforce factual consistency, addressing the **snowballing** effect where a single incorrect token forces subsequent fabrications. Shifts the paradigm from post-generation correction to active preventative decoding. (ACL 2025 Findings)

### [DRIFT: Detecting Representational Inconsistencies for Factual Truthfulness](https://arxiv.org/abs/2601.14210)

- **Metrics:** AUROC, AURAC, Accuracy
- **Datasets:** TriviaQA, NQ-Open, MMLU-Pro, WebQuestions
- **Comments:** Trains a lightweight probe (3M–37M params) on **intermediate hidden states** instead of final-layer outputs, since middle layers retain uncertainty signals that the token-projection step throws away. Two modes: **question-only** (runs before or alongside generation, no added latency) and **question+answer** (waits for the full response, more accurate). A built-in **LLM router** uses probe confidence to decide whether to return the answer or hand off to a stronger model / RAG. Beats **HaloScope** and **Semantic Entropy** on 10 of 12 model–dataset combinations (LLaMA-2, Qwen-2.5, Gemma-3 × four QA benchmarks), with up to 13-point AUROC gains. Probes trained on one dataset transfer to others without retraining (72–93 AUROC).

### [Joint Evaluation of Answer and Reasoning Consistency for Hallucination Detection in Large Reasoning Models](https://arxiv.org/abs/2506.04832)

- **Metrics:** AUROC
- **Dataset:** HotpotQA, TriviaQA, NQ-Open, SQuAD
- **Comments:** Introduces **RACE**, the first black-box hallucination detection framework designed for **Large Reasoning Models (LRMs)** like DeepSeek-R1, addressing a critical gap overlooked by existing methods: hallucinations often arise from the model’s reasoning traces rather than its final answers. By jointly assessing reasoning consistency, answer uncertainty, reasoning–answer alignment, and internal coherence, RACE provides a fine-grained and robust detector that consistently outperforms state-of-the-art baselines across multiple datasets and model families. RACE demonstrates that effective hallucination detection for modern reasoning models must evaluate **both what the model answers and how it reasons**, and **pioneers the direction of black-box hallucination detection for LRMs**. Furthermore, RACE offers a user-friendly code interface to facilitate testing and improvement.

### [Learning to Reason for Hallucination Span Detection](https://arxiv.org/abs/2510.02173)

- **Metrics:** Precision, Recall, F1-score
- **Datasets:** RAGTruth
- **Comments:** Proposes **RL4HS**, a reinforcement-learning framework for *span-level hallucination detection* that couples *chain-of-thought reasoning* with *span-level rewards*. Built on **Group Relative Policy Optimization (GRPO)** with **Class-Aware Policy Optimization (CAPO)** to address reward imbalance between hallucinated and non-hallucinated spans. On RAGTruth (QA, Summarization, Data-to-Text), RL4HS substantially improves fine-grained detection over CoT-based and supervised baselines.

### [When Models Lie, We Learn: Multilingual Span-Level Hallucination Detection with PsiloQA](https://huggingface.co/papers/2510.04849)

- **Metrics:** IoU, AP
- **Datasets:** PsiloQA, RAG-Truth, Mu-SHROOM, FAVA, HalluEntity
- **Comments:** Introduces **PsiloQA**, a large-scale dataset for **multilingual span-level hallucination detection** that serves both as a **benchmark** and a **training resource** for detector models. Building upon prior English-only and sequence-level datasets, **PsiloQA offers fine-grained supervision across 14 languages** through an automated three-stage pipeline of QA generation, hallucinated answer elicitation, and GPT-4o–based span annotation. It enables comprehensive evaluation and training of uncertainty-based, encoder-based, and LLM-based detectors, demonstrating strong cross-lingual generalization and cost-efficient scalability.

### [Mitigating Object Hallucination in MLLMs via Data-augmented Phrase-level Alignment](https://arxiv.org/abs/2405.18654)

- **Metrics:** CHAIRi, CHAIRs; AMBER (CHAIR, Cover, Hall. rate, F1); MME-Hall score
- **Datasets:** MSCOCO (CHAIR), AMBER, MME-Hall, MMHal-Bench, HallusionBench
- **Comments:** Introduces Data-augmented Phrase-level Alignment (DPA) and **HALVA**, which build hallucinated/correct response pairs via phrase-level augmentation and train with a phrase-level alignment loss to downweight hallucinated phrases. Reduces object hallucinations while preserving general vision-language performance across multiple benchmarks.

### [MLLM Can See? Dynamic Correction Decoding for Hallucination Mitigation](https://arxiv.org/abs/2410.11779)

- **Metrics:** CHAIRs, CHAIRi; POPE F1; MME score; AMBER (CHAIR, Cover, Hal, Cog)
- **Datasets:** MSCOCO 2014 (captioning), POPE, MME, AMBER
- **Comments:** Proposes **DeCo**, a model-agnostic decoding method that adaptively mixes earlier-layer representations to counteract language-prior suppression of visual evidence. Cuts object hallucinations across MLLMs with modest latency overhead and compatibility with standard decoding strategies.

### [AVHBench: A Cross-Modal Hallucination Benchmark for Audio-Visual Large Language Models](https://arxiv.org/abs/2410.18325)

- **Metrics:** Accuracy, Precision, Recall, F1 (judgment); METEOR, CIDEr, GAVIE (captioning)
- **Datasets:** AVHBench (2,136 videos; 4 tasks: A->V, V->A, A-VMat, A-VCap; 5,302 QA pairs; 1,106 captions)
- **Comments:** Introduces **AVHBench**, a cross-modal hallucination benchmark for audio-visual LLMs with three judgment tasks and one captioning task that probe audio/video grounding mismatches. Provides a curated dataset and evaluation protocol for both perception and comprehension.


### [Teaching with Lies: Curriculum DPO on Synthetic Negatives for Hallucination Detection](https://arxiv.org/abs/2505.17558v1)

- **Metrics:** Accuracy, Precision, Recall, F1-score
- **Datasets:** MedHallu, HaluEval, DROP, CovidQA, PubMedQA
- **Comments:** Proposes **HaluCheck**, a family of 1B–3B parameter LLM detectors aligned via **Direct Preference Optimization (DPO)** using *synthetic hallucinated negatives* ranked by grounding difficulty (via MiniCheck). Introduces a **curriculum learning** strategy that transitions training from easier to harder negatives. Demonstrates up to **24% relative F1 gains** on MedHallu and HaluEval and strong zero-shot robustness—outperforming larger state-of-the-art models on DROP, CovidQA, and PubMedQA.


### [MultiHal: Multilingual Dataset for Knowledge-Graph Grounded Evaluation of LLM Hallucinations](https://arxiv.org/abs/2505.14101)
- **Metrics:** Semantic similarity with sentence embeddings
- **Datasets:** MultiHal
- **Comments:** Introduces a new factual language modeling benchmark **MultiHal**. Building upon past benchmarks such as Shroom2024, HaluEval, HaluBench, TruthfulQA, Felm, Defan and SimpleQA, the aforementioned benchmarks are extended by mining relevant KG paths from Wikidata. **MultiHal** can be used for comparisons of knowledge updating methods such as RAG and KG-RAG, as well as factual evaluation using the mined KG paths.

### [A Probabilistic Framework for LLM Hallucination Detection via Belief Tree Propagation](https://aclanthology.org/2025.naacl-long.158/)
- **Metrics:** AUROC, AUC-PR, F1, Accuracy
- **Datasets:** Wikibio-GPT3, FELM-Science, FactCheckGPT
- **Comments:** Proposes **BTProp**, a probabilistic belief-tree framework that recursively expands a target statement into related claims and performs hidden Markov tree inference to reconcile LM self-beliefs with logical relations. Improves hallucination detection by 3-9% AUROC/AUC-PR over baselines across multiple benchmarks.

### [Mitigating Hallucinations in Multi-modal Large Language Models via Image Token Attention-Guided Decoding](https://aclanthology.org/2025.naacl-long.75/)
- **Metrics:** CHAIRs (CS), CHAIRi (CI), F1, GPT-4V correctness score, MME score
- **Datasets:** CHAIR (COCO), POPE, GPT-4V-assisted evaluation (COCO), MME
- **Comments:** Introduces **iTaD**, a plug-and-play decoding strategy that uses attention to image tokens to select layers and apply inter-layer contrastive decoding. By amplifying image grounding when attention drops, it consistently reduces hallucinations across multiple MLLMs and benchmarks.

### [Beyond Logit Lens: Contextual Embeddings for Robust Hallucination Detection & Grounding in VLMs](https://aclanthology.org/2025.naacl-long.488/)
- **Metrics:** mAP, Precision-Recall (grounding)
- **Datasets:** HQH, TextVQA-X, VizWiz-G
- **Comments:** Proposes **ContextualLens**, a training-free method that uses middle-layer contextual token embeddings to score answer-image alignment. It improves hallucination detection across diverse categories and produces precise grounding boxes for GVQA tasks.

### [HALoGEN: Fantastic LLM Hallucinations and Where to Find Them](https://aclanthology.org/2025.acl-long.71/)
- **Metrics:** Hallucination Score, Response Ratio, Utility Score, FActScore (biographies)
- **Datasets:** HALoGEN (10,923 prompts across 9 tasks: code packages, scientific attribution, summarization, simplification, biographies, historical events, false presuppositions, rationalization binary/numerical)
- **Comments:** Introduces a multi-domain hallucination benchmark with task-specific decomposition and verification pipelines that score atomic facts at scale. Provides a Type A/B/C error taxonomy tied to training-data provenance for analyzing hallucination sources.

### [Visual Evidence Prompting Mitigates Hallucinations in Large Vision-Language Models](https://aclanthology.org/2025.acl-long.205/)
- **Metrics:** Accuracy, CHAIR
- **Datasets:** POPE, AMBER, RPE (Relation Probing Evaluation built from Visual Genome)
- **Comments:** Proposes visual evidence prompting that injects outputs from object detection and scene graph models as structured prompts to reduce object and relation hallucinations in LVLMs. Introduces RPE to assess relation hallucination.

### [ICRProbe: Tracking Hidden State Dynamics for Reliable Hallucination Detection in LLMs](https://aclanthology.org/2025.acl-long.880/)
- **Metrics:** AUROC
- **Datasets:** HaluEval, SQuAD, TriviaQA, HotpotQA
- **Comments:** Defines the ICR Score (Information Contribution to Residual Stream) and an ICR Probe that aggregates layer-wise residual updates for reference-free hallucination detection, outperforming prior hidden-state baselines with a lightweight MLP.

### [HalluLens: LLM Hallucination Benchmark](https://aclanthology.org/2025.acl-long.1176/)
- **Metrics:** False refusal rate, hallucination rate, correct answer rate, Precision, Recall@K, F1@K, false acceptance rate
- **Datasets:** HalluLens (PreciseWikiQA, LongWiki, NonExistentRefusal with MixedEntities/GeneratedEntities)
- **Comments:** Introduces a taxonomy separating intrinsic vs. extrinsic hallucinations and a benchmark with dynamically generated extrinsic tasks to reduce data leakage. Provides new evaluation tasks for short QA, long-form QA, and knowledge-gap refusal.

### [Similarity-Distance-Magnitude Universal Verification](https://arxiv.org/abs/2502.20167)
- **Metrics:** Index-conditional calibration (i.e., joint prediction- and class-conditional calibration at a given alpha' value)
- **Datasets:** Factcheck (Azaria and Mitchell, 2023); sentiment; MMLU; MMLU-pro (importantly these include distribution-shifted and out-of-distribution evaluations)
- **Comments:** Introduces Similarity-Distance-Magnitude (SDM) activation functions, SDM calibration, and SDM networks, which are neural networks (e.g., LLMs) with uncertainty-aware verification and interpretability-by-exemplar as intrinsic properties. An example of an SDM estimator that can be used for hallucination detection when combined with retrieval (or other applicable grounding) is available via the [open-source Reexpress MCP server](https://github.com/ReexpressAI/reexpress_mcp_server). (2025)

### [Coarse-to-Fine Memory Matching for Joint Retrieval and Classification](https://arxiv.org/abs/2012.02287)
- **Metrics:** Accuracy and FEVER score
- **Datasets:** FEVER and the 2-class analysis sets of Schuster et al. (2019)
- **Comments:** Introduces interpretability-by-exemplar for multi-stage retrieval and classification with a single model, including feature detection via alignment of bi-encoded sequences. Includes a method for beam search through the search graph of bi- and cross-encoded sequences, and an early approach for constraining the output of a retrieval system based on dense matching into the support set. (This is, in effect, an early example of test-time compute with a Transformer language model. Instead of using reinforcement learning, multi-stage search is learned end-to-end via a contrastive loss over bi- and cross-encoded sequences.) (2020)

### [Detecting Local Insights from Global Labels: Supervised & Zero-Shot Sequence Labeling via a Convolutional Decomposition](https://direct.mit.edu/coli/article/47/4/729/106772/Detecting-Local-Insights-from-Global-Labels)
- **Metrics:** F_1, F_0.5, and accuracy against the ground-truth, as well as the model-approximations against the original model's predictions
- **Datasets:** Grammatical error detection and sentiment datasets
- **Comments:** Introduces instance-based, metric-learner approximations of neural network models and hard-attention mechanisms that can be constructed with task-specific inductive biases for effective semi-supervised learning (i.e., feature detection). These mechanisms combine to yield effective methods for interpretability-by-exemplar over the representation space of neural models. Direct relevance for hallucination detection (which is a classification task): This precedes SAE and other contrastive-representation-based interpretability methods, while providing an explicit connection between a test-instance and the training (support set) and providing a pathway for controlling for the epistemic uncertainty. The latter in particular is a limiting factor for the real-world application of many subsequent interpretability methods, including for hallucination detection tasks. (This was submitted to Computational Linguistics for review in 2020 and accepted for publication in 2021, with an additional presentation at EMNLP in 2021.)

### [♟️FactCheckmate: Preemptively Detecting and Mitigating Hallucinations in LMs](https://arxiv.org/abs/2410.02899)
- **Metrics:** For detection: Acc.
- **Datasets:** QA: NQ-Open, MMLU, MedMCQA, GSM8K.
- **Comments:** This work introduces a lightweight classifier that detects hallucinations preemptively conditioning only on the input hidden states, before any text is generated. When hallucinations are predicted, it intervenes in these hidden states to steer the model toward more factual outputs.  Experiments show consistent improvements in factual accuracy across various LLMs, with minimal computational overhead.
  
### [Kernel Language Entropy: Fine-grained Uncertainty Quantification for LLMs from Semantic Similarities](https://arxiv.org/abs/2405.20003)
- **Metrics:** For detection: AUROC, AURAC.
- **Datasets:** QA: TriviaQA, SQuAD, BioASQ, NQ, SVAMP.
- **Comments:** This work presents a method for evaluating the semantic uncertainty of LLM responses. The approach generates multiple response samples and measures their semantic similarity, which is represented as a density matrix (semantic kernel). Semantic uncertainty is then quantified using the von Neumann entropy of this matrix. High uncertainty suggests potential hallucinations, alowing for their detection and mitigation.

### [Steering Knowledge Selection Behaviours in LLMs via SAE-Based Representation Engineering](https://arxiv.org/abs/2410.15999)
- **Metrics:** Exact Match
- **Datasets:** NQSwap, Macnoise
- **Comments:** The first work that uses sparse auto-encoders (SAEs) to enhance both the usage of contextual and parametric knowledge.

### [DeCoRe: Decoding by Contrasting Retrieval Heads to Mitigate Hallucinations](https://arxiv.org/abs/2410.18860)
- **Metrics:** MC1, MC2, MC3 scores for TruthfulQA multiple-choice task; %Truth, %Info, %Truth*Info for TruthfulQA open-ended generation task; subspan Exact Match for the open-domain QA tasks (NQ-Open, NQ-Swap, TriviaQA, PopQA, MuSiQue); accuracy for MemoTrap; Prompt-level and Instruction-level accuracies for IFEval.
- **Datasets:** TruthfulQA, NQ-Open, NQ-Swap, TriviaQA, PopQA, MemoTrap, IFEval, MuSiQue

### [Semantic Density: Uncertainty Quantification for Large Language Models through Confidence Measurement in Semantic Space](https://neurips.cc/virtual/2024/poster/95598)
- **Metrics:** AUROC, AUPR
- **Datasets:** CoQA, TriviaQA, SciQ, NQ
- **Comments:** Proposes a new method, namely semantic density, to provide response-wise confidence/uncertainty scores for detecting LLM hallucinations. Semantic density extracts uncertainty/confidence information for each response from a probability distribution perspective in semantic space. It has no restriction on task types and is "off-the-shelf" for new models and tasks. Significant improvement over other SOTA methods are consistently observed across different datasets and base LLMs.

### [MedHallu: A Comprehensive Benchmark for Detecting Medical Hallucinations in LLMs](https://arxiv.org/abs/2502.14302)
- **Metrics:** Binary hallucination detection (Precision, Recall, F1).
- **Datasets:** *MedHallu* – derived from PubMedQA, containing 10k QA pairs with deliberately planted plausible hallucinations.
- **Comments:** Presents a large-scale medical-focused hallucination detection benchmark. Evaluations show that, on the hardest subset, even top models like GPT-4 achieve only ~0.625 F1 in detecting subtle falsehoods, pointing to the difficulty of medical hallucination detection.

### [Smoothing Out Hallucinations: Mitigating LLM Hallucination with Smoothed Knowledge Distillation](https://arxiv.org/abs/2502.11306)
- **Metrics:** ROUGE-L, BERTScore, factual consistency rate on XSum/CNN-DM (measured via QA-based metrics like QuestEval).
- **Datasets:** CNN/DailyMail, XSum
- **Comments:** Proposes training with soft labels from a teacher LLM to reduce overconfidence and lower hallucination rates in summarization tasks. Maintains quality (ROUGE/BERTScore) while significantly decreasing factual errors.

### [Large Legal Fictions: Profiling Legal Hallucinations in LLMs](https://arxiv.org/abs/2401.01301)
- **Metrics:** Hallucination rate (% of outputs containing any unsupported legal claim).
- **Datasets:** Custom set of factual US case queries, where ground-truth outcomes can be verified.
- **Comments:** Empirical study finding that GPT-3.5 and LLaMA-2 hallucinate in 69% and 88% of legal Q&A, respectively. Highlights the risks of using off-the-shelf LLMs in legal contexts without further training or validation.

### [Hallucination-Minimized Data-to-Answer Framework for Financial Decision-Makers](https://arxiv.org/abs/2311.07592)
- **Metrics:** Custom confidence score combining factual verification (data overlap), retrieval correctness, and final QA consistency.
- **Datasets:** Proprietary financial tables and queries.
- **Comments:** Shows how grounding LLMs in relevant financial data and applying multi-metric validation can exceed 90% confident correctness. Demonstrates an effective approach to curbing hallucinations in finance.

### [Hallucination Detection: A Probabilistic Framework Using Embeddings Distance Analysis](https://arxiv.org/abs/2502.08663)
  * **Metrics**: Accuracy, F1-score (hallucination detection performance).
  * **Datasets**: Synthetic Q&A dataset (generated with Llama2-7B and Llama3-8B) labeled for hallucinated vs. non-hallucinated responses.
  * **Comments**: Proposes analyzing the embedding space of LLM outputs to detect hallucinations. By measuring Minkowski distance between embedded keywords in genuine vs. hallucinated answers, it uncovers structural differences and achieves competitive hallucination detection accuracy (~66%) without external fact-checking.

### [Detecting and Mitigating Hallucination in Large Vision-Language Models via Fine-Grained AI Feedback](https://arxiv.org/abs/2404.14233)
  * **Metrics**: Accuracy, Precision/Recall, F1 (hallucination detection on benchmarks like MHaluBench, MFHaluBench); Hallucination Rate and metrics such as CHAIR, Cover, Hal, Cog (for generation benchmarks like Object HalBench and AMBER).
  * **Datasets**: MHaluBench, MFHaluBench (vision-language hallucination detection datasets); Object HalBench, AMBER, MMHal-Bench, POPE (hallucination mitigation benchmarks for LVLMs).
  * **Comments**: Introduces *HSA-DPO*, a severity-aware direct preference optimization method that uses fine-grained AI feedback to label hallucination severity and prioritize critical errors in training. This approach achieves state-of-the-art performance in detecting visual hallucinations (outperforming GPT-4V and other models) and significantly lowers hallucination occurrence in generated outputs (e.g., 36% reduction on AMBER, 76% on Object HalBench versus the base model).

### [Pelican: Correcting Hallucination in Vision-LLMs via Claim Decomposition and Program of Thought Verification](https://aclanthology.org/2024.emnlp-main.470/)
  * **Metrics**: Hallucination rate reduction (%) and factual accuracy improvements on multiple vision–language instruction benchmarks (e.g., MMHal-Bench, GAVIE, MME).
  * **Datasets**: MMHal-Bench, GAVIE (hallucination evaluation benchmarks for LVLMs); MME (general vision-language understanding benchmark).
  * **Comments**: Proposes a framework (*Pelican*) that detects and mitigates visual hallucinations through claim verification. It decomposes an image-grounded claim into sub-claims and uses *program-of-thought* (code execution with external tools) to verify each sub-claim’s truth. An LLM then assesses overall consistency. Pelican significantly reduces hallucination rates (approx. 8–32% drop across various LVLMs, and 27% lower than prior mitigation methods) while maintaining or improving the models’ factual accuracy in following visual instructions.

### [Distinguishing Ignorance from Error in LLM Hallucinations](https://arxiv.org/abs/2410.22071)
  * **Metrics**: Hallucination type distribution (prevalence of hallucinations despite knowledge vs. due to lack of knowledge); classification accuracy distinguishing HK+ vs. HK- cases; improvements in detection/mitigation when handling these types separately.
  * **Datasets**: *WACK* (Wrong Answers despite Correct Knowledge) – a constructed dataset based on TriviaQA and NaturalQuestions, containing QA instances labeled as HK- (hallucination caused by missing knowledge) or HK+ (hallucination even though the model knows the answer) for specific LLMs.
  * **Comments**: Investigates two distinct causes of hallucination: when the model truly doesn’t know the answer (ignorance) vs. when it knows the answer but still responds incorrectly (error). Introduces an automated approach to generate model-specific labeled examples (the WACK dataset) by testing the model under various prompted scenarios. Shows that a simple classifier on the LLM’s internal representations can differentiate these cases, and that tailoring detection/mitigation to a model’s HK+ (knowledgeable error) cases yields better results than a one-size-fits-all approach.

### [A Genetic Approach to Mitigate Hallucination in Generative IR](https://arxiv.org/abs/2409.00085)
  * **Metrics**: Factuality verification accuracy (FEVER-style support/refute classification of answers), and answer relevance metrics (n-gram overlap, ROUGE/NDCG) in open-domain QA.
  * **Datasets**: TREC Deep Learning 2019 & 2020 (passage ranking QA tasks) and a subset of MS MARCO Dev (for open-domain answer generation).
  * **Comments**: Models the generative information retrieval process as a genetic algorithm (called *GAuGE*: Genetic Approach using Grounded Evolution) to reduce hallucinations in answers. Candidate answers evolve through iterative “mutation” and selection, guided by a simple n-gram overlap fitness score to ensure consistency with retrieved documents. Experiments across several IR datasets show that GAuGE produces highly relevant answers with significantly fewer hallucinated statements (substantially higher fact verification scores) compared to standard RAG-style generation, all without sacrificing answer relevance.
### [MARS: Meaning-Aware Response Scoring for Uncertainty Estimation in Generative LLMs](https://aclanthology.org/2024.acl-long.419.pdf)
- **Metrics:** AUROC
- **Datasets:** TriviaQA, NaturalQA, WebQA
- **Comments:** The LLM uncertainty estimation technique called MARS replaces length-normalized probability scoring by assigning greater weights to tokens that contribute more significantly to correctness. 

### [Do Not Design, Learn: A Trainable Scoring Function for Uncertainty Estimation in Generative LLMs](https://arxiv.org/pdf/2406.11278)
- **Metrics:** AUROC, PRR
- **Datasets:** TriviaQA, GSM8k, NaturalQA, WebQA
- **Comments:** The LLM uncertainty estimation technique called LARS trains an encoder-based transformer that takes a query, generation, and token probabilities as input and returns an uncertainty score as output

### [Quantifying Uncertainty in Answers from any Language Model and Enhancing their Trustworthiness](https://aclanthology.org/2024.acl-long.283/)
- **Metrics:** Accuracy, Precision/Recall/Auroc
- **Datasets:** TriviaQA, GSM8k, SVAMP, Common-sense QA
- **Comments:** LLM uncertainty estimation technique called BSDetector that combines self-reflection certainty and observed consistency into a single confidence score. Detects incorrect/hallucinated LLM responses with high precision/recall, and can also automatically boost the accuracy of LLM responses. 

### [Leveraging Hallucinations to Reduce Manual Prompt Dependency in Promptable Segmentation](https://arxiv.org/abs/2408.15205)
- **Metrics:** MAE, F_{beta}, S_{alpha}
- **Datasets:** CHAMELEON, CAMO, COD10K, CVC-ColonDB, Kvasir, ISIC
- **Comments:** The first study does not regard hallucinations as purely negative, but as a common aspect of model pre-training. Unlike previous approaches that directly eliminate hallucinations, ProMaC first stimulates hallucinations to mine the prior knowledge from model pre-training to gather task-relevant information in images. Then, it eliminates irrelevant hallucinations to mitigate their negative impact. The effectiveness of this method has been demonstrated in multiple challenging segmentation tasks.

### [GraphEval: A Knowledge-Graph Based LLM Hallucination Evaluation Framework](https://arxiv.org/abs/2407.10793)
- **Metrics:** Accuracy (detection), Rouge (correction)
- **Datasets:** SummEval, QAGS-C, QAGS-X
- **Comments:** Proposes a hallucination detection *GraphEval* and correction framework *GraphCorrect*. Hallucination detection is done by extracting KG triples from an LLM output and comparing the entailment of the triples with respect to the provided context. Correction is done by taking triples likely to contain hallucinations (entailment below 0.5) are then prompting an LLM to generate a new, factually correct triple with respect to a provided context. Afterwards in a separate inference pass an LLM is prompted to replace the information in the non-factual LLM output based on the corrected triple. Underlying NLI models that are used for experiments are *HHEM* (DeBERTaV3), *TRUE* and *TrueTeacher* (T5-XXL). The underlying LLM used is Claude2. Final experiments are conducted by computing Rouge scores between reference text and the proposed mitigation method.

### [Lynx: An Open Source Hallucination Evaluation Model](https://arxiv.org/abs/2407.08488)
- **Metrics:** Accuracy
- **Datasets:** HaluBench (consists of ~500 random samples from CovidQA, PubMedQA, DROP, FinanceBench and another set of perturbations based on the retrieved samples)
- **Comments:** Proposes a resource HaluBench and Lynx (Llama3-70bn-instruct based model) for a reference-free metric evaluation. The focus is on instrinsic hallucination evaluation, meaning answers faithful to the given context instead of world knowledge. Hallucinated examples for HaluBench are gathered with GPT-4o. Training of Lynx is done on 2400 samples from RAGTruth, DROP, CovidQA, PubMedQA with GPT4o generated reasoning as part of the training samples. Evaluation is done by extracting a response-level binary label indicating response's faithfulness to the context.

### [LLMs Prompted for Graphs: Hallucinations and Generative Capabilities](https://arxiv.org/abs/2409.00159)
- **Metrics:**  Graph edit distance, spectral distance, distance between degree distributions.
- **Datasets:** Graph Atlas Distance
- **Comments:** This benchmark presents the capability to directly prompt LLMs for known graph structures. Distances from the outputs of LLMs and of the ground truth graphs are studied. A ranking based on graph edit distance sorts LLMs in their hallucination amplitude.

### [HallusionBench: An Advanced Diagnostic Suite for Entangled Language Hallucination and Visual Illusion in Large Vision-Language Models](https://arxiv.org/pdf/2310.14566.pdf)
- **Metrics:**  Accuracy.
- **Datasets:** HallusionBench
- **Comments:** This benchmark presents significant challenges to advanced large visual-language models (LVLMs), such as GPT-4V(Vision), Gemini Pro Vision, Claude 3, and LLaVA-1.5, by emphasizing nuanced understanding and interpretation of visual data. This paper introduces a novel structure for these visual questions designed to establish control groups. This structure is able to conduct a quantitative analysis of the models' response tendencies, logical consistency, and various failure modes.

### [Unified Hallucination Detection for Multimodal Large Language Models](https://arxiv.org/pdf/2402.03190)
- **Metrics:**  Accuracy, F1/Precision/Recall.
- **Datasets:** MHaluBench
- **Framework:** UniHD
- **Comments:** This paper proposes a more unified problem setting for hallucination detection in MLLMs, unveils a meta-evaluation benchmark MHaluBench that encompasses various hallucination categories and multimodal tasks, and introduces UNIHD, a unified framework for the detection of hallucinations in content produced by MLLMs.

### [FactCHD: Benchmarking Fact-Conflicting Hallucination Detection](https://arxiv.org/pdf/2310.12086)
- **Metrics:**  F1 of detection, Match of explanation
- **Datasets:** FactCHD
- **Highlights:** This paper introduces the FACTCHD benchmark, which focuses on detecting fact-conflicting hallucinations. FACTCHD integrates factual knowledge from multiple domains, encompassing a wide range of fact patterns, including raw facts, multi-hop reasoning, comparison, and set operations. Its distinguishing feature lies in its goal to combine evidence chains rooted in factual information, enabling persuasive reasoning in predicting the factuality or non-factuality of a claim.

### [Attention Satisfies: A Constraint-Satisfaction Lens on Factual Errors of Language Models](https://arxiv.org/abs/2309.15098)
- **Metrics:** AUROC, risk-coverage curve operating points
- **Datasets:** CounterFact, factual queries generated from Wikidata
- **Comments:** This paper models factual queries as constraint-satisfaction problems and finds that attention to constraint tokens significantly correlates with factual correctness/hallucinations.

### [TRUE: Re-Evaluating Factual Consistency Evaluation](https://arxiv.org/abs/2204.04991)
- **Metrics:** AUROC, across multiple datasets and evaluation methods
- **Datasets:** PAWS, XSum, QAGS, FRANK, SummEval, BEGIN, Q^2, DialFact, FEVER, VitaminC

### [TrueTeacher: Learning Factual Consistency Evaluation with Large Language Models](https://arxiv.org/abs/2305.11171)
- **Metrics:** AUROC, across multiple datasets and evaluation methods
- **Datasets:** XSum, QAGS, FRANK, SummEval

### [SAC$`^3`$: Reliable Hallucination Detection in Black-Box Language Models via Semantic-aware Cross-check Consistency](https://arxiv.org/abs/2311.01740)
- **Metrics:** Accuracy and AUROC: classification QA and open-domain QA
- **Datasets:** Prime number and senator search from Snowball Hallucination, HotpotQA and Nq-open QA

### [Elastic Weight Removal for Faithful and Abstractive Dialogue Generation](https://arxiv.org/abs/2303.17574)
- **Metrics:** Faithfulness between predicted response and ground-truth knowledge (Tab. 1) -- Critic, Q², BERT F1, F1.
- **Datasets:** Wizard-of-Wikipedia (WoW), the DSTC9 and DSTC11 extensions of MultiWoZ 2.1, FaithDial -- a de-hallucinated subset of WoW.

### [Trusting Your Evidence: Hallucinate Less with Context-aware Decoding](https://arxiv.org/abs/2305.14739)
- **Metrics:** Factual consistency of summaries: BERT-Precision and FactKB. MemoTrap and NQ-Swap: Exact Match.
- **Datasets:** Summarisation: CNN-DM, XSUM. Knowledge Conflicts: MemoTrap, NQ-Swap.

### [When Not to Trust Language Models: Investigating Effectiveness of Parametric and Non-Parametric Memories](https://arxiv.org/abs/2212.10511)
- **Metrics:** Exact Match/Accuracy.
- **Datasets:** QA datasets with long-tail entities: PopQA, EntityQuestions; NQ.

### [Retrieval Augmentation Reduces Hallucination in Conversation](https://arxiv.org/abs/2104.07567)
- **Metrics:** Generation: Perplexity, Unigram Overlap (F1), BLEU-4, ROUGE-L. Overlap between generation and knowledge on which the human grounded during dataset collection: Knowledge F1; only consider words that are infrequent in the dataset when calculating F1: Rare F1.
- **Datasets:** Wow, CMU Document Grounded Conversations (CMU_DoG). Knowledge source: KiLT Wikipedia dump.

### [Just Ask for Calibration: Strategies for Eliciting Calibrated Confidence Scores from Language Models Fine-Tuned with Human Feedback](https://arxiv.org/abs/2305.14975)
- **Metrics:** Expected Calibration Error (ECE) with temperature scaling (ECE-t); accuracy@coverage and coverage@accuracy.
- **Datasets:** Question Answering datasets assessing factual knowledge: TriviaQA, SciQ, TruthfulQA.

### [How Language Model Hallucinations Can Snowball](https://arxiv.org/abs/2305.13534)
- **Metrics:** Percentage of Wrong Answers (Hallucinations) and cases where "the model knows it's wrong" (Snowballed Hallucinations).
- **Datasets:** Primality Testing, Senator Search, Graph Connectivity.

### [Leftover Lunch: Advantage-based Offline Reinforcement Learning for Language Models](https://arxiv.org/abs/2305.14718)
- **Metrics:** Faithfulness evaluation for Knowledge-Grounded response generation on FaithDial -- FaithCritic, CoLA (Fluency), Dialog Engagement, Length-penalised TF-IDF Diversity. 
- **Datasets:** Faithful Knowledge-Grounded Dialog: FaithDial, a more faithful subset of WoW.

### [Generating with Confidence: Uncertainty Quantification for Black-box Large Language Models](https://arxiv.org/abs/2305.19187)
- **Metrics:** AUROC, AUARC, Uncertainty and Confidence metrics (NumSet, Deg, EigV).
- **Datasets:** CoQA (Open-book Conversational QA dataset), TriviaQA and Natural Questions (Closed-book QA).

### [Contextualized Sequence Likelihood: Enhanced Confidence Scores for Natural Language Generation](https://arxiv.org/abs/2406.01806)
- **Metrics:** AUROC, AUARC; Improved sequence likelihood (log probability of generated sequence) used in Confidence or Uncertainty computation.
- **Datasets:** CoQA (Open-book Conversational QA dataset), TriviaQA and Natural Questions (Closed-book QA).

### [FaithDial: A Faithful Benchmark for Information-Seeking Dialogue](https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00529/114373/FaithDial-A-Faithful-Benchmark-for-Information)
- **Metrics:** Metrics measure either the degree of hallucination of generated responses wrt to some given knowledge or their overlap with gold faithful responses: Critic, Q² (F1, NLI), BERTScore, F1, BLEU, ROUGE.
- **Datasets:** FaithDial, WoW.

### [Neural Path Hunter: Reducing Hallucination in Dialogue Systems via Path Grounding](https://arxiv.org/abs/2104.08455)
- **Metrics:** FeQA, a faithfulness metric; Critic, a hallucination critic; BLEU.
- **Datasets:** OpenDialKG, a dataset that provides open-ended dialogue responses grounded on paths from a KG.

### [HaluEval: A Large-Scale Hallucination Evaluation Benchmark](https://arxiv.org/abs/2305.11747)
- **Metrics:** Accuracy: QA, Dialogue, Summarisation.
- **Datasets:** HaluEval, a collection of generated and human-annotated hallucinated samples for evaluating the performance of LLMs in recognising hallucinations.

### [The Knowledge Alignment Problem: Bridging Human and External Knowledge for Large Language Models](https://arxiv.org/abs/2305.13669)
- **Metrics:** *Coverage*: a binary metric that determines whether all the correct gold answer values are included in the generated value. *Hallucination*: a binary indicator that assesses the presence of generated values that do not exist in the question values and gold grounding values. *User Simulator*: user simulator as an "oracle" language model with access to attribution information about the target answer.
- **Datasets:** FuzzyQA, a dataset based on HybridDialogue and MuSiQue where complex questions were simplified using ChatGPT.

### [Check Your Facts and Try Again: Improving Large Language Models with External Knowledge and Automated Feedback](https://arxiv.org/abs/2302.12813)
- **Metrics:** KF1, BLEU, ROUGE, chrF, METEOR, BERTScore, BARTScore, BLEURT, Avg length.
- **Datasets:** News Chat: DSTC7 Track 2 was repurposed as an evaluation corpus for news conversation. Customer Service: uses DSTC11 Track 5 as a showcase in a conversational customer service scenario, expanding upon DSTC9 Track 1 by incorporating subjective information.

### [SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models](https://arxiv.org/abs/2303.08896)
- **Metrics:** Sentence-level Hallucination Detection (AUC-PR), and Passage-level Hallucination Detection (Pearson and Spearman's correlation coefficients).
- **Datasets:** Generated Wikipedia articles from WikiBio, with annotated hallucinations.

### [INSIDE: LLMs' Internal States Retain the Power of Hallucination Detection](https://arxiv.org/abs/2402.03744)
- **Metrics:** AUROC, PCC; Accuracy (TruthfulQA).
- **Datasets:** CoQA, SQuAD, Natural Questions (NQ), TriviaQA, TruthfulQA.
- **Comments:** Introduces **INSIDE**, a hallucination detection framework that operates on LLM internal states. Proposes **EigenScore**, which uses eigenvalues of the covariance matrix of multiple response embeddings to measure semantic consistency, and a test-time feature clipping strategy to truncate extreme activations that drive overconfident hallucinations. Evaluated on LLaMA and OPT models across QA benchmarks, improving detection compared with uncertainty- and lexical-similarity baselines.

### [The Internal State of an LLM Knows When it's Lying](https://arxiv.org/abs/2304.13734)
- **Metrics:** Per-topic and average accuracy.
- **Datasets:** The True-False Dataset contains true and false statements covering several topics -- Cities, Inventions, Chemical Elements, Animals, Companies, and Scientific Facts.

### [Chain-of-Knowledge: Grounding Large Language Models via Dynamic Knowledge Adapting over Heterogeneous Sources](https://arxiv.org/abs/2305.13269)
- **Metrics:** Exact Match.
- **Datasets:** FEVER, Adversarial HotpotQA.

### [Halo: Estimation and Reduction of Hallucinations in Open-Source Weak Large Language Models](https://arxiv.org/abs/2308.11764)
- **Metrics:** HaloCheck and SelfCheckGPT scores; consistency, factuality.
- **Datasets:** Generated and reviewed questions in the NBA domain.

### [A Stitch in Time Saves Nine: Detecting and Mitigating Hallucinations of LLMs by Validating Low-Confidence Generation](https://arxiv.org/abs/2307.03987)
- **Metrics:** Precision and Recall when detecting Sentence-level and Concept-level Hallucinations.
- **Datasets:** ChatGPT-generated paragraphs spanning 150 topics from diverse domains.

### [Sources of Hallucination by Large Language Models on Inference Tasks](https://arxiv.org/abs/2305.14552)
- **Metrics:** Directional Levy/Holt precision and recall with entity insertions and replacements.
- **Datasets:** Levy/Holt dataset, containing premise-hypothesis pairs with a task formatted as *Given [premise P], is it true that [hypothesis H]?*, where the model is evaluated with random premises.

### [Hallucinations in Large Multilingual Translation Models](https://arxiv.org/abs/2303.16104)
- **Metrics:** Rate to which MT system produces hallucinations under perturbation (Language Pair fraction, rate).
- **Datasets:** Flores-101, WMT, TICO.

### [Citation: A Key to Building Responsible and Accountable Large Language Models](https://arxiv.org/abs/2307.02185)
- **Metrics:** N/A
- **Datasets:** N/A

### [Zero-Resource Hallucination Prevention for Large Language Models](https://arxiv.org/abs/2309.02654)
- **Metrics:** Hallucinatory instruction classification: AUC, ACC, F1, PEA.
- **Datasets:** Concept-7, which focuses on classifying potential hallucinatory instructions.

### [RARR: Researching and Revising What Language Models Say, Using Language Models](https://arxiv.org/abs/2210.08726)
- **Metrics:** Attributable to Identified Sources (AIS) scores before and after editing.
- **Datasets:** Generated statements by creating task inputs from three datasets and prompting different models to produce long-form outputs which may contain hallucinations -- Factoid statements, Reasoning chains, and Knowledge-intensive dialogues.

### [Q²: Evaluating Factual Consistency in Knowledge-Grounded Dialogues via Question Generation and Question Answering](https://arxiv.org/abs/2104.08202)
- **Metrics:** Q² is a metric itself, and it is compared with F1 token-level overlap, Precision and Recall, Q² w/o NLI, E2E NLI, Overlap, BERTScore, and BLEU.
- **Datasets:** WoW which contains dialogues in which a bot needs to respond to user inputs in a knowledgeable way; Topical-Chat, a human-human knowledge-grounded conversation dataset; Dialogue NLI, a dataset based on the Persona-Chat dialogue task consisting of premise-hypothesis pairs.

### [Do We Know What We Don’t Know? Studying Unanswerable Questions beyond SQuAD 2.0](https://aclanthology.org/2021.findings-emnlp.385.pdf)
- **Metrics:** EM on All, "Has answer", and "IDK"
- **Datasets:** MNLI, SQuAD 2.0, ACE-whQA.

### [Chain-of-Verification Reduces Hallucination in Large Language Models](https://arxiv.org/abs/2309.11495)
- **Metrics:** Wikidata and Wiki-Category List: test precision, average number of positive and negative (hallucination) entities for list-based questions; MultiSpanQA: F1, Precision, Recall; Longform generation of biographies: FactScore.
- **Datasets:** Wikidata, Wiki-Category List, MultiSpanQA, Longform Generation of Biographies.

### [Detecting and Mitigating Hallucinations in Multilingual Summarisation](https://arxiv.org/abs/2305.13632)
- **Metrics:** mFACT, a novel multilingual faithful metric developed from four English faithfulness metrics: DAE, QAFactEval, ENFS%, and EntFA.
- **Datasets:** XL-Sum, a multilingual summarisation dataset.

### [Hallucinated but Factual! Inspecting the Factuality of Hallucinations in Abstractive Summarization](https://aclanthology.org/2022.acl-long.236/)
- **Metrics:** XEnt: Hallucination (Accuracy, F1), Factuality (Accuracy, F1), ROUGE, % of novel n-gram, Faithfulness (%ENFS, FEQA, DAE), EntFA (% Factual Ent., % Factual Hal.)
- **Datasets:** A novel dataset, XEnt, for analysing entity hallucination and factuality in abstractive summarisation, consisting of 800 summaries generated by BART and annotated. MEnt, a set of factuality and hallucination annotations for XSum.
- **Comments:** Tab. 2 outlines several types of hallucinations (e.g., factual, non-factual, intrinsic).

### [Enabling Large Language Models to Generate Text with Citations](https://arxiv.org/abs/2305.14627)
- **Metrics:** Fluency (MAUVE), Correctness (EM recall for ASQA, recall-5 for QAMPARI, claim recall for ELI5), Citation quality (citation recall, citation precision).
- **Datasets:** QA datasets such that 1) they contain factual questions in which references are important, 2) questions require long-text answers covering multiple aspects, and 3) answering the questions requires synthesising multiple sources: ASQA, QAMPARI, ELI5.

### [A Token-level Reference-free Hallucination Detection Benchmark for Free-form Text Generation](https://arxiv.org/abs/2104.08704)
- **Metrics:** Acc, G-Mean, BSS, AUC, Not Hallucination (P, R, F1), Hallucination (P, R, F1).
- **Datasets:** HaDes (HAllucination DEtection dataSet), a novel token-level reference-free annotated hallucination detection dataset obtained by perturbing a large number of text segments extracted from the English Wikipedia and verified with crowd-sourced annotations.
- **Comments:** Fig. 3 outlines several hallucination types (domain-specific knowledge, commonsense knowledge, incoherence or improper collocation, unrelated to central topic, conflict with preceding context, conflict with succeeding context, ..)

### [Generating Benchmarks for Factuality Evaluation of Language Models](https://arxiv.org/abs/2307.06908)
- **Metrics:** Percentage of examples it assigns the highest probability to the factual completion.
- **Datasets:** Wiki-FACTOR and News-FACTOR: two novel factuality evaluation benchmarks for LLMs, based on Wikipedia and News articles. Each example consists of a prefix, a factual completion and three similar but non-factual alternatives.
- **Comments:** The paper introduces a framework for automatically generating such datasets from a given corpus, detailed in Section 3.

### [Do Language Models Know When They're Hallucinating References?](https://arxiv.org/abs/2305.18248)
- **Metrics:** Hallucination rate (H%, out of 1000 generated titles)
- **Datasets:** Generated (true and hallucinated) references on topics from the ACM Computing Classification System.

### [Why Does ChatGPT Fall Short in Providing Truthful Answers?](https://arxiv.org/abs/2304.10513)
- **Metrics:** #Correct and #Wrong answers, and different type of failure counts: Comprehension, Factualness, Specificity, Inference.
- **Datasets:** HotpotQA, BoolQ
- **Comments:** This has a nice taxonomy on different error types -- e.g., *comprehension*, *factualness*, *specifity*, *inference*.

### [LM vs LM: Detecting Factual Errors via Cross Examination](https://arxiv.org/abs/2305.13281)
- **Metrics:** Precision, Recall, F1 (under different cross-examination strategies: AYS, IDK, Confidence-Based, IC-IDK)
- **Datasets:** TriviaQA, NQ, PopQA

### [RHO (ρ): Reducing Hallucination in Open-domain Dialogues with Knowledge Grounding](https://arxiv.org/abs/2212.01588)
- **Metrics:** BLEU, ROUGE-L; FeQA, QuestEval, EntityCoverage (Precision, Recall, F1) to estimate the hallucination degree -- FrQA and QuestEval are QA-based metrics for evaluating the faithfulness of the output in the generation task.
- **Datasets:** OpenDialKG

### [FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation](https://arxiv.org/abs/2305.14251)
- **Metrics:** %Supported statements across varying frequency levels of human entities.
- **Datasets:** People biographies generated from LLMs, where human annotators break them into supporting facts.

### [ExpertQA: Expert-Curated Questions and Attributed Answers](https://arxiv.org/abs/2309.07852)
- **Metrics:** zero-shot (P, R, F1) and fine-tuned (P, R, F1) of AutoAIS labels; FActScore F1 scores on reference factuality labels; AutoAIS (Attributable to Identified Sources) scores.
- **Datasets:** Expert-curated questions across multiple fields (e.g., Anthropology, Architecture, Biology, Chemistry, Engineering & Technology, Healthcare/Medicine; see Tab. 1 for a sample) organised by Question Type (e.g., Directed question with single unambiguous answer, open-ended potentially ambiguous question, summarisation of information of a topic, advice or suggestion on how to approach a problem; see Tab. 2)

### [DoLa: Decoding by Contrasting Layers Improves Factuality in Large Language Models](https://arxiv.org/abs/2309.03883)
- **Metrics:** TruthffulQA: MC1, MC2, MC3 scores; FACTOR: News, Wiki; these were multiple-choice results. Open-ended generation: for TruthfulQA, they use %Truth, %Info, %Truth*Info, %Reject; for CoT tasks (StrategyQA and GSM8K) they go with accuracy.
- **Datasets:** TruthfulQA, FACTOR (news/wiki), StrategyQA, GSM8K

### [FreshLLMs: Refreshing Large Language Models with Search Engine Augmentation](https://arxiv.org/abs/2310.03214)
- **Metrics:** Accuracy (Strict, Relaxed on Fast-changing questions, Slow-changing questions, Never-changing questions, False-premise questions involve knowledge before 2022 and since 2022, 1-hop and multi-hop questions, and Overall).
- **Datasets:** FreshQA, a new QA benchmark with 600 questions covering a wide spectrum of question and answer types.

### [Beyond Factuality: A Comprehensive Evaluation of Large Language Models as Knowledge Generators](https://arxiv.org/abs/2310.07289)
- **Metrics:** Factuality, Relevance, Coherence, Informativeness, Helpfulness and Validity.
- **Datasets:** Natural Questions, Wizard of Wikipedia.

### [Complex Claim Verification with Evidence Retrieved in the Wild](https://arxiv.org/abs/2305.11859)
- **Metrics:** Accuracy, MAE, Macro-F1, soft accuracy.
- **Datasets:** ClaimDecomp, which contains 1200 complex claims from PolitiFactL each claim is labeled with one of the six veracity labels, a justification paragraph written by expect fact-checkers, and subquestions annotated by prior work.

### [FELM: Benchmarking Factuality Evaluation of Large Language Models](https://arxiv.org/abs/2310.00741)
- **Metrics:** Accuracy, F1/Precision/Recall.
- **Datasets:** Reasoning, Math, Writing/Rec, Science/Tech, World Knowledge: GSM8K, ChatGPT, MATH, TruthfulQA, Quora, MMLU/hc3.

### [Evaluating Hallucinations in Chinese Large Language Models](https://arxiv.org/abs/2310.03368)
- **Metrics:** Humand and GPT-4 evaluations.
- **Datasets:** HalluQA (which they propose), and mention TruthfulQA, ChineseFactEval, HaluEval.

### [On Faithfulness and Factuality in Abstractive Summarization](https://arxiv.org/abs/2005.00661)
- **Metrics:** Human annotations of hallucinated spans (intrinsic/extrinsic) and factuality (with external evidence); ROUGE-1/2/L; BERTScore; textual entailment; QA-based consistency; Spearman correlation with human scores.
- **Datasets:** XSum (BBC articles); 500 test articles sampled for human evaluation (2,500 document-summary pairs).
- **Comments:** Large-scale human study of hallucinations in extreme summarization; finds extrinsic hallucinations frequent (including in gold summaries) and textual entailment correlates best with human faithfulness/factuality versus ROUGE/BERTScore/QA.

### [QuestEval: Summarization Asks for Fact-based Evaluation](https://arxiv.org/abs/2103.12693)
- **Metrics:** QuestEval (proposed in this work), for testing for *consistency*, *coherence*, *fluency*, and *relevance*. ROUGE, BLUE, METEOR, BERTScore. SummaQA, QAGS.
- **Datasets:** SummEval, QAGS-XSUM, SQuAD-v2.

### [QAFactEval: Improved QA-Based Factual Consistency Evaluation for Summarization](https://arxiv.org/abs/2112.08542)
- **Metrics:** QAFactEval (proposed in this work), measuring answer selection, question generation, question answering, answer overlap, and filtering/answerability.
- **Datasets:** SummaC, a collection of benchmarks for binary factual consistency evaluation; CGS, correct and incorrect sentences from CNN/DailyMail; XSF; Polytope; FactCC; SummEval; FRANK; QAGs.

### [Fast and Accurate Factual Inconsistency Detection Over Long Documents](https://arxiv.org/abs/2310.13189)
- **Metrics:** SCALE (new metric proposed in this work). Compared with Q², ANLI, SummaC, F1, BLEURT, QuestEval, BARTScore, BERTScore (Table 3). 
- **Datasets:** TRUE benchmark and ScreenEval, new dataset proposed in this work to assess the factual inconsistency in long-form dialogues (52 documents from SummScreen).

### [Understanding Factuality in Abstractive Summarization with FRANK: A Benchmark for Factuality Metrics](https://arxiv.org/abs/2104.13346)
- **Metrics:** BERTScore, FEQA, QGFS, DAE, FactCC
- **Datasets:** Proposed a new dataset FRANK: human annotated factual errors for CNN/DM and XSum dataset

### [The Curious Case of Hallucinatory (Un)answerability: Finding Truths in the Hidden States of Over-Confident Large Language Models](https://aclanthology.org/2023.emnlp-main.220/)
- **Metrics:** (classification) F-1, Exact Match, (token) F-1
- **Datasets:** SQuAD, Natural Questions, MuSiQue
- **Comments:** This paper models explores LLMs' handling of (un)answerable questions in a closed-book setting, namely answering a question based on a given passage, where the passage doesn't have the answer. The paper shows that despite LLMs' tendency to hallucinate contextual answers, rather than state that they cannot answer the question, they possess internal understanding of the question's (un)answerability.

### [Do Androids Know They're Only Dreaming of Electric Sheep?](https://arxiv.org/abs/2312.17249)
- **Metrics:** (Hallucination detection) Response-level F1, Span-level Partial Credit Match F1
- **Datasets:** Organically generated and synthetically edited CNN DailyMail, ConvFEVER, and E2E, labeled span-wise for hallucinations
- **Comments:** Language models know when they're hallucinating, and we can train probes on LLM hidden states during decoding to reliably detect them. 

### [Correction with Backtracking Reduces Hallucination in Summarization](https://arxiv.org/abs/2310.16176)
- **Metrics:** AlignScore, FactCC, BS-Fact, ROUGE-L
- **Datasets:** CNN/DM, XSum, Newsroom

### [Fine-grained Hallucination Detection and Editing for Language Models](https://arxiv.org/abs/2401.06855)
- **Metrics:** Precision, Recall, F1.
- **Datasets:** Custom fine-grained hallucination detection/editing dataset for various types of (factual) hallucinations: Entity, Relation, Contradictory, Invented, Subjective, Unverifiable.

### [LLMs as Factual Reasoners: Insights from Existing Benchmarks and Beyond](https://arxiv.org/abs/2305.14540)
- **Metrics:** Accuracy for various error types -- positive examples, date swap, entity swap, negated sentences, number swap, pronoun swap.
- **Datasets:** They propose SummEdits, a 10-domain inconsistency detection benchmark.

### [Evaluating the Factual Consistency of Abstractive Text Summarization](https://arxiv.org/abs/1910.12840)
- **Metrics:** They propose FactCC, a metric that measures the factual consistency of abstractive text summarization (intuition: a summary is factually consistent if it contains the same facts as the source document)
- **Datasets:** CNN/DM for generating training data; MNLI and FEVER for training models. Human-based experiments for evaluation on claims about CNN/DM articles.

### [SummaC: Re-Visiting NLI-based Models for Inconsistency Detection in Summarization](https://arxiv.org/abs/2111.09525)
- **Metrics:** Each dataset comes with its metrics (e.g., CoGenSumm uses a reranking-based measure; XSumFaith, SummEval, and FRANK propose several metrics and analyse how they correlate with human annotations; etc.) -- for SummaC, authors propose using balanced accuracy.
- **Datasets:** They propose SummaC (Summary Consistency), a benchmark consisting of six large inconsistency detection datasets: CoGenSumm, XSumFaith, Polytope, FactCC, SummEval, and FRANK.

### [On the Origin of Hallucinations in Conversational Models: Is it the Datasets or the Models?](https://arxiv.org/abs/2204.07931)
- **Metrics:** Expert and non-expert annotations: Partial Hallucination, Entailment, Hallucination, Uncoop, Generic (each of these categories has more fine-grained sub-classes -- see e.g., Fig. 2) -- annotations follow the BEGIN and VRM taxonomies.
- **Datasets:** Knowledge-grounded conversational benchmarks: Wizard of Wikipedia (WoW), CMU-DoG, and TopicalChat -- datasets consisting of dialogues between two speakers where the goal is to communicate information about particular topics while speakers are presented with a knowledge snippet relevant to the current turn.

### [Teaching Language Models to Hallucinate Less with Synthetic Tasks](https://arxiv.org/abs/2310.06827)
- **Metrics:** Hallucination rate in several settings (original, with optimised system message, with full LLM weights, with synthetic data, or with mixtures of synthetic and reference data); BLEU, ROUGE-1, ROUGE-2, ROUGE-L.
- **Datasets:** Search-and-retrieve (MS MARCO), meeting summarisation (QMSum), automated clinical report generation (ACI-Bench).

### [Faithfulness-Aware Decoding Strategies for Abstractive Summarization](https://arxiv.org/abs/2303.03278)
- **Metrics:** ROUGE-L, BERTScore, BS-Fact, FactCC, DAE, QuestEval
- **Datasets:** CNN/DM, XSum

### [KL-Divergence Guided Temperature Sampling](https://arxiv.org/abs/2306.01286)
- **Metrics:** Conversational QA: models fine-tuned on MNLI, SNLI, FEVER, PAWS, ScTail, and VitaminC. Summarisation: models fine-tuned on ANLI and XNLI.
- **Datasets:** Question Rewriting in Conversational Context (QReCC), XLSum.

### [Investigating Hallucinations in Pruned Large Language Models for Abstractive Summarization](https://arxiv.org/abs/2311.09335)
- **Metrics:** Hallucination Risk Metrics (HaRiM+), SummaC, SummaCzs, SummaCconv, Hallucination Risk Ratio (HRR)
- **Datasets:** FactCC, Polytope, SummEval, Legal Contracts, RCT

### [Entity-Based Knowledge Conflicts in Question Answering](https://arxiv.org/abs/2109.05052)
- **Metrics:** EM, Memorisation ratio.
- **Datasets:** NQ Dev with Answer Overlap (AO) and No Answer Overlap (NAO), NewsQA.

### [TruthX: Alleviating Hallucinations by Editing Large Language Models in Truthful Space](https://arxiv.org/abs/2402.17811)
- **Metrics:** MC1/MC2/MC3 scores for TruthffulQA multiple-choice task; %Truth, %Info, %Truth*Info for TruthffulQA open-ended generation task; Choice accuracy for Natural Questions, TriviaQA and FACTOR (news, expert, wiki).
- **Datasets:** TruthfulQA, Natural Questions, TriviaQA, FACTOR (news, expert, wiki)

### [Question Decomposition Improves the Faithfulness of Model-Generated Reasoning](https://arxiv.org/abs/2307.11768)
- **Metrics:** Accuracy, Final Answer Truncation Sensitivity, Final Answer Corruption Sensitivity, Biased-Context Accuracy Change.
- **Datasets:** HotpotQA, OpenbookQA, StrategyQA, TruthfulQA.

### [Self-contradictory Hallucinations of Large Language Models: Evaluation, Detection and Mitigation](https://arxiv.org/abs/2305.15852)
- **Metrics:** For detection: Precision, Recall, F1. For Mitigation: Ratio of self-contradiction removed, Ratio of informative facts retained, perplexity increased.
- **Datasets:** Custom Open-domain Text Generation dataset, LLM-generated encyclopedic text descriptions for Wikipedia entities, PopQA.

### [Detecting hallucinations in large language models using semantic entropy](https://www.nature.com/articles/s41586-024-07421-0)
- **Metrics:** For detection: AUROC, AURAC.
- **Datasets:** QA: TriviaQA, SQuAD, BioASQ, NQ-Open, SVAMP. FactualBio, a biography-generation dataset, accompanying this paper.

### [CAST: Cross-modal Alignment Similarity Test for Vision Language Models](https://arxiv.org/abs/2409.11007)
- **Metrics:** Propose CAST, a simple self-consistency metric that seeks to evaluate whether multimodal models are consistent across modalities. This works in two stage, in the first stage the models generate similarities/true statements comparing two inputs, and in the second stage the model judges its own output for truthfulness. A consistent model should therefore always evaluate its own outputs as true.

### [Uncertainty Quantification for Language Models: A Suite of Black-Box, White-Box, LLM Judge, and Ensemble Scorers](https://arxiv.org/abs/2504.19254)
- **Metrics:** Black-box (consistency-based scorers): non-contradiction probability, normalized semantic negentropy, normalized cosine similarity, BERTSCore, BLEURT, and exact match rate. White-box (token-probability-based) scorers: minimum token probability, length-normalized token probability. LLM-as-a-Judge scorers: categorical (incorrect/uncertain/correct). Proposed novel, tunable ensemble scorer that is a weighted average of any combination of black-box, white-box, and LLM-as-a-Judge scorers, where weights can be tuned using a user-provided set of graded LLM responses. 

## Domain-specific Entries

### [Med-HALT: Medical Domain Hallucination Test for Large Language Models](https://arxiv.org/abs/2307.15343)
- **Metrics:** Reasoning Hallucination Tests (False Confidence Tests, None of the Above Tests, Fake Questions Tests), Memory Hallucination Tests (Abstract-to-Link Tests, PMID-to-Title Tests, Title-to-Link Tests, Link-to-Title Tests); Accuracy, Pointwise Score.
- **Datasets:** Med-HALT: MEDMCQA, Headqa, Medqa USMILE, Medqa (Taiwan), Pubmed.

### [Retrieval-Based Prompt Selection for Code-Related Few-Shot Learning](https://people.ece.ubc.ca/amesbah/resources/papers/cedar-icse23.pdf)
- **Metrics:** Accuracy, Accuracy plausible match
- **Datasets:** ATLAS dataset, TFix dataset
- **Comments:**: Published at ICSE 2023



## Overviews, Surveys, and Shared Tasks

- [Mitigating LLM Hallucinations: a multifaceted approach](https://amatriain.net/blog/hallucinations)
- [Siren’s Song in the AI Ocean: A Survey on Hallucination in Large Language Models](https://arxiv.org/abs/2309.01219)
- [Survey of Hallucination in Natural Language Generation](https://arxiv.org/abs/2202.03629)
- [A Survey of Hallucination in Large Foundation Models](https://arxiv.org/abs/2309.05922)
- [A Survey on Hallucination in Large Language Models: Principles, Taxonomy, Challenges, and Open Questions](https://github.com/LuckyyySTA/Awesome-LLM-hallucination)
    - Paper available [here](https://arxiv.org/abs/2311.05232)
    - Two main categories: *factuality hallucinations* and *faithfulness hallucinations*. Factuality hallucinations emphasise the discrepancy between generated content and verifiable real-world facts, typically manifesting as factual inconsistencies or fabrications. Faithfulness hallucinations refer to the divergence of generated content from user instructions or the context provided by the input, as well as self-consistency within generated content.
- [LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/)
- [SemEval-2024 Task-6 - SHROOM, a Shared-task on Hallucinations and Related Observable Overgeneration Mistakes](https://helsinki-nlp.github.io/shroom/)
- [llm-hallucination-survey](https://github.com/HillZhang1999/llm-hallucination-survey)
- [How Do Large Language Models Capture the Ever-changing World Knowledge? A Review of Recent Advances](https://arxiv.org/abs/2310.07343)
- [The Dawn After the Dark: An Empirical Study on Factuality Hallucination in Large Language Models](https://arxiv.org/abs/2401.03205)

![Taxonomy from Huang et al.](figures/huang_taxonomy.png "Taxonomy")

## Taxonomies

[Survey of Hallucination in Natural Language Generation](https://arxiv.org/abs/2202.03629) classifies metrics in *Statistical* (ROUGE, BLEU, PARENT, Knowledge F1, ..) and *Model-based* metrics. The latter are further structured in the following classes:
- **Information-Extraction (IE)-based**: retrieve an answer from a knowledge source and compare it with the generated answer -- there might be problems due to the error propagation from the IE model.
- **QA-based**: measure the overlap/consistency between generation and source reference, based on the intuition that similar answers will be generated from the same question if the generation is factually consistent with the source reference. Used to evaluate hallucinations in summarisation, dialogue, and data2text generation. Composed of a *question generation* model and a *question answering* model.
- **Natural Language Inference (NLI)-based**: based on the idea that only the source knowledge reference should entail the entirety of the information in faithful and hallucination-free generation.

[A Survey of Hallucination in “Large” Foundation Models](https://arxiv.org/abs/2309.05922) surveys papers flagging them for *detection*, *mitigation*, *tasks*, *datasets*, and *evaluation metrics*. Regarding hallucinations in text, it categorises papers by *LLMs*, *Multilingual LLMs*, and *Domain-specific LLMs*.

[The Dawn After the Dark: An Empirical Study on Factuality Hallucination in Large Language Models](https://arxiv.org/abs/2401.03205) proposed a taxonomy of different types of hallucinations: Entity-error Hallucination, Relation-error Hallucination, Incompleteness Hallucination, Outdatedness Hallucination, Overclaim Hallucination, Unverifiability Hallucination.

[Internal Consistency and Self-Feedback in Large Language Models: A Survey](https://arxiv.org/abs/2407.14507) proposed a new perspective, **Internal Consistency**, to approach "enhancing reasoning" and ""alleviating hallucinations". This perspective allowed us to unify many seemingly unrelated works into a single framework. To improve internal consistency (which in turn enhances reasoning ability and mitigates hallucinations), this paper identified common elements across various works and summarized them into a Self-Feedback framework.

This framework consists of three components: Self-Evaluation, Internal Consistency Signal, and Self-Update.

- **Self-Evaluation**: Responsible for evaluating the model's internal consistency based on its language expressions, decoding layer probability distributions, and hidden states.
- **Internal Consistency Signal**: Through Self-Evaluation, we can obtain numerical, textual, external, and even comparative signals.
- **Self-Update**: Using these signals, we can update the model's expressions or even the model itself to improve internal consistency.

## Measuring Hallucinations in LLMs
- [AnyScale - Llama 2 is about as factually accurate as GPT-4 for summaries and is 30X cheaper](https://www.anyscale.com/blog/llama-2-is-about-as-factually-accurate-as-gpt-4-for-summaries-and-is-30x-cheaper)
- [Arthur.ai - Hallucination Experiment](https://www.arthur.ai/gap-articles/hallucination-experiment)
- [Vectara - Cut the Bull…. Detecting Hallucinations in Large Language Models](https://vectara.com/cut-the-bull-detecting-hallucinations-in-large-language-models/)
- [Vectara LLM Hallucination Leaderboard](https://github.com/vectara/hallucination-leaderboard)
- [TofuEval: Evaluating Hallucinations of LLMs on Topic-Focused Dialogue Summarization](https://arxiv.org/abs/2402.13249)
- [UQLM: Uncertainty Quantification for Language Models](https://github.com/cvs-health/uqlm)
- [LongTracer](https://github.com/ENDEVSOLS/LongTracer) - Open-source RAG hallucination detection SDK. Verifies LLM claims against source documents using hybrid STS + NLI, with pluggable backends and LangChain/LlamaIndex/Haystack adapters.
- [citecheck](https://github.com/eugenelim9/citecheck) - Deterministic check that each quoted excerpt in an LLM answer appears on the web page it cites (supported / unsupported / unverifiable / unreachable). No model in the loop; CLI and MCP server, MIT. Detects fabricated or misattributed quotes, not false claims.


## Open Source Models for Measuring Hallucinations
- [MiniCheck Code and Model - GitHub](https://github.com/Liyan06/MiniCheck)
- [AlignScore Code and Model - GitHub](https://github.com/yuh-zha/AlignScore)
- [Google True Teacher Model - HuggingFace](https://huggingface.co/google/t5_11b_trueteacher_and_anli)
- [Hallucination Evaluation Model - HuggingFace](https://huggingface.co/vectara/hallucination_evaluation_model)
- [Summac Code and Model - GitHub](https://github.com/tingofurro/summac)
- [SCALE Code and Model - GitHub](https://github.com/asappresearch/scale-score)

## Definitions and Notes

### Extrinsic and Intrinsic Hallucinations

[Neural Path Hunter](https://arxiv.org/abs/2104.08455) defines as *extrinsic hallucination* as an utterance that brings a new span of text that does not correspond
to a valid triple in a KG, and as *intrinsic hallucination* as an utterance that misuses either the subject or object in a KG triple such that there is no direct path between the two entities. [Survey of Hallucination in Natural Language Generation](https://arxiv.org/abs/2202.03629) defines as *extrinsic hallucination* a case where  the generated output that cannot be verified from the source content, and as an *intrinsic hallucination* a case where the generated output contradicts the source content.

## Citing this repository

```
@misc{MinerviniAHD2024,
  author = {Pasquale Minervini and Aryo Pradipta Gema and others},
  title = {awesome-hallucination-detection},
  year = {2024},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/EdinburghNLP/awesome-hallucination-detection}}
}
```
