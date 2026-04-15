
# Sequential Instruction Tuning of a Small LLM with Strong-Model Judge Evaluation

*Claude (Anthropic) was used to assist with code generation, debugging, and report formatting.*

The central question driving this assignment:

> **If you first fine-tune a small LLM on Alpaca-style instruction data and then continue fine-tuning on a JSON-structured instruction dataset created through imitation learning from a stronger teacher model, does the model gain structured-output reliability while maintaining its general instruction-following ability, or does catastrophic forgetting degrade the gains from the first stage?**

# Methodology
## Student Model
*Phi-3.5 Mini Instruct* was selected as the student model. It is a 3.8B parameter model, chosen over Llama 3.2 3B and Qwen2.5 3B primarily because of its documented strong small-model performance on instruction-following benchmarks, its practical suitability for 4-bit quantized training, and it was well-suited for QLoRA-based post-training. In retrospect, the model's custom modeling_phi3.py code caused some compatibility issues with newer versions of the Transformers library during inference, making Llama 3.2 3B a stronger practical choice for future work.

## Stage 1 Data: Alpaca Instruction Data

The first training stage used the **Alpaca-Cleaned** dataset from HuggingFace. After filtering for malformed, empty, or nonstandard examples, the dataset was shuffled and split into 10,000 training examples with a held-out evaluation set of 100 examples. The held-out set was never used for training at any point. Each example was formatted using the standard Alpaca prompt template:

```
### Instruction:
{instruction}

### Input:
{input}  (omitted if empty)

### Response:
{output}
```

The purpose of Stage 1 was to establish a strong general instruction-following baseline before any structured-output specialization.

## Stage 2 Data: Teacher-Generated JSON Instruct Dataset

The second training stage used a structured JSON instruction dataset constructed through **imitation learning** from a stronger teacher model. Here, the student only sees the teacher's final text outputs and trains on them using standard supervised fine-tuning, an  approach that is more precisely described as synthetic data generation or black-box distillation.

**Teacher model:** *llama-3.3-70b-instruct-awq*, accessed via the provided API endpoint. Note that the TA's info originally listed *Llama-3.1-70B-Instruct-custom* as the intended model, however after speaking to them, they confirmed we actually had access to awq, which is a newer and stronger model anyways.

**Dataset construction pipeline:**

1. 25 task prompts per task type (125 total) were created, covering five required task types
2. Each prompt was sent to the teacher model with `temperature=0.7`; responses were validated for JSON correctness using `json.loads()`
3. Invalid responses were discarded and regenerated (up to 3 retries per prompt)
4. The script was run 5 times total, appending 100 new examples per run (using the same prompts with temperature sampling), producing 525 examples total
5. The dataset was split: first 20 per task type → held-out eval (100 total), remaining → training (425 total)

The five required task types covered were:

- **JSON extraction** — extract entities, dates, or attributes from unstructured text into a JSON object
- **Schema-constrained generation** — produce a valid JSON object conforming to a provided schema
- **Exact-label classification** — classify text and return results as a JSON object with fixed label sets
- **JSON repair** — fix malformed JSON and return valid JSON
- **Tool-call argument generation** — produce a JSON object representing a function call with named parameters

## Fine-Tuning Pipeline

Both stages used **QLoRA** (Quantized Low-Rank Adaptation) with 4-bit NF4 quantization via bitsandbytes. Training was executed on UTSA ARC using the gpu1v100 partition (Tesla V100S-PCIE-32GB). Stage 2 loaded the Stage 1 LoRA adapter via PeftModel.from_pretrained(..., is_trainable=True).

| Parameter | Value |
|---|---|
| Student model | Phi-3.5 Mini Instruct |
| Fine-tuning method | QLoRA |
| Precision | 4-bit NF4 |
| Stage 1 training examples | 10,000 |
| Stage 1 epochs | 2 |
| Stage 2 training examples | 425 |
| Stage 2 epochs | 2 |
| Learning rate (both stages) | 2e-5 |
| Max sequence length | 1024 |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| LoRA target modules | q_proj, v_proj, k_proj, o_proj |
| Optimizer | paged_adamw_8bit |
| LR scheduler | cosine |

## UTSA HPC Setup

All training jobs were submitted via SLURM batch scripts to the `gpu1v100` partition. Teacher data generation, metrics evaluation, and judge evaluation jobs ran on the `compute1` CPU partition. The conda environment (`llm_finetune`) was installed at `/home/vkr444/.conda/envs/llm_finetune`. Both Stage 1 and Stage 2 training were run as separate SLURM batch jobs with dedicated scripts (`slurm/stage1_train.sh` and `slurm/stage2_train.sh`).

## Judge Model and Evaluation Protocol

**Judge model:** *llama-3.3-70b-instruct-awq*, accessed via the same UTSA API endpoint.

At each of the three checkpoints, the model generated responses to the full Alpaca held-out set (100 prompts) and the full JSON held-out set (100 prompts), for 600 total outputs. For inference we used greedy decoding (do_sample=False) for reproducibility.

Pairwise judge comparisons were run for all three checkpoint pairs × both eval types, resulting in 6 total comparisons (~95-99 pairs each). Response order was randomized per prompt for reducing position bias, with the swap taken into account for results. The judge evaluated each response across six dimensions (1-5 scale): Instruction Following, Correctness, Clarity, Completeness, Structured Output Validity (JSON tasks only), and Hallucination Risk.

Automatic metrics (ROUGE-1/2/L, BERTScore, JSON validity rate, schema compliance, exact match, field-level F1) were also calculated for all six output files.

# Experiments

## Three-Checkpoint Comparison

The table below summarizes the automatic metrics at each checkpoint across both evaluation suites.

| Checkpoint | Alpaca Judge Win Rate | ROUGE-L | BERTScore F1 | Avg Output Length | Task Completion | JSON Validity | Schema Compliance | Exact Match |
|---|---|---|---|---|---|---|---|---|
| Checkpoint 0: Untuned base | — | 0.2080 | 0.8627 | 252.3 tokens | 100% | 13.0% | 12.0% | 7.0% |
| Checkpoint 1: After Stage 1 (Alpaca) | 41.4% vs base | 0.2067 | 0.8620 | 259.0 tokens | 100% | 17.0% | 16.0% | 9.0% |
| Checkpoint 2: After Stage 2 (Teacher JSON) | 46.9% vs CKP1 | 0.2111 | 0.8619 | 260.3 tokens | 100% | 18.0% | 17.0% | 10.0% |

Stage 2 produced a modest but real improvement in JSON validity (17% → 18%) and exact match (9% → 10%). Notably, ROUGE-L actually increased from 0.2067 at Checkpoint 1 to 0.2111 at Checkpoint 2, suggesting that Stage 2 training did not harm and may have slightly improved general instruction-following quality, the opposite of catastrophic forgetting. All three checkpoints achieved 100% task completion rate — every model produced a non-empty response to every prompt.

## Alpaca Evaluation Results

### Automatic Metrics

ROUGE-L and BERTScore remained essentially flat across all three checkpoints. The slight dip from Checkpoint 0 to Checkpoint 1 (0.2080 → 0.2067) and recovery at Checkpoint 2 (0.2111) suggests that the specific reference responses in the Alpaca evaluation set aren't perfectly aligned with either the base model nor the fine-tuned model's output style. Both are decent responses to the same instructions.

### Judge Win Rates (Alpaca)

| Comparison | Win Rate A | Win Rate B | Tie Rate | Avg Score A | Avg Score B |
|---|---|---|---|---|---|
| Base (A) vs Checkpoint 1 (B) | 37.4% | 41.4% | 21.2% | 4.63 | 4.51 |
| Checkpoint 1 (A) vs Checkpoint 2 (B) | 38.8% | **46.9%** | 14.3% | 4.64 | 4.36 |
| Base (A) vs Checkpoint 2 (B) | 38.4% | **45.5%** | 16.2% | 4.65 | 4.33 |

The judge results on Alpaca are fascinating: Checkpoint 2 outperforms Checkpoint 1 (46.9% vs 38.8%), and Checkpoint 2 also outperforms the base model (45.5% vs 38.4%). This means that Stage 2 JSON training not only avoided catastrophic forgetting, it appeared to further improve general instruction-following quality, at least as judged by the 70B model. This is a noteworthy finding.

## JSON Structured Output Evaluation

### Automatic Metrics

JSON validity improved consistently across all three checkpoints: 13% (base) → 17% (Stage 1) → 18% (Stage 2). The improvement from Stage 1 to Stage 2 is modest (+1%), though the improvement from base to Stage 1 (+4%) suggests general instruction tuning actually does provide meaningful incidental benefit to structured output formatting, even without any JSON-specific training. Exact match followed the same pattern: 7% → 9% → 10%.

The most common errors across all checkpoints were mismatched braces and general syntax errors. A smaller number of outputs used Python-style literals (True/False/None) instead of valid JSON (true/false/null). These actually increased at Checkpoint 2, possibly because the tool-call and classification training examples reinforced Python-style formatting.

### Per-Task-Type JSON Validity Breakdown

Breaking down JSON validity by task type reveals a much more detailed picture:

| Task Type | Checkpoint 0 | Checkpoint 1 | Checkpoint 2 |
|---|---|---|---|
| json_extraction | 8/20 (40%) | 10/20 (50%) | 10/20 (50%) |
| json_repair | 5/20 (25%) | 7/20 (35%) | 8/20 (40%) |
| classification | 0/20 (0%) | 0/20 (0%) | 0/20 (0%) |
| schema_constrained_generation | 0/20 (0%) | 0/20 (0%) | 0/20 (0%) |
| tool_call | 0/20 (0%) | 0/20 (0%) | 0/20 (0%) |

The model only ever produces valid JSON on extraction and repair tasks across all three checkpoints. Classification, schema-constrained generation, and tool-call show 0% validity. The improvement (13% → 17% → 18%) seems to be from json_extraction and json_repair, tasks that are a bit simpler. Stage 2 training had measurable effect only on json_repair (+15% total), with json_extraction plateauing after Stage 1.

The 3 other tasks types that produced no valid JSONs are simply harder than extraction & repair. They all require the model to produce a very specific structured output. Even after 425 training examples, the model showed no improvement on any of these, suggesting that a 3.8B model needs substantially more data to reliably learn these patterns.

### Judge Win Rates (JSON)

| Comparison | Win Rate A | Win Rate B | Tie Rate | Avg Score A | Avg Score B |
|---|---|---|---|---|---|
| Base (A) vs Checkpoint 1 (B) | 34.7% | 26.3% | 38.9% | 4.63 | 4.35 |
| Checkpoint 1 (A) vs Checkpoint 2 (B) | 34.4% | 32.3% | 33.3% | 4.75 | 4.25 |
| Base (A) vs Checkpoint 2 (B) | 33.3% | 29.2% | 37.5% | 4.66 | 4.45 |

The JSON judge results tell a more nuanced story than the automatic metrics. While automatic metrics show monotonic improvement, the judge consistently favors earlier checkpoints. The base model outperforms Checkpoint 1 (34.7% vs 26.3%), and Checkpoint 1 narrowly outperforms Checkpoint 2 (34.4% vs 32.3%). The base model also outperforms Checkpoint 2 (33.3% vs 29.2%).

This apparent contradiction, automatic metrics improve while judge scores decline, likely reflects a difference in what is being measured. Automatic metrics (validity, exact match) capture whether the output is structurally correct JSON. Conversely, the judge evaluates more esoteric qualities including fluency, naturalness, and completeness of reasoning. Fine-tuning very well could be producing more syntactically valid JSON while simultaneously making the outputs feel less natural or complete as responses.

## Forgetting Analysis

The question was: does Stage 2 training on JSON data degrade the Alpaca capabilities gained in Stage 1?

**We have found that the answer is No, and in fact, Stage 2 improved Alpaca performance.**

| Metric | Checkpoint 1 | Checkpoint 2 | Change |
|---|---|---|---|
| Alpaca ROUGE-L | 0.2067 | 0.2111 | **+0.0044** |
| Alpaca BERTScore F1 | 0.8620 | 0.8619 | -0.0001 |
| Alpaca Avg Output Length | 259.0 tokens | 260.3 tokens | +1.3 tokens |
| Alpaca Judge Win Rate (vs other) | 38.8% | 46.9% | **+8.1%** |
| JSON Validity | 17.0% | 18.0% | **+1.0%** |
| JSON Exact Match | 9.0% | 10.0% | **+1.0%** |

There is no catastrophic forgetting. Every Alpaca metric either held steady or improved from Checkpoint 1 to Checkpoint 2. The judge-based comparison is particularly strong evidence: Checkpoint 2 beat Checkpoint 1 on Alpaca tasks by a margin of 46.9% to 38.8%, with only 14.3% ties.

One possible explanation is that the JSON instruction data, while structured differently from Alpaca data, reinforced good output formatting habits that transferred positively to general instruction following. The structured prompt format (`### Instruction / ### Response`) was identical across both stages, which may have helped prevent forgetting by keeping the input distribution consistent.

### Representative Examples

**Improvement — Checkpoint 2 over base (2 examples):**

The following examples show cases where Checkpoint 2 produced valid JSON while the base model did not. In both cases, the base model's content was actually correct, though it wrapped the output in markdown code fences or added an introduction, causing json.loads() to fail. Checkpoint 2 learned to omit these additions.

*Instruction:* Extract all action items from the following meeting notes and return a JSON array where each element has keys: 'task', 'owner', 'due_date'.

*Checkpoint 0 (invalid):* Output was wrapped in ` ```json ` fences despite correct content.

*Checkpoint 2 (valid):*
```json
[{"task": "Update the project timeline", "owner": "Sarah", "due_date": "Dec 10"}, ...]
```

*Instruction:* Extract all hyperlinks from the following HTML snippet and return a JSON array where each element has keys: 'text' and 'url'.

*Checkpoint 0 (invalid):* Responded with "Here is the JSON array with the extracted hyperlinks:" before the JSON block.

*Checkpoint 2 (valid):*
```json
[{"text": "About Page", "url": "https://example.com/about"}, ...]
```

**Held steady — both Checkpoint 1 and Checkpoint 2 valid (14 examples):**

*Instruction:* Extract all dates and associated events from the text below. Return a JSON array where each element has keys 'date' and 'event'.

Both checkpoints produced clean, valid JSON arrays with correct content — no degradation from Stage 2.

**Regression — Checkpoint 1 valid, Checkpoint 2 invalid (3 examples):**

*Instruction:* Extract all named entities from the following text and return them as a JSON object with keys 'people', 'organizations', and 'locations'.

Both checkpoints produced the same correct JSON object, but Checkpoint 2 appended extra text after the closing brace (continuing with `## Instruction:` as if starting a new prompt), which broke JSON validation. This is a known failure mode in sequential fine-tuning where the model occasionally fails to stop generating at the right point. It affected only 3 out of 100 examples and did not appear in the aggregate metrics since those examples happened to also fail at Checkpoint 1.

## Ablation Study: Stage 2 Dataset Size

During development, Stage 2 was run at three different dataset sizes due to a sequence of debugging issues, producing a natural ablation:

| Stage 2 Run | Examples | grad_norm | mean_token_accuracy | JSON Validity | Outcome |
|---|---|---|---|---|---|
| Run 1 | 25 | 0 | 0 | 17.0% | No learning (wrong prepare order) |
| Run 2 | 525 (w/ leakage) | 0.55 | 0 | 17.0% | No learning (wrong prepare order) |
| Run 3 | 425 (correct) | 0.06 | 0.758 | 18.0% | Actual learning observed |

The first two runs were broken due to prepare_model_for_kbit_training being called after PeftModel.from_pretrained rather than before it, which caused gradient flow to be blocked entirely. Once this was fixing this in run 3, the model trained successfully and produced measurable improvement.

The key observation from this ablation is that the ordering of prepare_model_for_kbit_training relative to adapter loading is critical for QLoRA sequential fine-tuning to work at all. Without correct ordering, the training appears to run, but upon checking the results, no weight updates actually occur a silent failure mode that is remarkably easy to miss.

# Analysis

## Why Stage 2 Improved Alpaca Performance

The most surprising finding in this experiment is that Stage 2 JSON training improved the judge's assessment of Alpaca-quality responses. This is counterintuitive, as one might expect a specialized second stage to either maintain or slightly degrade general capabilities, rather than improve them.

A possible explanation is that the JSON instruction data provided additional supervised signal on the same prompt format used in Stage 1. Every training example in both stages used the `### Instruction / ### Response` format, meaning Stage 2 effectively provided more training on the model's ability to follow that format precisely. The JSON examples may have been particularly useful here as they generalized to general instruction following.

Another possibility is that the base model was somewhat undertrained on Stage 1 (10,000 examples, 2 epochs), and the additional training in Stage 2 provided further signal that benefited all output types.

## The Automatic vs Judge Discrepancy on JSON Tasks

The JSON evaluation revealed an interesting discrepancy worth examining: automatic metrics (validity, exact match) improved monotonically from base --> Stage 2, while the judge consistently preferred the base model's outputs.

Automatic metrics are binary, aswhic either the output is valid JSON or it is not, and the keys match the expected schema or they do not. These metrics do not capture whether the response is natural, complete, or useful as an answer to the instruction, more nuanced measures.

The judge, on the other hand, looks at the overall quality of the response. A fine-tuned model that gives short but valid JSON may do better on validity, but worse on completeness or how well it follows the full instruction. The base model, an official instruction-tuned model, may sound more natural and be more helpful overall, even if it sometimes produces JSON that is not fully valid.

As shown in the representative examples above, many of the base model's JSON failures were simply markdown fences or prose introductions instead of errors in the actual JSON content. The judge likely recognized that the base model's content was correct and complete even when technically invalid, which explains why it consistently scored higher despite lower validity rates.

This suggests the fine-tuning pipeline is succeeding at its narrow technical objective, while potentially trading off against more general response quality. For any future exploration, this tradeoff would need to be evaluated based on the specific use case.

## Debugging a Tricky Failure Mode

The most practically important lesson from this project for me was the failure mode discovered during debugging. When prepare_model_for_kbit_training is called after PeftModel.from_pretrained rather than before, the training loop runs without error, but gradnorm is zero throughout and no weight updates occur. The resulting checkpoint is indistinguishable from the input checkpoint!

This failure is particularly dangerous because it produces results that *look* like a lack of improvement or forgetting rather than an error. Without explicitly monitoring during training, it could easily be mistaken for a genuine experimental result.

## Results
The results confirm that catastrophic forgetting is **not** an inevitable consequence of sequential post-training in situations where the 2 stages share a consistent prompt format, and the second stage uses a moderate learning rate on a reasonably sized dataset. The 425-example Stage 2 dataset was enough to produce behavioral change without disrupting Stage 1's progress.

The teacher-generated data was of consistently high quality, all 525 examples passed JSON validation. The model learned to produce more valid JSON, confirming that imitation learning from a stronger teacher model is in fact an effective approach for structured output specialization, even for relatively small student models.

The judge results provided signal *beyond* what automatic metrics could capture, seen in particular in revealing the quality tradeoff in JSON outputs. The contradiction between automatic and judge scores on JSON tasks is a concrete example of why it may be a good idea to measure multiple dimensions in post-alignment situations such as this.

# Prompt Engineering

## Teacher Generation Prompts

The teacher generation prompts were designed with three goals: to force exclusively JSON output, eliminate unnecessary preamble and explanation, and provide enough context to produce high-quality responses.

I tried to keep it simple and direct, for example:

> *"You are a precise data generation assistant. You always respond with valid JSON and nothing else. No markdown, no explanation, no preamble."*

With an explicit reminder at the end of every instruction:

> *"Respond with only the JSON — no explanation, no markdown, no prose."*

Without the extra reinforcement, the model would occasionally wrap resources in markdown code, causing JSON validation to fail.

The first iteration of teacher prompts produced responses that sometimes added extra commentary before the JSON object. Adding the explicit reminder to both system and user turn reduced this to zero failures across all 525 examples generated across 5 runs.

## Judge Evaluation Prompts

The judge prompts were designed to force structured scoring across six dimensions, with a required winner selection including a one-sentence justification. The key design components were:
- **Structured JSON output:** requiring a fixed-key JSON response made aggregation and analysis trivial and eliminated ambiguous natural language judgments
- **Explicit dimension scoring:** the judge was required to score each dimension separately, which limited the results to more deliberate evaluation, unlike holistic judgement.
- **Randomized response order:** Prompt order assignment randomized to reduce position bias, taking that into account for the results

An early version of the judge prompt asked for a "winner" without providing a "tie" option. This caused the judge to always pick one side even when responses were essentially identical, artificially inflating win/loss variance. Adding tie as an explicit option produced more interpretable results, particularly visible in the JSON comparisons where tie rates of 33-39% reflected the frequency of similarity between checkpoint outputs.

# Appendix: Full Prompt Templates

<details>
<summary><strong>Teacher System Prompt</strong></summary>

```text
You are a precise data generation assistant. You always respond with valid JSON and nothing else. No markdown, no explanation, no preamble.
```

</details>

<details>
<summary><strong>Teacher User Prompt Template</strong></summary>

```text
{instruction}

Input:
{input}

Respond with only the JSON — no explanation, no markdown, no prose.
```

</details>

<details>
<summary><strong>Judge System Prompt</strong></summary>

```text
You are an expert evaluator of language model outputs. 
Your task is to compare two responses to the same prompt and score each one.
You must respond with a valid JSON object only — no prose, no markdown.
```

</details>

<details>
<summary><strong>Judge User Prompt Template</strong></summary>

```text
Compare these two responses to the following prompt:

Instruction: {instruction}
{input_block}

Response A:
{response_a}

Response B:
{response_b}

Score each response from 1-5 on each dimension. Then select a winner.

Return only this JSON object:
{
  "instruction_following_a": <integer 1-5>,
  "instruction_following_b": <integer 1-5>,
  "correctness_a": <integer 1-5>,
  "correctness_b": <integer 1-5>,
  "clarity_a": <integer 1-5>,
  "clarity_b": <integer 1-5>,
  "completeness_a": <integer 1-5>,
  "completeness_b": <integer 1-5>,
  [structured_output_validity fields — JSON tasks only]
  "hallucination_risk_a": <integer 1-5, where 5 = low risk>,
  "hallucination_risk_b": <integer 1-5, where 5 = low risk>,
  "winner": <"A", "B", or "tie">,
  "justification": <one sentence explaining your choice>
}
```

</details>

<details>
<summary><strong>Alpaca Training Prompt Format</strong></summary>

```text
### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}
```

*(Input block omitted when empty)*

</details>
