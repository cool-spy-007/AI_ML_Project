# Part 4 — LLM-Powered Feature: Model Prediction Explanation Pipeline

**Chosen track: (C) Model Prediction Explanation Pipeline.**

Loads `best_model.pkl` from Part 3, runs `.predict()` / `.predict_proba()` on
three hand-crafted employees, and asks an LLM to turn each prediction into a
structured, schema-validated JSON explanation for an HR manager.

## Files in this submission
```
part4_llm_feature.ipynb          Notebook implementing the LLM-powered feature
best_model.pkl                   Model loaded by this pipeline (from Part 3)
part4_demo_table.csv             3-row demonstration table (input/output/validation)
part4_temperature_ab_table.csv   Temperature A/B comparison table
requirements.txt
```

## API setup
- The API key is read from the **`LLM_API_KEY` environment variable** — never
  hardcoded anywhere in the notebook or repo.
- `call_llm(system_prompt, user_prompt, temperature=0.0, max_tokens=1500)`
  builds the `{model, messages, temperature, max_tokens}` JSON payload, sends
  `Authorization: Bearer <key>` + `Content-Type: application/json` headers,
  and `POST`s to the provider. 
- The function includes dynamic backup logic that queries OpenRouter's live model 
  list endpoint (`https://openrouter.ai/api/v1/models`) to find free models at runtime, 
  looping through fallback models sequentially to guarantee service availability.

## Sandbox & Live execution note
The notebook includes a `MOCK_MODE` toggle switch to bypass networking restrictions when 
needed. In this committed version, **`MOCK_MODE = False`**, meaning the pipeline successfully 
connects over the live network to OpenRouter. It dynamically fetches free available endpoints 
and successfully executes end-to-end using the live **`tencent/hy3:free`** model.

## Prompt design (zero-shot, per Track C spec)

**System prompt (verbatim):**
```
You are an HR analytics assistant. You will be given an
employee's feature values, a machine learning model's predicted class
(0 = will stay, 1 = will leave), and the model's predicted probability of
attrition. Explain the prediction in plain language for an HR manager.
Output ONLY a single valid JSON object (no markdown, no commentary) with
exactly these fields:
{
  "prediction_label": "string, e.g. 'Likely to Leave' or 'Likely to Stay'",
  "confidence_level": "low|medium|high",
  "top_reason": "string, the single most important driver of this prediction",
  "second_reason": "string, the second most important driver",
  "next_step": "string, one concrete recommended HR action"
}
```

**User prompt template (verbatim):**
```
Employee feature values: {feature_json}
Predicted class: {predicted_class} (0=stay, 1=leave)
Predicted probability of leaving: {predicted_probability}

Explain this prediction as the JSON object described in your instructions.

**Why temperature=0:** The goal is a reproducible explanation of a
deterministic model output. At temperature 0 the model always picks its
highest-probability next token, so repeated calls on the same input return
consistent, structured JSON — exactly what a schema-validated pipeline needs.

## Temperature A/B comparison (temp=0 vs temp=0.7)

| Input | Key difference |
|---|---|
| Employee 1 | Same facts (label, confidence), slightly reworded `top_reason`/`next_step` phrasing at temp=0.7 |
| Employee 2 | Same facts, reworded phrasing at temp=0.7 |
| Employee 3 | Same facts, reworded phrasing at temp=0.7 |

(Full raw outputs in `part4_temperature_ab_table.csv` and the notebook.)
Temperature=0 always selects the single highest-probability next token, so
repeated calls converge to the same output; temperature=0.7 samples from a
wider slice of the model's probability distribution, so wording varies between
calls even though the underlying facts (predicted class/probability) are
unchanged.

## Structured output handling & validation
JSON schema with 5 required scalar fields: `prediction_label`,
`confidence_level` (enum low/medium/high), `top_reason`, `second_reason`,
`next_step`. Every LLM response is `.strip()`-ped, parsed with `json.loads()`
inside a `try/except json.JSONDecodeError`, then checked with
`jsonschema.validate()` inside a `try/except jsonschema.ValidationError`. Any
failure prints the error message and returns a fallback dict with all 5 fields
set to `None`.

## Guardrail
`has_pii()` regex-checks the user prompt for emails/phone numbers before every
`call_llm()` call. Demonstrated on:
- a **clean** input → guardrail passes it through to the LLM call, and
- an input containing `jane.doe@example.com` → correctly **blocked**, printing
  `"Input blocked: PII detected."` and returning `None` without calling the LLM.

## Three-row demonstration table (Live Model Output)

| Input | LLM Output (temp=0) | Valid JSON | Guardrail |
|---|---|---|---|
| **Employee 1**<br>*(Sales Exec, high overtime, low satisfaction)* | `{"prediction_label": "Likely to Leave", "confidence_level": "medium", "top_reason": "Low job satisfaction (rated 1 out of 4)", "second_reason": "Working overtime (Yes)", "next_step": "Schedule a retention meeting to discuss workload and satisfaction, and explore overtime reduction or role enrichment"}` | pass | PASSED |
| **Employee 2**<br>*(Senior Manager, long tenure, high satisfaction)* | `{"prediction_label": "Likely to Stay", "confidence_level": "high", "top_reason": "Long tenure of 15 years at the company, showing strong commitment", "second_reason": "High job satisfaction (4/4) and no overtime, indicating good work-life balance", "next_step": "Assign mentorship or succession planning responsibilities to leverage this stable senior manager's experience"}` | pass | PASSED |
| **Employee 3**<br>*(HR, mid-tenure, moderate satisfaction)* | `{"prediction_label": "Likely to Stay", "confidence_level": "high", "top_reason": "No overtime work reduces burnout risk", "second_reason": "Five years of tenure indicates stable commitment", "next_step": "Conduct a routine career development check-in to sustain engagement"}` | pass | PASSED |

(Full saved execution JSON strings are recorded in `part4_demo_table.csv`.)

## Acceptance criteria checklist
- [x] `call_llm` implemented and demonstrated with a test prompt returning a visible response.
- [x] System prompt and user prompt template written out verbatim above.
- [x] Core Track C pipeline runs top-to-bottom without errors: model load → `encode_record` → `.predict()` / `.predict_proba()` → LLM explanation → schema validation.
- [x] PII guardrail correctly blocks the email-containing input and allows the clean input through.
- [x] Three-row demonstration table present above with live structured text tracking model predictions.
- [x] `temperature=0` used, with rationale explained above.
- [x] API key stored in an environment variable, loaded securely via `python-dotenv`.
- [x] Temperature A/B comparison table present with explanatory paragraph; both temp=0 and temp=0.7 demonstrated.
- [x] JSON schema has 5 required scalar fields; `jsonschema.validate()` called after every response; `ValidationError` caught and printed; fallback applied on failure.
- [x] No hardcoded API keys anywhere in the codebase.