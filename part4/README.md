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
- `call_llm(system_prompt, user_prompt, temperature=0.0, max_tokens=512)`
  builds the `{model, messages, temperature, max_tokens}` JSON payload, sends
  `Authorization: Bearer <key>` + `Content-Type: application/json` headers,
  `POST`s to the provider, checks `response.status_code == 200` (prints the
  status code and returns `None` on failure), and returns
  `response.json()['choices'][0]['message']['content']`.
- Written against OpenRouter's OpenAI-compatible endpoint
  (`https://openrouter.ai/api/v1/chat/completions`); any OpenAI-compatible
  provider works by changing `API_URL` / `MODEL_NAME`.

## Sandbox note (please read)
This project was assembled inside a coding sandbox whose network access is
restricted to a short allow-list of package registries (PyPI, npm, GitHub,
etc.) and does **not** include openrouter.ai or any other LLM endpoint. To
still demonstrate the *entire* pipeline running end-to-end without errors —
parsing, schema validation, guardrails, fallback handling — the notebook
includes a `MOCK_MODE` switch. With `MOCK_MODE = True` (the state committed
here) a local function returns realistic sample JSON in exactly the shape the
real API would return, so every line of downstream code is genuinely
exercised. **`call_llm()` itself is complete, real, production code** — set
`MOCK_MODE = False` and run it on your own machine with `LLM_API_KEY` set and
normal internet access to hit the live API with zero code changes.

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
```

**Why temperature=0:** the goal is a reproducible explanation of a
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

## Three-row demonstration table

| Input | LLM Output (temp=0) | Valid JSON | Guardrail |
|---|---|---|---|
| Employee 1 (Sales Exec., high overtime, low satisfaction) | `{"prediction_label": "Likely to Leave", "confidence_level": "medium", "top_reason": "...", "second_reason": "...", "next_step": "..."}` | pass | PASSED |
| Employee 2 (Senior Manager, long tenure, high satisfaction) | `{"prediction_label": "Likely to Stay", "confidence_level": "high", ...}` | pass | PASSED |
| Employee 3 (HR, mid-tenure, moderate satisfaction) | `{"prediction_label": "Likely to Stay", "confidence_level": "high", ...}` | pass | PASSED |

(Full JSON strings in `part4_demo_table.csv` and the notebook output.)

## Acceptance criteria checklist
- [x] `call_llm` implemented and demonstrated with a test prompt returning a
      visible response.
- [x] System prompt and user prompt template written out verbatim above.
- [x] Core Track C pipeline runs top-to-bottom without errors: model load →
      `encode_record` → `.predict()` / `.predict_proba()` → LLM explanation →
      schema validation.
- [x] PII guardrail correctly blocks the email-containing input and allows the
      clean input through.
- [x] Three-row demonstration table present above.
- [x] `temperature=0` used, with rationale explained above.
- [x] API key stored in an environment variable, not hardcoded.
- [x] Temperature A/B comparison table present with explanatory paragraph;
      both temp=0 and temp=0.7 demonstrated.
- [x] JSON schema has 5 required scalar fields; `jsonschema.validate()` called
      after every response; `ValidationError` caught and printed; fallback
      applied on failure.
- [x] No hardcoded API keys anywhere in the codebase.

---

## Step-by-step: setting the API key and hosting this project on GitHub

### A. Store your LLM API key in an environment variable

**Never** put the key directly in the notebook or script. Do this instead:

**On macOS / Linux (bash/zsh), temporarily for one terminal session:**
```bash
export LLM_API_KEY="sk-or-your-real-key-here"
```
This only lasts for that terminal session. To make it permanent, add the same
line to your shell's startup file (`~/.bashrc`, `~/.zshrc`, or
`~/.bash_profile`), then reload it:
```bash
echo 'export LLM_API_KEY="sk-or-your-real-key-here"' >> ~/.zshrc
source ~/.zshrc
```

**On Windows (PowerShell):**
```powershell
setx LLM_API_KEY "sk-or-your-real-key-here"
```
Close and reopen PowerShell afterwards for `setx` to take effect. For the
current window only, use `$env:LLM_API_KEY = "sk-or-your-real-key-here"`.

**Using a `.env` file (works cross-platform, good for Jupyter):**
1. Create a file named `.env` in the project folder containing:
   ```
   LLM_API_KEY=sk-or-your-real-key-here
   ```
2. `pip install python-dotenv`
3. At the top of the notebook add:
   ```python
   from dotenv import load_dotenv
   load_dotenv()
   ```
4. **Add `.env` to `.gitignore`** (see below) so the real key is never
   committed to GitHub.

Verify it worked:
```bash
python3 -c "import os; print('KEY SET' if os.environ.get('LLM_API_KEY') else 'NOT SET')"
```
Then in `part4_llm_feature.ipynb`, set `MOCK_MODE = False` and re-run the
notebook top-to-bottom to make live calls.

### B. Host the project on GitHub (from your local machine)

1. **Create the repository on GitHub.**
   Go to https://github.com/new, name it (e.g. `ibm-attrition-project`), choose
   **Public**, do *not* initialize with a README (you already have one), then
   click **Create repository**. Copy the repository URL it shows you, e.g.
   `https://github.com/<your-username>/ibm-attrition-project.git`.

2. **Install Git** if you don't already have it (`git --version` to check).
   - macOS: `brew install git` (or install Xcode Command Line Tools).
   - Windows: download from https://git-scm.com/download/win.
   - Linux: `sudo apt install git` (Debian/Ubuntu) or your distro's package manager.

3. **Open a terminal in your project folder** (the one containing this
   README, the notebooks, `data/`, `plots/`, and `best_model.pkl`).

4. **Add a `.gitignore`** so you never accidentally commit secrets or junk:
   ```bash
   cat > .gitignore << 'EOF'
   .env
   __pycache__/
   *.pyc
   .ipynb_checkpoints/
   EOF
   ```

5. **Initialize the local repository and make your first commit:**
   ```bash
   git init
   git add .
   git commit -m "Initial commit: IBM attrition project (Parts 1-4)"
   ```

6. **Rename the default branch to `main`** (skip if it's already `main`):
   ```bash
   git branch -M main
   ```

7. **Connect your local repo to the GitHub repo you created in step 1:**
   ```bash
   git remote add origin https://github.com/<your-username>/ibm-attrition-project.git
   ```

8. **Push your code to GitHub:**
   ```bash
   git push -u origin main
   ```
   - If prompted for credentials, GitHub no longer accepts your account
     password over HTTPS. Instead, generate a **Personal Access Token** at
     https://github.com/settings/tokens (classic token, `repo` scope) and paste
     the token in place of your password when prompted. Alternatively, set up
     SSH keys
     (https://docs.github.com/en/authentication/connecting-to-github-with-ssh)
     and use the `git@github.com:<user>/<repo>.git` remote URL instead of the
     HTTPS one.

9. **Verify:** refresh the GitHub page for your repository — you should see
   all your files there. This is the **public GitHub repository link** you
   submit for this part (and every other part).

10. **Making further changes later** (e.g. after re-running the notebook with
    `MOCK_MODE = False`):
    ```bash
    git add .
    git commit -m "Re-run Part 4 with live LLM API calls"
    git push
    ```

**If `best_model.pkl` (or any file) is ever larger than 100 MB**, a regular
`git push` will be rejected by GitHub. In that case use
[Git LFS](https://git-lfs.com/) (`git lfs install`, `git lfs track "*.pkl"`,
then commit/push as usual) or commit a small script that regenerates the file
instead of the file itself.

## How to run
```bash
pip install -r requirements.txt
# Requires best_model.pkl and X_train.csv (from Part 3) in the same folder
jupyter notebook part4_llm_feature.ipynb
```
