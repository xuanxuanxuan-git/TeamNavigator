## 1. Create the Conda environment

From the repository root:

```bash
conda env create -f prompt_demo_environment.yml
conda activate team-navigator
```
## 2. Configure Azure OpenAI

Use the Azure resource endpoint without `/openai/v1`; the script appends that path.
`AZURE_OPENAI_DEPLOYMENT` is your deployment name, not necessarily the public model ID.

```bash
export AZURE_OPENAI_ENDPOINT="https://YOUR-RESOURCE-NAME.openai.azure.com"
export AZURE_OPENAI_API_KEY="YOUR-AZURE-OPENAI-KEY"
export AZURE_OPENAI_DEPLOYMENT="YOUR-DEPLOYMENT-NAME"
```

## 3. Validate the sample without making API requests

```bash
python appendix_team_navigator_template.py \
  appendix_sample_case_demo.json \
  --validate-case-only
```

## 4. Run the complete demonstration

```bash
python appendix_team_navigator_template.py \
  appendix_sample_case_demo.json \
  --output team_navigator_result.json
```

The result clearly separates:

- `stage_1_ai_pre_meeting_brief` — AI output;
- `stage_2_simulated_specialist_inputs` — simulated human inputs from separately
  prompted role agents;
- `stage_3_ai_discussion_map` — AI facilitation output; and
- `next_step` — assessment and decision owned by the human MDT.

To use fewer agents during development, pass roles in speaking order:

```bash
python appendix_team_navigator_template.py \
  appendix_sample_case_demo.json \
  --roles Radiologist Pathologist "Colorectal surgeon" \
  --output team_navigator_short_result.json
```