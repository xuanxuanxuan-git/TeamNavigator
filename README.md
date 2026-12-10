# Team Navigator

[![arXiv][arxiv-shield]][arxiv]
[![Website][website-shield]][website]

An interactive companion to the

> Team Navigator:
> An LLM-powered Facilitator for Group Deliberation
> in Multidisciplinary Team Meetings

research paper by Yueqing Xuan, Kacper Sokol and Danula Hettiachchi,
published in the *Workshop on Human-Centered and Responsible LLMs for
Agency-Preserving Intelligent User Interfaces (HUMANE-LLM)* co-located with
the 2027 ACM Conference on Intelligent User Interfaces (ACM IUI).

Team meetings in high-stakes settings such as clinical care are often
undermined by time pressure, social dynamics and inadequate preparation.
Team Navigator is an LLM-powered facilitator for multidisciplinary team (MDT)
meetings that supports the team's deliberation without making decisions on its
behalf.
Before the meeting, it prepares a concise case brief that flags missing,
conflicting or unclear information.
During the meeting, it organises the courses of action proposed by the
specialists, attributes supporting and opposing arguments to the people who
made them and highlights evidence that is still missing.
The final decision remains with the clinical team.

A [**live demo**][website] based on the worked example presented in the paper
is available at <https://xuanxuanxuan-git.github.io/TeamNavigator/>.
It lets you step through a simulated MDT meeting on a synthetic early-stage
breast cancer case, from the patient record and the AI-generated case brief,
through the contributions of five LLM-simulated specialists,
to Team Navigator's map of the candidate options and the team's decision.
Every identifier on the page can be clicked to trace a claim, issue or option
back to the evidence it rests on.

## Worked example code

The data shown in the demo was generated with the prompt-based prototype
described in the paper and implemented in
`team_navigator_template.py`.
Using Azure OpenAI, it runs the full pipeline:

1. Team Navigator writes a pre-meeting case brief from the patient record;
2. separately prompted agents simulate five specialists
   (breast surgeon, radiologist, pathologist, medical oncologist and
   clinical nurse specialist), each speaking in turn and seeing
   the preceding discussion; and
3. Team Navigator turns the discussion into a map of candidate options with
   supporting, opposing and missing evidence.

```text
.
├── sample_case_demo_input.json -> docs/data/sample_case_demo_input.json
├── team_navigator_result.json  -> docs/data/team_navigator_result.json
├── team_navigator_template.py           # Team Navigator pipeline and prompts
├── RUN_PROMPT_DEMO.md                   # Detailed run instructions
└── prompt_demo_environment.yml          # Conda environment
```

The two JSON files in the root are symlinks to the data used by the web
application so the code and the demo always share the same case and result.

To reproduce the worked example, create the Conda environment and set the
Azure OpenAI credentials:

```sh
conda env create -f prompt_demo_environment.yml
conda activate team-navigator

export AZURE_OPENAI_ENDPOINT="https://***.openai.azure.com"
export AZURE_OPENAI_API_KEY="***"
export AZURE_OPENAI_DEPLOYMENT="***"
```

Then validate the input case, which makes no API requests, and run
the pipeline:

```sh
python team_navigator_template.py \
  sample_case_demo_input.json \
  --validate-case-only

python team_navigator_template.py \
  sample_case_demo_input.json \
  --restart
```

The script saves a checkpoint after every model call and resumes from an
existing output file so `--restart` is needed to regenerate a completed run;
without it, an interrupted run picks up where it stopped.
The result is written to `team_navigator_result.json`;
checkpoints follow the symbolic link so the demo data in `docs/data/`
is updated directly.
Pass `--roles` followed by role names in speaking order to simulate a smaller
team.
See `RUN_PROMPT_DEMO.md` for details.

## Web application

The file structure is as follows:

```text
.
└── docs
    ├── data
    │   ├── sample_case_demo_input.json     # Synthetic patient record (input)
    │   └── team_navigator_result.json      # Pipeline output (brief, discussion, options map)
    └── index.html                          # One-file app (HTML, CSS and JS)
```

When new data is generated, place the input case and the pipeline output in
`docs/data/` under the same names since the app loads these fixed paths
(see the `DATA` constant in `index.html`);
running the pipeline as shown above does this already.
The output must follow the same schema, i.e., contain the
`stage_1_ai_pre_meeting_brief`, `stage_2_simulated_specialist_inputs` and
`stage_3_ai_discussion_map` sections.
The meeting steps are built from the data so any subset of specialists works.
A new role added to `ROLE_PROFILES` in the script should also be added to
`ROLE_META` in `index.html` to get its own colour and step label.

To run locally:

```sh
cd docs
python3 -m http.server
open http://localhost:8000
```

## Citation

Please cite the following paper when referring to Team Navigator:

```bibtex
@article{xuan2027team,
  title={Team {Navigator}: {An} {LLM}-powered facilitator for group
         deliberation in multidisciplinary team meetings},
  author={Xuan, Yueqing and Sokol, Kacper and Hettiachchi, Danula},
  journal={IUI Workshop on Human-Centered and Responsible LLMs for
           Agency-Preserving Intelligent User Interfaces (HUMANE-LLM)},
  pages={1--9},
  year={2027},
  doi={10.48550/arXiv.2612.12369}
}
```

[arxiv]: https://doi.org/10.48550/arXiv.2612.12369
[arxiv-shield]: https://img.shields.io/badge/arXiv-2612.12369-b31b1b.svg
[website-shield]: https://img.shields.io/badge/website-Team%20Navigator-3a4fa0.svg
[website]: https://xuanxuanxuan-git.github.io/TeamNavigator/
