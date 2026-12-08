"""Executable Team Navigator prompt-template demonstration.

This one-file program implements the three prompts supplied in the paper appendix:
AI pre-meeting briefing, separate simulated specialist contributions, and AI
in-meeting facilitation. It intentionally contains no user-interface code.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Literal, TypeVar

from openai import OpenAI, RateLimitError
from pydantic import BaseModel, ConfigDict
from dotenv import load_dotenv


load_dotenv(Path(__file__).resolve().with_name(".env"), override=False)
load_dotenv(override=False)


# Structured output schemas -------------------------------------------------


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SourcedStatement(StrictModel):
    statement: str
    source_ids: list[str]


class CaseSummary(StrictModel):
    presenting_problem: str
    relevant_history: list[str]
    findings: list[SourcedStatement]
    investigations: list[SourcedStatement]
    functional_and_social_context: list[str]
    patient_preferences: list[str]


class Issue(StrictModel):
    id: str
    description: str
    issue_type: Literal[
        "missing_information",
        "conflicting_evidence",
        "abnormal_indicator",
        "specialist_input",
        "patient_priority",
    ]
    source_ids: list[str]
    relevant_specialists: list[str]
    handling: Literal["resolve_before_meeting", "discuss_during_meeting"]
    why_it_matters: str


class DiscussionPoint(StrictModel):
    topic: str
    reason_for_discussion: str
    source_ids: list[str]
    relevant_specialists: list[str]


class CaseBrief(StrictModel):
    case_id: str
    case_summary: CaseSummary
    issues: list[Issue]
    discussion_points: list[DiscussionPoint]
    verification_notice: str


class Claim(StrictModel):
    id: str
    statement: str
    claim_type: Literal["fact", "interpretation", "judgement", "question"]
    source_ids: list[str]
    confidence: Literal["low", "medium", "high"]


class ProposedOption(StrictModel):
    id: str
    label: str
    description: str
    proposed_by: str
    supporting_claim_ids: list[str]
    conditions: list[str]


class SpecialistContribution(StrictModel):
    role: str
    position_summary: str
    claims: list[Claim]
    proposed_options: list[ProposedOption]
    uncertainties: list[str]
    questions_for_team: list[str]
    responds_to_claim_ids: list[str]


class AttributedArgument(StrictModel):
    statement: str
    claim_ids: list[str]
    attributed_to: list[str]


class MissingEvidence(StrictModel):
    question: str
    claim_ids: list[str]
    responsible_role: str
    blocking: bool


class FacilitatedOption(StrictModel):
    id: str
    label: str
    description: str
    proposed_by: str
    supporting_claim_ids: list[str]
    conditions: list[str]
    supporting_arguments: list[AttributedArgument]
    opposing_or_qualifying_arguments: list[AttributedArgument]
    missing_evidence: list[MissingEvidence]


class FacilitatorPrompt(StrictModel):
    trigger: Literal[
        "overlooked_evidence", "unresolved_disagreement", "underexplored_option"
    ]
    message: str
    claim_ids: list[str]
    option_id: str | None
    suggested_action: str


class AIBackground(StrictModel):
    statement: str
    requires_verification: Literal[True]


class FacilitationResult(StrictModel):
    candidate_options: list[FacilitatedOption]
    facilitator_prompts: list[FacilitatorPrompt]
    unverified_ai_background: list[AIBackground]
    traceability_warnings: list[str]
    decision_owner: Literal["Human MDT"]


SchemaT = TypeVar("SchemaT", bound=BaseModel)


# Prompt 1: AI pre-meeting brief -------------------------------------------


PRE_MEETING_SYSTEM = """
You are an AI assistant supporting the preparation of multidisciplinary team (MDT) meetings. Your role is to review patient information, prepare a concise case brief, and identify issues that may require attention before or during the meeting.

Instructions:
1. Use only information contained in PATIENT_RECORD.
2. Preserve uncertainty and distinguish recorded facts from missing,
   inconsistent, or unclear information.
3. Do not infer absent clinical facts or patient preferences.
4. Attach source identifiers to every extracted fact and issue.
5. Identify which specialist roles may need to address each issue.
6. State whether an issue should preferably be resolved before the meeting or
   brought to the meeting for discussion.
7. Do not generate candidate treatment options at this stage.
8. Keep the brief concise and suitable for presentation during an MDT.
9. If the record is insufficient for a field, return an empty list or explicitly
   mark the information as unavailable.
10. Be brief: return at most six issues and four discussion points. Use one short
    sentence per description.

Return only data matching the supplied CaseBrief schema.
""".strip()


def pre_meeting_user_message(case: dict[str, Any]) -> str:
    allowed_ids = sorted(collect_source_ids(case))
    return (
        "Prepare a pre-meeting case brief from this synthetic or appropriately "
        "de-identified patient record. In every source_ids array, use only exact "
        "identifiers listed in ALLOWED_SOURCE_IDS; do not use JSON field names "
        "such as source_notes or investigations as identifiers.\n\n"
        "<ALLOWED_SOURCE_IDS>\n"
        + compact_json(allowed_ids)
        + "\n</ALLOWED_SOURCE_IDS>\n\n<PATIENT_RECORD>\n"
        + compact_json(case)
        + "\n</PATIENT_RECORD>"
    )


# Prompt 2: separate simulated specialist agents ---------------------------


SPECIALIST_SYSTEM_TEMPLATE = """
You are simulating a {role} contributing to an MDT meeting. Your output represents a simulated specialist contribution, not
real clinical advice.

Professional scope:
{scope}

Evidence responsibilities:
{evidence_responsibilities}

Role boundaries:
{boundaries}

Instructions:
1. Contribute only within the stated professional scope.
2. Use only PATIENT_RECORD, CASE_BRIEF, ROLE_SPECIFIC_INFORMATION, and
   PRECEDING_DISCUSSION.
3. Separate recorded facts, interpretations, clinical judgements,
   uncertainties, and questions.
4. Link every material claim to traceable IDs from the supplied context. These
   may be patient-record source IDs, case-brief issue IDs, earlier specialist
   claim IDs, or earlier candidate-option IDs. Treat issue and option IDs as
   contextual cross-references, not as clinical evidence.
5. Use concise evidence-linked rationale. Do not reveal or fabricate private
   chain-of-thought.
6. Read the preceding discussion, but respond only to earlier claims relevant
   to your role. Avoid repeating another specialist's point.
7. Put directly addressed earlier claim IDs in responds_to_claim_ids.
8. You may propose a candidate option only when it is supported by your own
   claims. State the assumptions and conditions under which it should be discussed.
9. Do not present an option as the MDT decision or as an AI recommendation.
10. Abstain or state insufficient information when a question is outside your
    scope or necessary evidence is unavailable.
11. Claim IDs must start with {claim_prefix}; option IDs must start with
    {option_prefix}.
12. Be brief: return at most five claims, one option, two uncertainties, and
    two questions. Each statement should be one short sentence.

Return only data matching the supplied SpecialistContribution schema.
""".strip()


ROLE_PROFILES: dict[str, dict[str, str]] = {
    "Breast surgeon": {
        "code": "SURG",
        "scope": "Breast-conserving surgery, mastectomy, margins, recovery, and function.",
        "evidence": "Review lesion extent, surgical feasibility, margin considerations, and functional trade-offs.",
        "boundaries": "Do not make definitive radiology, pathology, or systemic-therapy claims.",
    },
    "Radiologist": {
        "code": "RAD",
        "scope": "Imaging findings, staging uncertainty, image quality, and comparison studies.",
        "evidence": "Clarify what imaging demonstrates, omits, or cannot resolve.",
        "boundaries": "Do not determine pathology or recommend a treatment plan.",
    },
    "Pathologist": {
        "code": "PATH",
        "scope": "Histology, specimen adequacy, diagnostic uncertainty, and biomarkers.",
        "evidence": "Clarify tissue findings, limitations, and additional pathology evidence needed.",
        "boundaries": "Do not infer imaging stage or operative feasibility.",
    },
    "Medical oncologist": {
        "code": "ONC",
        "scope": "Conditional systemic options, sequencing considerations, toxicity, and evidence gaps.",
        "evidence": "Relate systemic-treatment discussion to documented stage, biomarkers, fitness, and goals.",
        "boundaries": "Do not present a regimen as the MDT decision or prescribe treatment.",
    },
    "Clinical nurse specialist": {
        "code": "CNS",
        "scope": "Recorded patient goals, information needs, support, function, and coordination.",
        "evidence": "Represent documented preferences and identify unrecorded patient-centred information.",
        "boundaries": "Do not infer preferences or make specialist diagnostic claims.",
    },
}


def specialist_user_message(
    role: str,
    case: dict[str, Any],
    brief: CaseBrief,
    preceding: list[SpecialistContribution],
) -> str:
    role_material = case.get("specialist_materials", {}).get(role, [])
    allowed_reference_ids = collect_specialist_reference_ids(case, brief, preceding)
    prior_claim_ids = {claim.id for item in preceding for claim in item.claims}
    sections = {
        "ALLOWED_REFERENCE_IDS": sorted(allowed_reference_ids),
        "ALLOWED_RESPONDS_TO_CLAIM_IDS": sorted(prior_claim_ids),
        "PATIENT_RECORD": case,
        "CASE_BRIEF": brief.model_dump(),
        "ROLE_SPECIFIC_INFORMATION": role_material,
        "PRECEDING_DISCUSSION": [item.model_dump() for item in preceding],
    }
    rendered = [f"Provide the {role} contribution for case {case['case_id']}."]
    for name, value in sections.items():
        rendered.append(f"\n<{name}>\n{compact_json(value)}\n</{name}>")
    return "\n".join(rendered)


# Prompt 3: AI in-meeting facilitation -------------------------------------


FACILITATION_SYSTEM = """
You are an AI facilitator supporting critical deliberation in MDT meetings. Your role is to organise clinical arguments, highlight competing perspectives, and identify issues requiring further discussion. You must facilitate the team's evaluation of treatment options without making treatment decisions on its behalf.

Instructions:
1. Treat DISCUSSION_TRANSCRIPT as an evolving sequence of attributed specialist
   contributions.
2. A candidate option is valid only when a named specialist proposed it and
   linked it to at least one of their claims. Preserve its original option ID.
3. For every candidate option, separately present supporting arguments,
   opposing or qualifying arguments, and missing evidence or unresolved questions.
4. Every argument must cite claim IDs and specialist roles associated with them.
5. Preserve disagreement, uncertainty, conditional statements, and minority
   views. Do not convert them into consensus.
6. Do not judge an option by the number or seniority of its supporters.
7. Supplemental AI background may be added only when essential. Put it in
   unverified_ai_background and mark it for verification. Never present AI
   background as a specialist statement.
8. Do not interrupt continuously. Return no more than three facilitator prompts,
   and only for overlooked_evidence, unresolved_disagreement, or underexplored_option.
9. Each facilitator prompt must cite the claims that triggered it and suggest a
   neutral discussion action.
10. If no intervention is warranted, return an empty facilitator_prompts list.
11. Set decision_owner to exactly "Human MDT".
12. Keep each candidate concise: at most two supporting arguments, two opposing
    or qualifying arguments, and two missing-evidence questions.

Return only data matching the supplied FacilitationResult schema.
""".strip()


def facilitation_user_message(
    case_id: str, brief: CaseBrief, discussion: list[SpecialistContribution]
) -> str:
    return f"""Organise the current MDT discussion for case {case_id}.

<CASE_BRIEF>
{compact_json(brief.model_dump())}
</CASE_BRIEF>

<DISCUSSION_TRANSCRIPT>
{compact_json([compact_contribution(item) for item in discussion])}
</DISCUSSION_TRANSCRIPT>
""".strip()


# Azure OpenAI and provenance validation -----------------------------------


class AzureStructuredModel:
    """Azure OpenAI v1 Responses API adapter with Pydantic Structured Outputs."""

    def __init__(self) -> None:
        endpoint = required_environment_variable("AZURE_OPENAI_ENDPOINT").rstrip("/")
        self.deployment = required_environment_variable(
            "AZURE_OPENAI_DEPLOYMENT", "AZURE_OPENAI_CHAT_DEPLOYMENT"
        )
        base_url = endpoint if endpoint.endswith("/openai/v1") else f"{endpoint}/openai/v1"

        use_entra = os.getenv("AZURE_OPENAI_USE_ENTRA", "false").lower() == "true"
        if use_entra:
            try:
                from azure.identity import DefaultAzureCredential, get_bearer_token_provider
            except ImportError as exc:
                raise RuntimeError(
                    "Install azure-identity or set AZURE_OPENAI_USE_ENTRA=false."
                ) from exc
            credential: object = get_bearer_token_provider(
                DefaultAzureCredential(), "https://ai.azure.com/.default"
            )
        else:
            credential = required_environment_variable("AZURE_OPENAI_API_KEY")

        self.client = OpenAI(
            base_url=f"{base_url}/",
            api_key=credential,
            max_retries=2,
        )

    def parse(
        self,
        schema: type[SchemaT],
        system: str,
        user: str,
        max_output_tokens: int,
    ) -> SchemaT:
        response = self.client.responses.parse(
            model=self.deployment,
            input=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            text_format=schema,
            reasoning={"effort": "none"},
            max_output_tokens=max_output_tokens,
        )
        if response.output_parsed is None:
            raise RuntimeError(
                "Azure returned no parsed output. Check model support for the "
                "Responses API and Structured Outputs."
            )
        return response.output_parsed


def compact_json(value: Any) -> str:
    """Serialize prompt context without token-heavy indentation."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def compact_contribution(item: SpecialistContribution) -> dict[str, Any]:
    """Keep only the prior-turn content needed by the next specialist."""
    return {
        "role": item.role,
        "position_summary": item.position_summary,
        "claims": [claim.model_dump() for claim in item.claims],
        "proposed_options": [option.model_dump() for option in item.proposed_options],
        "questions_for_team": item.questions_for_team,
    }


def required_environment_variable(*names: str) -> str:
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    expected = " or ".join(names)
    raise RuntimeError(f"Missing required environment variable: {expected}")


def collect_source_ids(value: Any) -> set[str]:
    """Collect record IDs recursively; these are the allowed source references."""
    result: set[str] = set()
    if isinstance(value, dict):
        item_id = value.get("id")
        if isinstance(item_id, str):
            result.add(item_id)
        for child in value.values():
            result.update(collect_source_ids(child))
    elif isinstance(value, list):
        for child in value:
            result.update(collect_source_ids(child))
    return result


def collect_specialist_reference_ids(
    case: dict[str, Any],
    brief: CaseBrief,
    preceding: list[SpecialistContribution],
) -> set[str]:
    """IDs a specialist may trace to from the context supplied for its turn."""
    patient_source_ids = collect_source_ids(case)
    brief_issue_ids = {issue.id for issue in brief.issues}
    prior_claim_ids = {claim.id for item in preceding for claim in item.claims}
    prior_option_ids = {
        option.id for item in preceding for option in item.proposed_options
    }
    return patient_source_ids | brief_issue_ids | prior_claim_ids | prior_option_ids


def normalise_brief(brief: CaseBrief, case: dict[str, Any]) -> CaseBrief:
    """Remove unsupported citations locally; never spend another model call."""
    brief.case_id = case["case_id"]
    source_ids = collect_source_ids(case)
    for item in brief.case_summary.findings + brief.case_summary.investigations:
        item.source_ids = [value for value in item.source_ids if value in source_ids]
    for issue in brief.issues:
        issue.source_ids = [value for value in issue.source_ids if value in source_ids]
    for point in brief.discussion_points:
        point.source_ids = [value for value in point.source_ids if value in source_ids]
    brief.issues = brief.issues[:6]
    brief.discussion_points = brief.discussion_points[:4]
    return brief


def normalise_contribution(
    contribution: SpecialistContribution,
    role: str,
    case: dict[str, Any],
    brief: CaseBrief,
    preceding: list[SpecialistContribution],
) -> SpecialistContribution:
    profile = ROLE_PROFILES[role]
    claim_prefix = f"{profile['code']}-CLAIM-"
    option_prefix = f"{profile['code']}-OPTION-"
    prior_claim_ids = {claim.id for item in preceding for claim in item.claims}
    allowed_reference_ids = collect_specialist_reference_ids(case, brief, preceding)

    contribution.role = role
    valid_claims: list[Claim] = []
    seen_claim_ids = set(prior_claim_ids)
    for claim in contribution.claims[:5]:
        if not claim.id.startswith(claim_prefix) or claim.id in seen_claim_ids:
            continue
        claim.source_ids = [
            value for value in claim.source_ids if value in allowed_reference_ids
        ]
        valid_claims.append(claim)
        seen_claim_ids.add(claim.id)
    contribution.claims = valid_claims
    own_claim_ids = {claim.id for claim in valid_claims}
    # This field is conversational navigation metadata rather than clinical
    # evidence. Remove current-turn, option, case, or invented IDs instead of
    # failing the complete workflow. Material claim source_ids remain strict.
    contribution.responds_to_claim_ids = list(
        dict.fromkeys(
            claim_id
            for claim_id in contribution.responds_to_claim_ids
            if claim_id in prior_claim_ids
        )
    )
    valid_options: list[ProposedOption] = []
    seen_option_ids: set[str] = set()
    for option in contribution.proposed_options[:1]:
        if not option.id.startswith(option_prefix) or option.id in seen_option_ids:
            continue
        option.proposed_by = role
        option.supporting_claim_ids = [
            value for value in option.supporting_claim_ids if value in own_claim_ids
        ]
        if not option.supporting_claim_ids:
            continue
        valid_options.append(option)
        seen_option_ids.add(option.id)
    contribution.proposed_options = valid_options
    contribution.uncertainties = contribution.uncertainties[:2]
    contribution.questions_for_team = contribution.questions_for_team[:2]
    return contribution


def normalise_facilitation(
    result: FacilitationResult, discussion: list[SpecialistContribution]
) -> FacilitationResult:
    claim_to_role = {claim.id: item.role for item in discussion for claim in item.claims}
    proposals = {
        option.id: option for item in discussion for option in item.proposed_options
    }

    warnings = list(result.traceability_warnings)
    valid_options: list[FacilitatedOption] = []
    for option in result.candidate_options:
        original = proposals.get(option.id)
        if original is None:
            warnings.append(f"Removed unsupported option {option.id}.")
            continue
        option.proposed_by = original.proposed_by
        option.supporting_claim_ids = [
            value for value in option.supporting_claim_ids if value in claim_to_role
        ] or list(original.supporting_claim_ids)

        def clean_arguments(items: list[AttributedArgument]) -> list[AttributedArgument]:
            cleaned: list[AttributedArgument] = []
            for argument in items[:2]:
                argument.claim_ids = [
                    value for value in argument.claim_ids if value in claim_to_role
                ]
                if not argument.claim_ids:
                    continue
                argument.attributed_to = sorted(
                    {claim_to_role[value] for value in argument.claim_ids}
                )
                cleaned.append(argument)
            return cleaned

        option.supporting_arguments = clean_arguments(option.supporting_arguments)
        option.opposing_or_qualifying_arguments = clean_arguments(
            option.opposing_or_qualifying_arguments
        )
        option.missing_evidence = [
            gap
            for gap in option.missing_evidence[:2]
            if gap.claim_ids
            and all(value in claim_to_role for value in gap.claim_ids)
        ]
        valid_options.append(option)

    option_ids = {option.id for option in valid_options}
    valid_prompts = [
        prompt
        for prompt in result.facilitator_prompts
        if prompt.claim_ids
        and all(value in claim_to_role for value in prompt.claim_ids)
        and (prompt.option_id is None or prompt.option_id in option_ids)
    ][:3]
    result.candidate_options = valid_options
    result.facilitator_prompts = valid_prompts
    result.traceability_warnings = warnings
    return result


# Workflow and command line -------------------------------------------------


def load_case(path: Path) -> dict[str, Any]:
    case = json.loads(path.read_text(encoding="utf-8"))
    if not case.get("synthetic_or_deidentified", False):
        raise ValueError("Only synthetic or appropriately de-identified cases are accepted.")
    if not case.get("case_id"):
        raise ValueError("The case must contain case_id.")
    return case


def save_checkpoint(path: Path, result: dict[str, Any]) -> None:
    """Atomically save progress after every completed model call."""
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temporary.replace(path)


def new_result(case_id: str) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "research_use_only": True,
        "status": "in_progress",
        "stage_1_ai_pre_meeting_brief": {
            "origin": "AI facilitator",
            "output": None,
        },
        "stage_2_simulated_specialist_inputs": {
            "origin": "Simulated human inputs from separate role agents",
            "output": [],
        },
        "stage_3_ai_discussion_map": {
            "origin": "AI facilitator",
            "output": None,
        },
        "next_step": {
            "origin": "Human MDT in the intended workflow",
            "action": "Assess every candidate option and record or defer the decision.",
        },
    }


def run_workflow(
    case: dict[str, Any],
    roles: list[str],
    output_path: Path,
    restart: bool = False,
) -> dict[str, Any]:
    model = AzureStructuredModel()
    if output_path.exists() and not restart:
        result = json.loads(output_path.read_text(encoding="utf-8"))
        if result.get("case_id") != case["case_id"]:
            raise ValueError("Existing output belongs to another case; use --restart.")
    else:
        result = new_result(case["case_id"])
        save_checkpoint(output_path, result)

    try:
        brief_data = result["stage_1_ai_pre_meeting_brief"]["output"]
        if brief_data is None:
            brief = model.parse(
                CaseBrief,
                PRE_MEETING_SYSTEM,
                pre_meeting_user_message(case),
                max_output_tokens=3000,
            )
            brief = normalise_brief(brief, case)
            result["stage_1_ai_pre_meeting_brief"]["output"] = brief.model_dump()
            result["last_completed"] = "pre_meeting_brief"
            save_checkpoint(output_path, result)
        else:
            brief = CaseBrief.model_validate(brief_data)

        discussion = [
            SpecialistContribution.model_validate(item)
            for item in result["stage_2_simulated_specialist_inputs"]["output"]
        ]
        completed_roles = [item.role for item in discussion]
        if completed_roles != roles[: len(completed_roles)]:
            raise ValueError(
                "Existing specialist order differs from --roles; use --restart."
            )

        for role in roles[len(discussion) :]:
            profile = ROLE_PROFILES[role]
            system = SPECIALIST_SYSTEM_TEMPLATE.format(
                role=role,
                scope=profile["scope"],
                evidence_responsibilities=profile["evidence"],
                boundaries=profile["boundaries"],
                claim_prefix=f"{profile['code']}-CLAIM-",
                option_prefix=f"{profile['code']}-OPTION-",
            )
            contribution = model.parse(
                SpecialistContribution,
                system,
                specialist_user_message(role, case, brief, discussion),
                max_output_tokens=2200,
            )
            contribution = normalise_contribution(
                contribution, role, case, brief, discussion
            )
            discussion.append(contribution)
            result["stage_2_simulated_specialist_inputs"]["output"] = [
                item.model_dump() for item in discussion
            ]
            result["last_completed"] = f"specialist:{role}"
            save_checkpoint(output_path, result)

        facilitation_data = result["stage_3_ai_discussion_map"]["output"]
        if facilitation_data is None:
            facilitation = model.parse(
                FacilitationResult,
                FACILITATION_SYSTEM,
                facilitation_user_message(case["case_id"], brief, discussion),
                max_output_tokens=5000,
            )
            facilitation = normalise_facilitation(facilitation, discussion)
            result["stage_3_ai_discussion_map"]["output"] = facilitation.model_dump()

        result["status"] = "complete"
        result.pop("error", None)
        result["last_completed"] = "discussion_map"
        save_checkpoint(output_path, result)
        return result
    except RateLimitError as exc:
        result["status"] = "paused_capacity"
        result["error"] = (
            "Azure reported temporary capacity pressure. Run the same command "
            "again to resume from the last completed checkpoint."
        )
        save_checkpoint(output_path, result)
        raise RuntimeError(result["error"]) from exc


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Team Navigator appendix prompts with Azure OpenAI."
    )
    parser.add_argument("case", type=Path, help="Synthetic/de-identified case JSON")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("team_navigator_result.json"),
        help="Result JSON path (default: team_navigator_result.json)",
    )
    parser.add_argument(
        "--roles",
        nargs="+",
        choices=list(ROLE_PROFILES),
        default=list(ROLE_PROFILES),
        help="Specialist agents to simulate, in speaking order.",
    )
    parser.add_argument(
        "--validate-case-only",
        action="store_true",
        help="Validate the input file without making Azure API calls.",
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Ignore an existing checkpoint and start a new run.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    case = load_case(args.case)
    if args.validate_case_only:
        print(
            f"Valid synthetic/de-identified case: {case['case_id']} "
            f"({len(collect_source_ids(case))} source IDs)"
        )
        return

    result = run_workflow(case, args.roles, args.output, restart=args.restart)
    print(f"Saved Team Navigator result ({result['status']}) to {args.output}")


if __name__ == "__main__":
    main()
