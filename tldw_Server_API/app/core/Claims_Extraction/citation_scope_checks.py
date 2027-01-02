"""Narrow source-dependent scope checks shared by Claims and receipt reuse."""

import re
from collections.abc import Sequence

from .citation_syntax import CITATION_RUN

_PROGRAM = r"\b(programs?|initiatives?|projects?|campaigns?|measures?)\s+"
_GOAL = re.compile(_PROGRAM + r"(?:aimed at|with the (?:goal|aim) of)\s+([a-z]{3,}ing)\b", re.I)
_RESULT = re.compile(_PROGRAM + r"([a-z]{3,}ing)\b", re.I)
_RELATIVE_RESULT = re.compile(_PROGRAM + r"(?:that|which)\s+([a-z]{3,})\b", re.I)


def _goal_as_result(claim: str, passages: Sequence[str], *, relative_only: bool = False) -> bool:
    """Match the same action in a stated purpose and an unqualified result clause."""
    direct = set() if relative_only else set(_RESULT.findall(claim.lower()))
    relative = set(_RELATIVE_RESULT.findall(claim.lower()))
    if not (direct or relative):
        return False
    for source in passages:
        for noun, verb in _GOAL.findall(source.lower()):
            # embedding → embed, reducing → reduce. Match whole verbs only. A
            # modal or purpose verb between "that" and the action changes its force.
            stem = verb[:-3]
            root = stem[:-1] if stem[-1] == stem[-2] else stem
            if (noun, verb) not in direct and not any(
                (noun, form) in relative for form in (root, root + "s", root + "e", root + "es", stem + "ed")
            ):
                continue
            # Other mentions can independently supply the result. Leave them to the judge.
            action = re.compile(r"\b" + re.escape(root) + r"\w*\b", re.I)
            if sum(len(action.findall(p)) for p in passages) == 1:
                return True
    return False


def revised_program_scope(claim: str, passages: Sequence[str]) -> bool:
    """Only relative clauses gained a new result check in v42."""
    return _goal_as_result(claim, passages, relative_only=True)


_OFFICE = re.compile(r"\bOffice of (?:the )?([A-Z][a-z]+(?: (?:and )?(?!Director\b)[A-Z][a-z]+){1,4})\b")
_DIRECTOR = re.compile(r"\b(O[A-Z]{2,5}) [Dd]irector\b")

_REPRESENTATION = re.compile(
    r"\b(?:exclusive representation|choose (?:who represents|their (?:bargaining |negotiating )?representative))\b",
    re.I,
)
_JOIN_CHOICE = re.compile(
    r"\b(?:(?:(?:choose|decide) whether (?:or not )?to|no longer (?:have|need) to) "
    r"join (?:a |the |their )?(?:labor )?unions?|union membership (?:is |would be )?(?:optional|voluntary))\b", re.I,
)
_JOIN_RIGHT = re.compile(
    r"\b(?:right to join|may join|free to join|can opt out of (?:the )?union|voluntary (?:union )?membership|"
    r"(?:not (?:forced|required|obligated)|cannot be (?:forced|required)) to join)\b", re.I,
)
_CAPACITY = re.compile(
    r"\blimited (?:to no )?capacity to (?:measure|assess) (?:the )?[_*]*social[_*]*[- ]costs?\b", re.I,
)
_BLANKET_RESTRICTION = re.compile(
    r"\b(?:stay out of|(?:must|should|may) not (?:measure|assess)|(?:barred|prohibited) from (?:measuring|assessing)) "
    r"(?:(?:the|any|all) )?[_*]*social[_*]*[- ]costs?\b", re.I,
)
_CHOICE_RULES = (
    (_REPRESENTATION, "Identify the specific choice and whose obligation changes. Choosing a representative, "
     "joining an organization and requiring it to represent nonmembers are separate propositions."),
    (_CAPACITY, "Distinguish limited capacity to measure costs from a prohibition. Keep objections to political "
     "trade-offs specific to those assessments and distinguish proposals from current law."),
)

_AUDIT_RESULTS = re.compile(
    r"\baudit(?:s|ing|ed)? (?:of )?(?:the )?(?:[\w-]+ )?(?:outcomes?|results?)\b", re.I,
)
_AUDIT_REPORTS = re.compile(
    r"\baudit(?:s|ing|ed)? (?:of )?(?:(?:the|those|these|their|its) )?"
    r"(?:(?:monthly|quarterly|annual|financial|spending|and) ){0,4}reports?\b", re.I,
)
_REPORTS_AUDITED = re.compile(
    r"\breports? (?:must |should |will )?(?:also )?(?:be|are|is) (?:also )?audited\b", re.I,
)
_UNWILLING = re.compile(
    r"\brepresent(?:ing|s)? (?:the )?(?:workers|employees|people) who "
    r"(?:(?:do not|don['’]t) (?:want|wish)|decline|refuse) to join\b", re.I,
)
_NONMEMBERS = re.compile(
    r"\brepresent(?:ing|s)? (?:all )?non[- ]?members\b(?! (?:who|that|unwilling|opposed)\b)", re.I,
)
_OBJECT_RULES = (
    (_AUDIT_RESULTS, "Identify exactly what is audited. A report describing outcomes can be the "
     "reporting channel without being the subject of an audit."),
    (_UNWILLING, "Keep any condition on the people covered by a representation duty. "
     "Someone who has not joined may still wish to join."),
)


def revised_object_scope(passages: Sequence[str]) -> bool:
    """Invalidate prior checks that did not distinguish the target from its context."""
    return any(pattern.search(source) for pattern, _ in _OBJECT_RULES for source in passages)


def revised_choice_scope(passages: Sequence[str]) -> bool:
    """The same source cues govern answer guidance, verification and receipt upgrades."""
    return any(pattern.search(source) for pattern, _ in _CHOICE_RULES for source in passages)


def _director_mismatch(claim: str, passages: Sequence[str]) -> bool:
    """Check an expanded office name only when the source identifies a single office director."""
    if not re.search(r"\bdirector\b", claim, re.I):
        return False
    offices = list(_OFFICE.finditer(claim))
    if len(offices) != 1:
        return False
    office = offices[0]
    initials = "O" + "".join(word[0] for word in office[1].split() if word[0].isupper())
    titles = {name for source in passages for name in _DIRECTOR.findall(source)}
    if len(titles) != 1 or initials in titles:
        return False
    return not any(office[0].casefold() in source.casefold()
                   or re.search(r"\b" + re.escape(initials) + r"\b", source) for source in passages)


_BOUNDED_OPTIONS = re.compile(
    r"\b(?:on the (?P<side>[a-z-]{4,}) side|(?:for|among) (?P<group>[a-z-]{4,}) [a-z-]+s)[,:]"
    r"[^.!?;\n]{1,200}?\b(?P<options>either [^.!?;\n]{3,120}? or (?:[\w-]+ ){1,3}[\w-]+)", re.I,
)
_EXAMPLES = re.compile(r"\b(?:like|including|such as) ([A-Z][^.!?;\n]{3,160}?) (?:that|who|which) either\b")
_MANAGEMENT = r"\b(?:manag(?:e[sd]?|ing)|overse(?:e[sd]?|eing)|administer(?:s|ed|ing)?)\b"
_LIMITED_DUTY = re.compile(
    _MANAGEMENT + r"[^.!?;\n]{0,140}?\b([a-z-]{4,}) (?:polic(?:y|ies)|guidelines|standards|criteria)\b", re.I,
)
_JOINT_PREMISE = re.compile(r"\bto\s+[^.!?;\n]{1,100}\band\b[^.!?;\n]{1,100}\bis to\b", re.I)
_BOUNDARY_RULES = (
    (_BOUNDED_OPTIONS, "Check the group named before the alternatives. Keep that limit on the joint claim."),
    (_LIMITED_DUTY, "Responsibility for policy or standards alone does not confer control of the activity."),
    (_JOINT_PREMISE, "A warning based on two actions together requires both premises."),
)


def revised_boundary_scope(passages: Sequence[str]) -> bool:
    """Identify evidence subject to the updated scope checks for receipt reuse."""
    return any(pattern.search(source) for pattern, _ in _BOUNDARY_RULES for source in passages)


def _lost_boundary(claim: str, passages: Sequence[str]) -> str | None:
    """Reject copied alternatives or duties that have lost a unique source restriction."""
    claim = CITATION_RUN.sub("", claim).strip().replace("’", "'")
    passages = [p.replace("’", "'") for p in passages]
    lowered = claim.casefold()
    for passage in passages:
        for match in _BOUNDED_OPTIONS.finditer(passage):
            group = (match["side"] or match["group"]).casefold()
            options = match["options"].casefold()
            if options not in lowered or re.search(rf"\b{re.escape(group)}\b", lowered):
                continue
            # Retained named examples can narrow the subject even without the lead-in.
            examples = _EXAMPLES.search(match[0])
            if examples and examples[1].casefold() in lowered:
                continue
            if sum(p.casefold().count(options) for p in passages) == 1:
                return "Keep the group that qualifies both alternatives, or cite independent support"
        for duty in _LIMITED_DUTY.finditer(passage):
            if duty[1].casefold() not in lowered:
                continue
            name = re.escape(duty[1])
            # Restrict this guard to a direct object or list item, never a longer noun phrase.
            direct = _MANAGEMENT + rf"(?: the)?(?: [^.!?;\n]{{1,140}}(?:,| and))? {name}(?=\s*[,.;!?]|\s+and\b|$)"
            if not re.search(direct, claim, re.I):
                continue
            if sum(len(re.findall(rf"\b{name}\b", p, re.I)) for p in passages) == 1:
                return "Keep the stated scope of the duty. Cite authority over the activity itself"
    return None


def scope_conflict(claim: str, passages: Sequence[str]) -> str | None:
    """Check unsupported changes of object, scope and purpose across all cited passages."""
    if conflict := _lost_boundary(claim, passages):
        return conflict
    if _director_mismatch(claim, passages):
        return "Check the office initials against the director named in the passage"
    if (_AUDIT_REPORTS.search(claim) and any(_AUDIT_RESULTS.search(p) for p in passages)
            and not any(_AUDIT_REPORTS.search(p) or _REPORTS_AUDITED.search(p) for p in passages)):
        return "Keep the audit attached to the outcomes. Cite a separate instruction to audit the reports"
    if (_NONMEMBERS.search(claim) and any(_UNWILLING.search(p) for p in passages)
            and not any(_NONMEMBERS.search(p) for p in passages)):
        return "Preserve the condition about workers who do not want to join. Nonmembership alone is broader"
    if (_JOIN_CHOICE.search(claim)
            and any(_REPRESENTATION.search(p) for p in passages)
            and not any(_JOIN_CHOICE.search(p) or _JOIN_RIGHT.search(p) for p in passages)):
        return "Cite a change to membership rights. Choosing who represents workers does not establish one"
    if (_BLANKET_RESTRICTION.search(claim) and any(_CAPACITY.search(p) for p in passages)
            and not any(_BLANKET_RESTRICTION.search(p) for p in passages)):
        return "Cite the wider restriction. Limited capacity does not prohibit all assessments"
    if _goal_as_result(claim, passages):
        return "Retain the stated goal. Cite a result before describing the program as achieving it"
    return None


# These are prompts for closer reading, never evidence of a contradiction.
# Use the same triggers at generation, at review and when reusing a receipt.
SOURCE_RELATIONSHIPS = (
    *_OBJECT_RULES,
    *_CHOICE_RULES,
    *_BOUNDARY_RULES,
    (re.compile(r"\beither\b[^.!?;\n]{1,180}\bor\b", re.I),
     "Keep both alternatives. Membership in a group does not establish which alternative holds."),
    (re.compile(r"\b(?:outside|within the|except for|apart from) [\w-]+", re.I),
     "Preserve the exact boundary and what it modifies. Being outside a subgroup can still mean "
     "being inside its parent group."),
    (re.compile(r"\b([a-z]{3,}(?:ing|ed|s)) and [a-z]{3,}(?:ing|ed|s)\b[^!?]{1,240}?\b\1\b", re.I),
     "Check each verb against each object separately. If only one verb recurs, do not carry "
     "the other verb over to the new object."),
    (re.compile(r"\b(?:this|that) (?:idea|proposal|change|plan|option|approach)\b", re.I),
     "Name the specific action each judgment refers to. A new action in the next sentence "
     "can have a different assessment."),
    (re.compile(r"\b(?:(?:recommend|request|suggest)(?:s|ed|ing)?|propos(?:e[sd]?|ing)) that [^.!?;\n]{1,90}?"
                r"\b(?:authori[sz]e|require|direct|permit|allow|appoint|instruct)\b", re.I),
     "Identify the proposer, the authorizing actor and the performer separately."),
)


def writer_scope_checks(passages: Sequence[tuple[str, str]]) -> list[str]:
    """Point the writer to scope risks without quoting untrusted passage instructions."""
    rules = (
        *_BOUNDARY_RULES,
        *_OBJECT_RULES,
        (_GOAL, "Keep the stated goal marker (e.g. ‘aimed at’) in both the claim and answer. "
         "Dropping it before an -ing verb turns intent into a result."),
        (re.compile(r"(?:^|[.!?]\s+)because\b", re.I | re.M),
         "For ‘Because X, Y’, keep X with the following action Y in that sentence. "
         "Do not reuse X as the reason for the previous action."),
        (re.compile(r"\bbecause\b", re.I), "Keep the reason with the specific action it explains."),
    )
    notes = []
    for pattern, guidance in rules:
        hits = [key for key, text in passages if re.fullmatch(r"P\d{1,6}", key) and "|" not in text
                and pattern.search(text)]
        if hits:
            notes.append(f"{', '.join(hits[:12])}: {guidance}")
    return notes


def source_review(passages: Sequence[str]) -> str:
    """Ask the verifier to check the cited relationships without presupposing a verdict."""
    rules = [rule for pattern, rule in SOURCE_RELATIONSHIPS if any(pattern.search(p) for p in passages)]
    if not rules:
        return ""
    return "Check each relevant source relationship against the claim. " + " ".join(rules)
