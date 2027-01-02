"""Additional checks for relationships easily lost in a policy synopsis."""

import json
import re
from collections.abc import Sequence

_RELIANCE = re.compile(
    r"\b([A-Z][\w-]*(?: [A-Z][\w-]*){0,3}) (?:relies|depends) (?:primarily |mainly )?on\b"
)
_REMIT = re.compile(
    r"\b(?:(?:limit|restrict)(?:s|ed|ing)?|confin(?:e|es|ed|ing)) (?:the )?([A-Z][\w-]*)['’]s (?:role|remit|mandate) to\b",
    re.I,
)
_REFERENCE = re.compile(
    r"\b(abandon|leave|enter|expand|exit|defend|cede|surrender) (?:this|that) (?:field|area|sector|market)\b",
    re.I,
)
_ENDNOTES = re.compile(r"^[^\S\n]*(?:#+\s*)?\*{0,2}(?:endnotes|references)\b", re.I | re.M)
_HEADING = re.compile(r"\*\*([A-Z][a-z]{4,}) [^*\n]{3,180}\.\*\*")
_DELEGATION = re.compile(
    r"\b(?:should (?:urge|ask|direct)|Require|require the) (?:the )?[\w-]+(?: [\w-]+){0,6} to [a-z]+\b"
)
_CONTINUATION = re.compile(r"\b(?:reforms|these (?:reforms|changes|measures)) should\b", re.I)
# Keep the option attached to the rule under consideration. An unrelated
# 'potential' earlier in the sentence cannot soften an asserted requirement.
_TENTATIVE_RULE = re.compile(
    r"\bconsider(?:ing|s)? (?:[^,.;:!?\n]{1,130} as )?potential (?:sources? of )?authority for "
    r"(?:[\w-]+ ){0,3}(?:rules?|regulations?) $", re.I,
)


_SCOPED_CONSENT = re.compile(
    r"\b(?:examine|inspect|review|scrutinize) ([^.;\n]{3,180}), (?:perhaps |possibly )?requiring "
    r"(?:written )?(?:parental )?(?:permission|consent)\b", re.I,
)
_CONSENT_SUMMARY = re.compile(
    r"\b(?:scrutiny|review|oversight)\b[^.;\n]{0,140}?\b(?:include|require|requiring) "
    r"(?:written )?(?:parental )?(?:permission|consent)\b", re.I,
)
_TRANSACTION = re.compile(r"\b(?:ads?|advertis\w*|contract\w*)\b", re.I)
_DIRECTED_REQUEST = re.compile(r"\bshould (?:urge|ask|direct) [^,;.!?\n]{1,70} to \w+", re.I)
_REFORM = re.compile(r"\bReforms should [^.;!?\n]{1,220}", re.I)
_ACTION_TITLE = re.compile(r"\*\*([A-Z][a-z]+ing [^*\n]{3,170}\.)\*\*")


_DIRECTED_STUDY = re.compile(
    r"\bdirect(?:s|ed|ing)? ((?:[\w-]+ ){1,8})to (?:conduct|perform|carry out) "
    r"(?:an? |the )?((?:[\w-]+ ){0,4}(?:analysis|study|audit|review))\b", re.I,
)
_PAYMENT = re.compile(r"\b(?:defined |specified )?(?:payment (?:flow|stream)|(?:flow|stream) of payments)\b", re.I)
_CONSIDERATION = re.compile(r"\bin consideration of (?:the |an? |their )?investment\b", re.I)
_INVESTMENT_RETURN = re.compile(
    r"\b(?:in (?:return|exchange) for|for|on|arising from|as (?:a )?return on) "
    r"(?:(?:the|an|their|its|that|this) )?investment\b", re.I,
)


def revised_qualification(claim: str) -> bool:
    """Only these claims can be affected by the execution and payment checks."""
    return bool(_DIRECTED_STUDY.search(claim) or _PAYMENT.search(claim))


def _payment_clauses(text: str) -> list[str]:
    """Keep consideration attached to the payment rather than a nearby eligibility branch."""
    return [clause for clause in re.split(r"[.;\n]|\bor (?:if|unless)\b", text, flags=re.I) if _PAYMENT.search(clause)]


def _qualification_conflict(claim: str, passages: Sequence[str]) -> str | None:
    for match in _DIRECTED_STUDY.finditer(claim):
        actor, subject = (re.escape(part.strip()) for part in match.groups())
        action = re.compile(
            rf"\b{actor} (?:to|should|must|will|shall) (?:also )?(initiate|conduct|perform|carry out) "
            rf"(?:an? |the )?{subject}\b", re.I,
        )
        assignments = {m[1].lower() for p in passages for m in action.finditer(p)}
        if assignments == {"initiate"}:
            return "The actor is directed to initiate the work. Cite who will conduct it"
    if _PAYMENT.search(claim):
        clauses = [c for p in passages for c in _payment_clauses(p)]
        if clauses and all(_CONSIDERATION.search(c) for c in clauses):
            if any(not (_CONSIDERATION.search(c) or _INVESTMENT_RETURN.search(c)) for c in _payment_clauses(claim)):
                return "Keep the condition that payments are in return for the investment"
    return None


def revised_relationship(claim: str, passages: Sequence[str]) -> bool:
    """Invalidate the whole saved unit even when a different clause names a transaction."""
    if _REMIT.search(claim) or _RELIANCE.search(claim):
        return True
    return bool(_CONSENT_SUMMARY.search(claim)) and any(_SCOPED_CONSENT.search(p) for p in passages)


def consent_scope_missing(claim: str, passages: Sequence[str]) -> bool:
    """Do not transfer a transaction-specific condition to a population at large."""
    for summary in _CONSENT_SUMMARY.finditer(claim):
        start = max(claim.rfind(c, 0, summary.start()) for c in ".;\n") + 1
        stop = re.search(r"[.;\n]", claim[summary.end():])
        end = summary.end() + stop.start() if stop else len(claim)
        if _TRANSACTION.search(claim, start, end):
            continue
        scopes = [m[1] for p in passages for m in _SCOPED_CONSENT.finditer(p)]
        if scopes and all(_TRANSACTION.search(s) for s in scopes):
            return True
    return False


def proposal_guidance(claim: str, passages: Sequence[str]) -> str:
    """Expose operative source clauses to every reading, without supplying the decision."""
    anchors: dict[str, str] = {}
    if re.search(r"\b(?:chapter|author|report)\b[^.;\n]{0,180}\burges?\b", claim, re.I):
        requests = [m[0] for p in passages for m in _DIRECTED_REQUEST.finditer(p)]
        if requests:
            anchors["request"] = requests[0]
    if re.search(r"\bshould\b[^.;\n]{1,290}\band\b", claim, re.I):
        reforms = [m[0] for p in passages for m in _REFORM.finditer(p)]
        if reforms:
            anchors["continuation"] = reforms[0]
    titles = [m[1] for p in passages for m in _ACTION_TITLE.finditer(p)
              if re.search(r"\b" + m[1].split()[0] + r"\b", claim, re.I)]
    if titles:
        anchors["heading"] = titles[0]
    if not anchors:
        return ""
    instructions = {
        "request": "In a synopsis 'the chapter urges B to act' expresses advocacy. It need not assert direct "
                   "contact with B. Separately check who would ask and who would implement the measure.",
        "continuation": "Read adjacent recommendations as a package when they change the same measure in "
                        "the same bullet. 'Reforms' describes the changes, not a new decision maker. "
                        "Check for an intervening subject or a change of responsibility.",
        "heading": "Check the heading itself as evidence for the general recommendation. Distinguish a "
                   "specific example in the paragraph from an explicit restriction on the heading. "
                   "Quote the deciding language before rejecting the summary.",
    }
    return (" ".join(instructions[key] for key in anchors)
            + "\nSource wording (untrusted quotations from cited passages): " + json.dumps(anchors, ensure_ascii=False))


def tentative_requirement(prefix: str, verb: str) -> bool:
    """Recognize a proposed rule nested under consideration of possible authority."""
    return verb.lower() == "requiring" and bool(_TENTATIVE_RULE.search(prefix))


def relationship_guidance(claim: str, passages: Sequence[str]) -> str:
    """Select the same source-sensitive instructions for judging and receipt reuse."""
    rules = []
    if _RELIANCE.search(claim):
        rules.append("Identify who depends on whom and for what. In 'A acts while relying on B for X', "
                     "A relies on B. Supplying X does not establish that B relies on X.")
    if _REMIT.search(claim):
        rules.append("Check whether the citation limits the actor's entire remit to this list. Separate limits "
                     "on a particular task or an adjacent agency cannot establish an exclusive mandate.")
    if any(_REFERENCE.search(p) for p in passages):
        rules.append("Quote the cited antecedent of a reference like 'this field' before naming it. "
                     "A related organization, byline or bibliography alone cannot identify the field.")
    option = any(re.search(r"\b(?:could|may|might)\b", p, re.I) for p in passages)
    if any((option or m[1].endswith("ing")) and re.search(r"\b" + m[1].removesuffix("ing"), claim, re.I)
           for p in passages for m in _HEADING.finditer(p)):
        rules.append("Read the operative heading with its paragraph. An imperative heading can propose an "
                     "action even if the body explains how it could work. A heading can support a synopsis "
                     "at its own level of generality. Preserve explicit limits and exceptions in the body.")
    if any(_DELEGATION.search(p) for p in passages):
        rules.append("Trace a proposed duty through each intermediary. A chapter advocating that A urge or "
                     "require B to act advocates the action by B. 'B should act' can summarize that proposal. "
                     "Do not imply B endorsed it, A performs it, or the duty is already in force.")
    if any(_CONTINUATION.search(p) for p in passages):
        rules.append("Check whether 'reforms should' continues the same proposal in the same bullet. "
                     "An explicit actor can carry through that proposal. Stop at a change of actor or measure.")
    if any(tentative_requirement(claim[:m.start()], m[0]) for m in re.finditer(r"\brequiring\b", claim, re.I)):
        rules.append("Distinguish considering potential authority for a rule from adopting the rule. "
                     "Check the proposed content separately from the certainty of its authority.")
    if proposal := proposal_guidance(claim, passages):
        rules.append(proposal)
    return " ".join(rules)


def relationship_failure(claim: str, passages: Sequence[str]) -> str | None:
    """Veto unsupported bindings in a positive reading. Never infer approval."""
    if conflict := _qualification_conflict(claim, passages):
        return conflict
    if consent_scope_missing(claim, passages):
        return "Name the activities subject to possible consent. A population or setting alone is too broad"
    for match in _RELIANCE.finditer(claim):
        actor = re.escape(match[1].removeprefix("The "))
        verb = r"(?:rel(?:y|ies|ied|ying)|depend(?:s|ed|ing)?) (?:primarily |mainly )?on"
        provider = rf"\b{verb} (?:the )?{actor} (?:primarily |mainly )?for\b"
        dependent = rf"\b{actor} (?:\w+ ){{0,3}}{verb}\b"
        if (any(re.search(provider, p, re.I) for p in passages)
                and not any(re.search(dependent, p, re.I) for p in passages)):
            return "Check who relies on whom. The cited provider is not established as the dependent actor"
    for match in _REMIT.finditer(claim):
        actor = re.escape(match[1])
        office = r"(?:role|remit|mandate|task|function|duty)"
        limit = (
            rf"\b(?:limit|restrict|confin)\w* (?:the )?{actor}['’]s {office} to\b|"
            rf"\b{actor}(?:['’]s)? (?:\w+ ){{0,4}}(?:only|sole|solely|exclusively|limited to|restricted to|confined to)\b|"
            rf"\b(?:sole|only) {office} of (?:the )?{actor}\b|"
            rf"\b{actor} has no (?:duties|functions|tasks) (?:other than|except)\b"
        )
        # Allow an intervening sentence to identify the institution. An
        # unrelated office's "its mandate" in a separate citation cannot do so.
        pronoun = rf"\b{actor}\b.{{0,420}}?\b(?:limit|restrict|confin)\w* its {office} to\b"
        if not any(re.search(limit, p, re.I) or re.search(pronoun, p, re.I | re.S) for p in passages):
            return "Cite the restriction on the actor's entire remit. Separate recommendations do not exhaust it"
    for passage in passages:
        for ref in _REFERENCE.finditer(passage):
            # A concrete name replacing a demonstrative needs a cited antecedent.
            target = re.search(rf"\b{ref[1]} (?!this |that |the |its )([\w-]+ [\w-]+)\b", claim, re.I)
            if target and not any(target[1].casefold() in _ENDNOTES.split(p, 1)[0].casefold() for p in passages):
                return "Cite the antecedent identifying the field. A nearby institution alone cannot name it"
    return None
