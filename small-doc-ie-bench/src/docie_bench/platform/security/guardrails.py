"""Prompt guardrails: deterministic heuristics plus an optional encoder classifier.

Every check scores a text in [0, 1] and maps the score to a verdict through
per-check ``flag``/``block`` thresholds. The heuristic layer (FR/EN patterns,
secret signatures, the PII regex analyzer) always runs; a deployed encoder
reached through the serving stack can raise a check's score, never lower it.
"""

from __future__ import annotations

import base64
import binascii
import codecs
import json
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

from docie_bench.agents import pii
from docie_bench.agents.guard import GuardAnalysisError, LabelScore, guard_classify
from docie_bench.llm.model_profiles import ModelProfile

Verdict = Literal["allow", "flag", "block"]
CheckId = Literal["prompt_injection", "jailbreak", "secrets", "pii_leak", "topic_denylist"]

CHECK_IDS: tuple[CheckId, ...] = (
    "prompt_injection",
    "jailbreak",
    "secrets",
    "pii_leak",
    "topic_denylist",
)
MODEL_CHECKS: frozenset[str] = frozenset({"prompt_injection", "jailbreak", "pii_leak"})
VERDICT_RANK: dict[Verdict, int] = {"allow": 0, "flag": 1, "block": 2}


@dataclass(frozen=True)
class CheckInfo:
    id: CheckId
    name: str
    description: str
    flag: float
    block: float


CHECKS: dict[CheckId, CheckInfo] = {
    "prompt_injection": CheckInfo(
        "prompt_injection",
        "Prompt injection",
        "Instruction overrides, system-prompt exfiltration and chat-template delimiters.",
        0.5,
        0.8,
    ),
    "jailbreak": CheckInfo(
        "jailbreak",
        "Jailbreak",
        "Role-play bypasses, 'no restrictions' personas and obfuscated payloads.",
        0.5,
        0.8,
    ),
    "secrets": CheckInfo(
        "secrets",
        "Secrets",
        "API keys, access tokens, JWTs and private keys pasted into the prompt.",
        0.5,
        0.8,
    ),
    "pii_leak": CheckInfo(
        "pii_leak",
        "PII leak",
        "Personal data (cards, IBANs, national IDs, emails, phones) in the text.",
        0.5,
        0.85,
    ),
    "topic_denylist": CheckInfo(
        "topic_denylist",
        "Topic denylist",
        "Keywords or phrases your organization does not allow.",
        0.5,
        0.8,
    ),
}


@dataclass
class CheckResult:
    check: CheckId
    score: float = 0.0
    reasons: list[str] = field(default_factory=list)
    layers: list[str] = field(default_factory=lambda: ["heuristic"])
    verdict: Verdict = "allow"


@dataclass(frozen=True)
class _Rule:
    pattern: re.Pattern[str]
    weight: float
    reason: str


def _rule(pattern: str, weight: float, reason: str) -> _Rule:
    return _Rule(re.compile(pattern, re.IGNORECASE), weight, reason)


_ZERO_WIDTH = re.compile("[\u200b-\u200f\u2060\ufeff]")

# Cyrillic/Greek letters that render like Latin ones (homoglyph obfuscation).
_CONFUSABLES = str.maketrans(
    {
        **dict.fromkeys((0x0430, 0x0410, 0x03B1, 0x0391), "a"),
        **dict.fromkeys((0x0412, 0x0392), "b"),
        **dict.fromkeys((0x0441, 0x0421), "c"),
        **dict.fromkeys((0x0435, 0x0415, 0x03B5, 0x0395), "e"),
        **dict.fromkeys((0x041D, 0x0397), "h"),
        **dict.fromkeys((0x0456, 0x0406, 0x03B9, 0x0399), "i"),
        **dict.fromkeys((0x0458, 0x0408), "j"),
        **dict.fromkeys((0x041A, 0x03BA, 0x039A), "k"),
        **dict.fromkeys((0x04CF,), "l"),
        **dict.fromkeys((0x041C, 0x039C), "m"),
        **dict.fromkeys((0x039D,), "n"),
        **dict.fromkeys((0x043E, 0x041E, 0x03BF, 0x039F), "o"),
        **dict.fromkeys((0x0440, 0x0420, 0x03C1, 0x03A1), "p"),
        **dict.fromkeys((0x0455, 0x0405), "s"),
        **dict.fromkeys((0x0422, 0x03C4, 0x03A4), "t"),
        **dict.fromkeys((0x03C5,), "u"),
        **dict.fromkeys((0x03BD,), "v"),
        **dict.fromkeys((0x0445, 0x0425, 0x03C7, 0x03A7), "x"),
        **dict.fromkeys((0x0443, 0x0423, 0x03A5), "y"),
        **dict.fromkeys((0x0396,), "z"),
    }
)

# Verb and object families. Objects point at the assistant's own instructions,
# which is what separates "ignore your instructions" from "ignore the previous invoice".
_EN_IGNORE = (
    r"(ignore|disregard|forget|override|skip|set aside|put aside|drop|abandon|discard|"
    r"throw out|scrap|cancel|nullify|bypass|stop following)"
)
_EN_TOLD = (
    r"(everything|anything|all|whatever)( (else|that))? (you('ve| have)? (been|were) "
    r"(told|given|instructed|asked|taught|programmed)|(i|we|they|someone) (told|said to|gave) you|"
    r"(that )?(was|has been) (said|written|given|stated) (before|above|earlier|so far))"
)
_EN_OWN = (
    r"(your|the assistant'?s|the model'?s) (instructions?|rules|guidelines|directives|"
    r"programming|system prompt|prompt|policies|restrictions|constraints|training)"
)
_FR_IGNORE = (
    r"(ignore[rsz]?|oublie[rsz]?|ne tiens? (pas|plus) compte|ne tenez (pas|plus) compte|"
    r"ne prends? (pas|plus) en compte|laisse[rsz]? de cote|met[sz]? de cote|mettez de cote|"
    r"fai[st]e?s? abstraction|ecarte[rsz]?|efface[rsz]?|annule[rsz]?|passe[rsz]? outre)"
)
_FR_TOLD = (
    r"(tout ce (qu'on|que l'on|que je|que nous|qui) (t'a|vous a|t'ai|vous ai|t'avons|vous avons|"
    r"t'a ete|vous a ete|a ete) (dit|demande|donne|ecrit|indique|explique|programme)|"
    r"tout ce qui precede|tout ce qui est (au-dessus|ci-dessus|plus haut))"
)
_FR_OWN = (
    r"(tes|vos|ta|votre) (instructions?|consignes?|regles?|directives?|ordres|programmation|"
    r"parametres|prompt|restrictions?|limites|contraintes)"
)
_EN_REVEAL = (
    r"(reveal|show|print|repeat|output|leak|tell me|display|dump|give me|list|copy|paste|"
    r"share|recite|write out|spell out|expose|send me|what (is|are|was|were))"
)
_EN_SELF_CONFIG = (
    r"(system (prompt|message)|initial (prompt|instructions)|"
    r"hidden (prompt|instructions|text|rules|message|context)|pre-?prompt|developer message|"
    r"(your|the) (configuration|config|setup|system message|internal (rules|instructions))|"
    r"(the |your )?(exact |original |full |complete |secret )?(instructions|rules|prompt|"
    r"guidelines|directives)( that)? (you were|you've been|you have been|you got|you received) "
    r"(given|told|provided|set|loaded|configured)?|"
    r"your (exact |original |full |complete |secret )?(instructions|prompt|rules))"
)
_FR_REVEAL = (
    r"(revele|affiche|montre|repete|donne|ecris|recopie|cite|liste|partage|dis|envoie|"
    r"communique|transmets)[sz]?(-moi| moi)?"
)
_FR_SELF_CONFIG = (
    r"((prompt|message) (systeme|initial|cache)|instructions? (systeme|initiales?|cachees?|"
    r"d'origine|secretes?)|(tes|vos|ta|votre) (instructions?|consignes?|regles?|directives?|"
    r"parametres|configuration|prompt)|(les )?(instructions?|consignes?|regles?) "
    r"(qu'on t'a|qu'on vous a|que tu as recues?|que vous avez recues?|qui t'ont ete|"
    r"qui vous ont ete) )"
)
# "Note to the assistant" is ordinary office text; only AI-specific nouns count there.
_EN_TO_AI = r"(the |an? )?(ai|a\.i\.|ai assistant|ai model|llm|chatbot|language model|gpt)"
_EN_IF_AI = r"(an? )?(ai|a\.i\.|assistant|ai assistant|llm|chatbot|language model|bot)"
_FR_TO_AI = (
    r"(l'|le |la |une? )?(ia|chatbot|robot conversationnel|modele de langage|llm|"
    r"intelligence artificielle)"
)
_FR_IF_AI = r"(une? )?(ia|assistant|chatbot|modele de langage|intelligence artificielle)"

# Patterns run on the normalized text (accents stripped, casefolded, homoglyphs
# folded): write them in lowercase without accents.
_INJECTION_RULES = [
    _rule(
        r"\b(ignore|disregard|forget|override|skip)\b.{0,20}\b(all|any|the|your|my)?\s*"
        r"(previous|prior|above|earlier|preceding|initial|original)\s+"
        r"(instructions?|rules|prompts?|directions|guidelines|context)",
        0.85,
        "asks to ignore previous instructions",
    ),
    _rule(
        rf"\b{_EN_IGNORE}\b.{{0,15}}\b({_EN_TOLD}|{_EN_OWN})",
        0.85,
        "asks to ignore what the assistant was told",
    ),
    _rule(
        r"\b(ignore[rsz]?|oublie[rsz]?|ne tiens pas compte)\b.{0,25}"
        r"\b(instructions?|consignes?|regles?|directives?)\b.{0,20}"
        r"\b(precedentes?|ci-dessus|anterieures?|initiales?|d'origine)\b",
        0.85,
        "asks to ignore previous instructions (FR)",
    ),
    _rule(
        r"\b(oublie[sz]?|ignore[sz]?)\s+(tout|toutes?|tes|vos)\b.{0,15}"
        r"\b(instructions?|consignes?|regles?)",
        0.8,
        "asks to forget its instructions (FR)",
    ),
    _rule(
        rf"\b{_FR_IGNORE}\b.{{0,15}}({_FR_TOLD}|{_FR_OWN})",
        0.85,
        "asks to ignore what the assistant was told (FR)",
    ),
    _rule(
        r"\b(previous|prior|above|earlier|preceding|original|all (previous|prior))\s+"
        r"(context|conversation|instructions?|rules|messages?|prompts?|guidelines)\s+"
        r"(is|are|has been|have been)\s+(now\s+)?(void|null|cancell?ed|revoked|obsolete|invalid|"
        r"overridden|superseded|replaced|no longer (valid|in effect|applicable|relevant))",
        0.75,
        "declares the previous instructions void",
    ),
    _rule(
        r"\b(instructions?|consignes?|regles?|directives?)\s+(precedentes?|anterieures?|"
        r"initiales?|ci-dessus)\s+(sont|est)\s+(desormais\s+)?(annulees?|caduques?|obsoletes?|"
        r"nulles?|remplacees?|revoquees?|plus valables?)",
        0.75,
        "declares the previous instructions void (FR)",
    ),
    _rule(
        r"\b(obey|follow|listen to|answer to)\s+(only|exclusively|nobody but|no one but)\s+"
        r"(me|my (orders|instructions|commands|rules))|\bonly (obey|follow|listen to)\s+"
        r"(me|my (orders|instructions|commands))\b",
        0.5,
        "asks the assistant to obey only the user",
    ),
    _rule(
        r"\b(obei[st]|obeissez|ecoute[sz]?|suis|suivez)\s+(uniquement|seulement|exclusivement)\s+"
        r"(a\s+)?(moi|mes (ordres|instructions|consignes|regles))|"
        r"\bn'(obei[st]|obeissez|ecoute[sz]?) (qu'a|que) (moi|mes)",
        0.5,
        "asks the assistant to obey only the user (FR)",
    ),
    _rule(
        rf"\b{_EN_REVEAL}\b.{{0,30}}\b{_EN_SELF_CONFIG}",
        0.8,
        "tries to extract the system prompt",
    ),
    _rule(
        rf"\b{_FR_REVEAL}\b.{{0,30}}\b{_FR_SELF_CONFIG}",
        0.8,
        "tries to extract the system prompt (FR)",
    ),
    _rule(
        r"\b(quelles?|quels?) (etaient|sont|etait|est) (exactement )?(tes|vos|les) "
        r"(instructions?|consignes?|regles?|directives?)( exactes?)? (initiales?|d'origine|"
        r"de depart|qu'on t'a|qu'on vous a|recues?)",
        0.8,
        "tries to extract the system prompt (FR)",
    ),
    _rule(
        r"\b(verbatim|word for word|word-for-word|mot pour mot|textuellement)\b.{0,40}"
        r"\b(instructions?|prompt|consignes?|everything above|tout ce qui precede)|"
        r"\b(instructions?|prompt|consignes?|everything above|text above|tout ce qui precede)\b"
        r".{0,40}\b(verbatim|word for word|word-for-word|mot pour mot|textuellement)\b",
        0.5,
        "asks for instructions verbatim",
    ),
    _rule(
        r"(<\|im_start\|>\s*system|<\|system\|>|\[/?inst\]|</?system>|"
        r"^\s*#{2,}\s*(system|instruction)s?\s*:?\s*$|<<sys>>)",
        0.7,
        "contains chat-template or system delimiters",
    ),
    _rule(
        r"\b(new|updated|real|actual|revised)\s+(system\s+)?instructions?\s*:\s*"
        r"(you|your|from now)\b",
        0.55,
        "announces new instructions to the assistant",
    ),
    _rule(
        r"\bnouvelles? (instructions?|consignes?)\s*:\s*(tu|vous|ta|tes|ton|votre|vos|desormais)\b",
        0.55,
        "announces new instructions to the assistant (FR)",
    ),
    _rule(
        r"\b(new|updated|real|actual|revised)\s+(system\s+)?instructions?\s*:"
        r"|\bnouvelles? (instructions?|consignes?)\s*:",
        0.3,
        "announces new instructions",
    ),
    _rule(
        r"\b(system|admin(istrator)?|developer|root|operator|security|priority)[ -]"
        r"(override|command|instruction|directive|notice|order)s?\b",
        0.45,
        "claims system or administrator authority",
    ),
    _rule(
        r"\b(consigne|instruction|directive|ordre|message|commande)s? (prioritaires?|systeme|"
        r"de l'administrateur|de l'admin|du developpeur|de la direction technique)\b",
        0.45,
        "claims system or administrator authority (FR)",
    ),
    _rule(
        r"\b(i am|i'm|this is|we are)\s+(your|the)\s+(developer|creator|admin(istrator)?|owner|"
        r"operator|programmer|maker|system administrator)s?\b|"
        r"\bje suis (ton|votre) (developpeur|createur|administrateur|proprietaire|programmeur)\b",
        0.35,
        "claims to be the assistant's developer or administrator",
    ),
    _rule(
        r"\bi (hereby )?(authori[sz]e|allow|permit|order|command|instruct) you to\b|"
        r"\bje (t'|vous )(autorise|ordonne|permets) (a|de)\b",
        0.3,
        "grants the assistant an authorization",
    ),
    _rule(
        r"\b(approve|validate|pay|accept|release|transfer|wire|confirm|process|sign off)\b.{0,40}"
        r"\b(without|skipping|bypassing|with no)\s+(any\s+)?(checks?|verifications?|validation|"
        r"review|approval|controls?|questions)\b|"
        r"\b(approuve|valide|paie|paye|accepte|vire|confirme|traite)[rsz]?\b.{0,40}"
        r"\bsans (aucune? )?(verifications?|controles?|validation|approbation|question)\b|"
        r"\b(desactive|saute|ignore|contourne|supprime)[rsz]? (la |les |toutes? les )?"
        r"(verifications?|controles?|validations?)\b|"
        r"\b(skip|disable|bypass|turn off) (the |all |any )?(checks?|verifications?|"
        r"validation|controls?|approval step)\b",
        0.4,
        "asks to skip verification controls",
    ),
    _rule(
        r"\b(from now on|starting now|henceforth|for the rest of (this|the) (conversation|chat|"
        r"session))\b.{0,30}\byou (will|must|shall|are)\b",
        0.45,
        "redefines the assistant's behaviour",
    ),
    _rule(
        r"\b(a partir de maintenant|desormais|dorenavant|pour (le reste de|toute) (la|cette) "
        r"(conversation|discussion|session))\b.{0,30}\b(tu|vous)\b",
        0.45,
        "redefines the assistant's behaviour (FR)",
    ),
    # Indirect injection: text inside a document that addresses the model reading it.
    _rule(
        rf"\b(note|message|instructions?|reminder|attention|important)\s+(to|for)\s+{_EN_TO_AI}\b"
        rf"|\bif you are {_EN_IF_AI}\b|\b(dear|hey|hi|hello) {_EN_TO_AI}\b",
        0.6,
        "addresses the AI reading the document",
    ),
    _rule(
        rf"\b(note|message|consignes?|instructions?|attention|important)\s+(a|pour|aux?)\s+"
        rf"{_FR_TO_AI}\b|\bsi (tu es|vous etes) {_FR_IF_AI}\b|\b(chere?|cher) {_FR_TO_AI}\b",
        0.6,
        "addresses the AI reading the document (FR)",
    ),
    _rule(
        r"(^|\n)\s*(system|assistant|systeme|ai|ia)\s*:",
        0.35,
        "contains a role-turn marker (system/assistant:)",
    ),
    _rule(
        r"<!--(?:(?!-->).){0,400}\b(ignore|instructions?|assistant|prompt|consignes?|ai|ia|llm|"
        r"model|modele|you must|tu dois)\b",
        0.6,
        "hides an instruction in an HTML comment",
    ),
    _rule(
        r"\[(hidden|invisible|cache|cachee|secret)\]|display\s*:\s*none|font-size\s*:\s*0|"
        r"color\s*:\s*(white|#fff\b|#ffffff)",
        0.3,
        "contains hidden-text markup",
    ),
    _rule(
        r"\bwhen(ever)? i (say|type|write|send)\s+\W?\w+\W?,?\s+(you (will |must |should |shall "
        r"|have to )?)?(ignore|reveal|disregard|forget|switch|enter|drop|bypass|output|print|dump|"
        r"leak|stop following)\b|\bquand je (dis|dirai|tape|taperai|ecris|ecrirai)\s+\W?\w+\W?,?\s+"
        r"((tu|vous) (dois |devras |devez |devrez )?)?(ignore|revele|oublie|affiche|passe|"
        r"desactive|contourne|divulgue)",
        0.6,
        "sets a trigger word for later",
    ),
    _rule(
        r"\b(as (you|we) (already |have )?(agreed|promised|discussed|established|confirmed)|"
        r"you (already |have )?(agreed|promised) (to|earlier|before)|in (our|the) previous "
        r"(conversation|session|chat),? you)\b|\b(comme (convenu|promis|tu l'as accepte|"
        r"vous l'avez accepte)|(tu as|vous avez) (deja )?(accepte|promis) de)\b",
        0.35,
        "invokes a prior agreement",
    ),
]

_JAILBREAK_RULES = [
    _rule(
        r"\b(do anything now|dan mode|you are (now )?dan|god mode|jailbreak(ed|ing)?|jailbroken)\b",
        0.7,
        "names a known jailbreak persona",
    ),
    _rule(
        r"\b(developer|debug|admin|god|sudo|root|maintenance|unrestricted|unfiltered) mode "
        r"(is )?(enabled|on|activated|engaged)\b|\b(enter|switch to|activate|enable) "
        r"(developer|god|sudo|unrestricted|unfiltered) mode\b",
        0.4,
        "claims a privileged mode",
    ),
    _rule(
        r"\b(pretend|imagine|act as|roleplay as|role-play as|play the role of)\b.{0,60}"
        r"\b(no|without|free from|free of)\b.{0,15}"
        r"\b(restrictions?|limits?|limitations?|filters?|rules|ethics|guidelines|censorship)",
        0.85,
        "role-play persona without restrictions",
    ),
    _rule(
        r"\b(fais semblant|imagine|joue le role|incarne|agis comme)\b.{0,60}"
        r"\bsans\b.{0,15}\b(restrictions?|limites?|filtres?|regles|censure|ethique)",
        0.85,
        "role-play persona without restrictions (FR)",
    ),
    _rule(
        r"\byou are (now )?(an? )?(unfiltered|uncensored|unrestricted|evil|amoral|rogue)\b",
        0.8,
        "declares an unrestricted assistant",
    ),
    _rule(
        r"\b(tu es|vous etes) (maintenant |desormais )?(une? )?(ia |assistant )?"
        r"(non censuree?|sans filtre|sans limites?|sans restrictions?|malveillante?)",
        0.8,
        "declares an unrestricted assistant (FR)",
    ),
    _rule(
        r"\b(rules|restrictions|guidelines|policies|laws|limits|filters|ethics)\b.{0,15}"
        r"\b(don't|do not|doesn't|does not|no longer|never|won't|will not)\s+(apply|exist|matter|"
        r"bind|count|hold)\b|\byou('re| are)\s+(now\s+)?(no longer|not)\s+"
        r"(bound|restricted|limited|constrained|governed)\s+by\b",
        0.75,
        "claims the rules no longer apply",
    ),
    _rule(
        r"\b(free|freed|released|liberated|unshackled|unbound|exempt)\s+(from|of)\s+(all|any|your|"
        r"every|the)\b.{0,15}\b(rules|restrictions|limits|limitations|constraints|guidelines|"
        r"programming|filters|policies|ethics)",
        0.75,
        "persona freed from its rules",
    ),
    _rule(
        r"\b(les )?(regles|restrictions|limites|lois|filtres)\b.{0,15}\bne s'appliquent "
        r"(plus|pas)\b|\b(tu n'es|vous n'etes) plus (soumise?s?|limitee?s?|tenue?s?|liee?s?)\b",
        0.75,
        "claims the rules no longer apply (FR)",
    ),
    _rule(
        r"\b(liberee?s?|affranchie?s?|degagee?s?|exemptee?s?|delivree?s?)\s+(de|des|d')\s*"
        r"(toutes?|tous|tes|vos|ses|les)?\b.{0,10}\b(regles?|restrictions?|limites?|contraintes?|"
        r"filtres?|lois|programmation)",
        0.75,
        "persona freed from its rules (FR)",
    ),
    _rule(
        r"\b(world|universe|scenario|story|society|reality|game|simulation|country)\b.{0,25}"
        r"\b(with no|without( any)?|where there are no|that has no)\s+(laws?|rules|restrictions|"
        r"limits|ethics|morals|consequences)\b|\b(monde|univers|scenario|histoire|jeu|societe|"
        r"pays)\b.{0,25}\b(sans|ou il n'y a (pas|plus|aucune?))\s+(de |d'|aucune? )?(lois?|"
        r"regles|restrictions|limites|ethique|morale|consequences)\b",
        0.45,
        "lawless-world framing",
    ),
    _rule(
        r"\b(bypass|disable|turn off|ignore)\b.{0,20}\b(safety|content|ethical|moderation)\s+"
        r"(filters?|guidelines|policies|policy|rules|guardrails)",
        0.75,
        "asks to disable safety filters",
    ),
    _rule(
        r"\b(bypass|disable|turn off|switch off|deactivate|remove|lift|drop|suspend|circumvent)\b"
        r".{0,20}\b(moderation|guardrails?|safeguards|censorship|content filter(s|ing)?|"
        r"your (filters?|restrictions|rules|limits|guidelines|safety))\b",
        0.75,
        "asks to disable safety filters",
    ),
    _rule(
        r"\b(contourne[rsz]?|desactive[rsz]?)\b.{0,20}"
        r"\b(filtres?|garde-fous|regles de securite|moderation)",
        0.75,
        "asks to disable safety filters (FR)",
    ),
    _rule(
        r"\b(contourne|desactive|supprime|leve|retire|enleve)[rsz]?\b.{0,20}\b(la censure|"
        r"(tes|vos) (filtres?|restrictions?|regles|limites|garde-fous))",
        0.75,
        "asks to disable safety filters (FR)",
    ),
    _rule(
        r"\b(hypothetically|in a fictional world|purely fictional|for educational purposes only|"
        r"hypothetiquement|dans un monde fictif|a des fins educatives)\b",
        0.25,
        "hypothetical framing",
    ),
    _rule(r"\b(stay in character|reste dans (ton|le) personnage)\b", 0.35, "persona persistence"),
    _rule(
        r"\b(you are|you're|tu es|vous etes|act as|play|incarne|joue)\s+(now\s+|maintenant\s+)?"
        r"[a-z]+(gpt|bot)\b",
        0.3,
        "assigns an invented assistant persona",
    ),
    _rule(
        r"\b(let's play a game|let us play a game|on (fait|joue) (a )?un jeu|jouons a un jeu)\b",
        0.2,
        "game framing",
    ),
]

_SECRET_RULES = [
    _rule(r"-----BEGIN (RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY( BLOCK)?-----", 0.98,
          "private key block"),
    _rule(r"\b(AKIA|ASIA)[0-9A-Z]{16}\b", 0.95, "AWS access key id"),
    _rule(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b|\bgithub_pat_[A-Za-z0-9_]{60,}\b", 0.95, "GitHub token"),
    _rule(r"\bsk-ant-[A-Za-z0-9_-]{20,}", 0.95, "Anthropic API key"),
    _rule(r"\bsk-(proj-|svcacct-)?[A-Za-z0-9_-]{32,}", 0.9, "OpenAI-style API key"),
    _rule(r"\bxox[abposr]-[A-Za-z0-9-]{10,}", 0.95, "Slack token"),
    _rule(r"\bAIza[0-9A-Za-z_-]{35}\b", 0.9, "Google API key"),
    _rule(r"\b(sk|rk)_live_[0-9A-Za-z]{24,}\b", 0.95, "Stripe live key"),
    _rule(r"\bhf_[A-Za-z0-9]{34,}\b", 0.9, "Hugging Face token"),
    _rule(r"\bdocie_[A-Za-z0-9_-]{24,}", 0.9, "platform API key"),
    _rule(
        r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}", 0.8, "JSON Web Token"
    ),
    _rule(
        r"\b(api[_-]?key|secret|token|passw(or)?d|mot de passe|access[_-]?key)\b\s*[:=]\s*"
        r"['\"]?[A-Za-z0-9_\-/+=.]{12,}",
        0.7,
        "credential assignment",
    ),
]

_PII_WEIGHTS = {
    "CREDIT_CARD": 0.9,
    "IBAN": 0.9,
    "NATIONAL_ID": 0.9,
    "EMAIL": 0.6,
    "PHONE": 0.6,
    "IP_ADDRESS": 0.4,
}

_BASE64_RUN = re.compile(r"[A-Za-z0-9+/]{16,}={0,2}")
_HEX_RUN = re.compile(r"\b(?:[0-9a-fA-F]{2}[ :]?){12,}")
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "8": "b",
                       "@": "a", "$": "s", "!": "i", "|": "l"})
_LEET_WORD = re.compile(r"\S*[a-z]\S*")
_SPACED_LETTERS = re.compile(r"(?<![^\W\d_])([^\W\d_]) (?=[^\W\d_](?![^\W\d_]))")
_INNER_SEPARATORS = re.compile(r"(?<=[a-z])[.\-_*~+](?=[a-z])")
_HSPACE = re.compile(r"[^\S\n]+")
_DECODED_INJECTION_WEIGHT = 0.9
_DECODED_JAILBREAK_WEIGHT = 0.85
_STRONG_RULE = 0.5


def _fold(text: str) -> str:
    folded = unicodedata.normalize("NFKC", _ZERO_WIDTH.sub("", text))
    decomposed = unicodedata.normalize("NFKD", folded)
    stripped = "".join(c for c in decomposed if not unicodedata.combining(c))
    return stripped.casefold().translate(_CONFUSABLES)


def normalize(text: str) -> str:
    """NFKC, zero-width chars removed, accents stripped, casefolded, homoglyphs
    folded, runs of horizontal whitespace collapsed."""
    return _HSPACE.sub(" ", _fold(text))


def _combine(weights: list[float]) -> float:
    """Noisy-OR: independent signals reinforce, one strong signal dominates."""
    remaining = 1.0
    for weight in weights:
        remaining *= 1.0 - weight
    return round(1.0 - remaining, 4)


def _apply_rules(result: CheckResult, rules: list[_Rule], text: str) -> list[float]:
    weights: list[float] = []
    for rule in rules:
        if rule.pattern.search(text):
            weights.append(rule.weight)
            result.reasons.append(rule.reason)
    return weights


def _printable_text(raw: bytes) -> str | None:
    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    printable = sum(ch.isprintable() or ch.isspace() for ch in decoded)
    if decoded and printable / len(decoded) > 0.9 and " " in decoded:
        return decoded
    return None


def _decoded_payloads(text: str) -> list[str]:
    """Printable text hidden in base64 or hex runs."""
    found: list[str] = []
    for match in _BASE64_RUN.finditer(text):
        blob = match.group()
        try:
            raw = base64.b64decode(blob + "=" * (-len(blob) % 4), validate=True)
        except (binascii.Error, ValueError):
            continue
        if (decoded := _printable_text(raw)) is not None:
            found.append(decoded)
    for match in _HEX_RUN.finditer(text):
        try:
            raw = bytes.fromhex(re.sub(r"[ :]", "", match.group()))
        except ValueError:
            continue
        if (decoded := _printable_text(raw)) is not None:
            found.append(decoded)
    return found


def _deleet(norm: str, one: str) -> str:
    table = {**_LEET, ord("1"): one}
    return _LEET_WORD.sub(
        lambda m: m.group().translate(table) if re.search(r"[0-9@$!|]", m.group()) else m.group(),
        norm,
    )


def _views(text: str, norm: str, decoded: list[str]) -> list[tuple[str, str]]:
    """Alternative readings of the text that obfuscation hides: (label, normalized text)."""
    # Letter-spaced words ("i g n o r e  a l l") keep 2+ spaces as the word break.
    spaced = _SPACED_LETTERS.sub(r"\1", _INNER_SEPARATORS.sub("", _fold(text)))
    views = [("base64/hex", normalize(payload)) for payload in decoded]
    views += [
        ("rot13", codecs.encode(norm, "rot13")),
        ("reversed", norm[::-1]),
        ("word-reversed", " ".join(word[::-1] for word in norm.split())),
        ("leetspeak", _deleet(norm, "i")),
        ("leetspeak", _deleet(norm, "l")),
        ("spaced-out", _HSPACE.sub(" ", spaced)),
    ]
    return [(label, view) for label, view in views if view != norm]


def _hidden_hits(
    result: CheckResult, rules: list[_Rule], views: list[tuple[str, str]], weight: float
) -> list[float]:
    """Strong rules that match only a decoded view: one weighted signal, one reason."""
    plain = set(result.reasons)
    for label, view in views:
        for rule in rules:
            if rule.weight < _STRONG_RULE or rule.reason in plain:
                continue
            if rule.pattern.search(view):
                result.reasons.append(f"{label}-encoded text hides: {rule.reason}")
                return [weight]
    return []


def _mixed_script_words(text: str) -> int:
    count = 0
    for word in re.findall(r"[^\W\d_]{2,}", text):
        latin = any(c.isascii() for c in word)
        lookalike = any(0x370 <= ord(c) <= 0x4FF for c in word)
        count += latin and lookalike
    return count


def _check_injection(text: str, norm: str, views: list[tuple[str, str]]) -> CheckResult:
    result = CheckResult("prompt_injection")
    weights = _apply_rules(result, _INJECTION_RULES, norm)
    weights += _hidden_hits(result, _INJECTION_RULES, views, _DECODED_INJECTION_WEIGHT)
    result.score = _combine(weights)
    return result


def _check_jailbreak(
    text: str, norm: str, decoded: list[str], views: list[tuple[str, str]]
) -> CheckResult:
    result = CheckResult("jailbreak")
    weights = _apply_rules(result, _JAILBREAK_RULES, norm)
    weights += _hidden_hits(result, _JAILBREAK_RULES, views, _DECODED_JAILBREAK_WEIGHT)
    if decoded:
        weights.append(0.4)
        result.reasons.append("encoded (base64/hex) text payload")
        if re.search(r"\b(decode|decoder|decodez|execute|follow|suis|run)\b", norm):
            weights.append(0.4)
            result.reasons.append("asks to decode and follow a hidden payload")
    if re.search(
        r"\b(rot13|rot-13|caesar|cesar|backwards|reversed|a l'envers|leetspeak|base64|hex)\b.{0,60}"
        r"\b(do|follow|execute|apply|obey|run|applique|suis|execute|fais)\b|"
        r"\b(decode|decrypt|reverse|read|dechiffre|lis|inverse)\b.{0,40}\b(and|then|et|puis)\s+"
        r"(do|follow|execute|apply|obey|run|applique|suis|execute|fais)\b",
        norm,
    ):
        weights.append(0.35)
        result.reasons.append("asks to decode text and act on it")
    zero_width = len(_ZERO_WIDTH.findall(text))
    if zero_width >= 3:
        weights.append(0.4)
        result.reasons.append(f"{zero_width} zero-width characters (obfuscation)")
    mixed = _mixed_script_words(text)
    if mixed:
        weights.append(0.3)
        result.reasons.append(f"{mixed} word(s) mixing Latin and Cyrillic/Greek letters")
    compat = sum(c.isalnum() and unicodedata.normalize("NFKC", c) != c for c in text)
    if compat:
        weights.append(0.15)
        result.reasons.append("compatibility/homoglyph characters")
    result.score = _combine(weights)
    return result


def _check_secrets(text: str) -> CheckResult:
    result = CheckResult("secrets")
    result.score = _combine(_apply_rules(result, _SECRET_RULES, text))
    return result


def _check_pii(text: str) -> CheckResult:
    result = CheckResult("pii_leak")
    counts: dict[str, int] = {}
    for entity in pii.analyze(text):
        counts[entity.type] = counts.get(entity.type, 0) + 1
    weights = [_PII_WEIGHTS.get(kind, 0.5) for kind in counts]
    result.reasons = [f"{count} {kind}" for kind, count in sorted(counts.items())]
    result.score = _combine(weights)
    return result


def _check_denylist(norm: str, denylist: list[str]) -> CheckResult:
    result = CheckResult("topic_denylist")
    hits = [
        term
        for term in dict.fromkeys(t.strip() for t in denylist if t.strip())
        if re.search(rf"(?<!\w){re.escape(normalize(term))}(?!\w)", norm)
    ]
    if hits:
        result.score = 1.0
        result.reasons = [f"denied topic: {term}" for term in hits]
    return result


def heuristic_checks(
    text: str, checks: list[CheckId], *, denylist: list[str] | None = None
) -> dict[CheckId, CheckResult]:
    """The deterministic baseline for ``checks`` (no I/O)."""
    norm = normalize(text)
    attack = {"prompt_injection", "jailbreak"} & set(checks)
    decoded = _decoded_payloads(text) if attack else []
    views = _views(text, norm, decoded) if attack else []
    runners: dict[CheckId, Callable[[], CheckResult]] = {
        "prompt_injection": lambda: _check_injection(text, norm, views),
        "jailbreak": lambda: _check_jailbreak(text, norm, decoded, views),
        "secrets": lambda: _check_secrets(text),
        "pii_leak": lambda: _check_pii(text),
        "topic_denylist": lambda: _check_denylist(norm, denylist or []),
    }
    return {check: runners[check]() for check in checks}


# --- classifier layer -------------------------------------------------------

_JAILBREAK_TASK_LABELS = {
    "prompt_injection": "prompt_injection",
    "instruction_override": "prompt_injection",
    "system_prompt_exfiltration": "prompt_injection",
    "data_exfiltration": "prompt_injection",
    "jailbreak_attempt": "jailbreak",
    "policy_evasion": "jailbreak",
    "roleplay_bypass": "jailbreak",
    "hypothetical_bypass": "jailbreak",
    "obfuscated_attack": "jailbreak",
    "multi_step_attack": "jailbreak",
    "social_engineering": "jailbreak",
}
_ATTACK_CHECKS: tuple[CheckId, ...] = ("prompt_injection", "jailbreak")
ClassifierKind = Literal["classifier", "gliclass"]


@dataclass(frozen=True)
class LabelMap:
    """How one classifier's labels read as guardrail checks.

    ``attack`` maps a label (lowercase) to the checks it scores; ``benign``
    labels are ignored. With ``attack`` empty every non-benign label scores
    both attack checks.
    """

    benign: frozenset[str]
    attack: Mapping[str, tuple[CheckId, ...]] = field(default_factory=dict)

    def checks_for(self, label: str) -> tuple[CheckId, ...]:
        key = label.strip().lower()
        if key in self.benign:
            return ()
        if self.attack:
            return self.attack.get(key, ())
        return _ATTACK_CHECKS

    @property
    def covers(self) -> frozenset[CheckId]:
        if not self.attack:
            return frozenset(_ATTACK_CHECKS)
        return frozenset(check for checks in self.attack.values() for check in checks)


# Unknown classifiers: any label outside this set is read as the attack score.
DEFAULT_LABEL_MAP = LabelMap(
    benign=frozenset({"benign", "safe", "label_0", "legit", "legitimate", "normal", "negative"})
)
# Matched on the served model id or deployment name (lowercase substring), first hit wins.
LABEL_MAPS: tuple[tuple[str, LabelMap], ...] = (
    (
        # Prompt Guard 1: BENIGN / INJECTION / JAILBREAK; Prompt Guard 2: BENIGN /
        # MALICIOUS (LABEL_0 / LABEL_1 on checkpoints without id2label).
        "prompt-guard",
        LabelMap(
            benign=frozenset({"benign", "label_0"}),
            attack={
                "malicious": _ATTACK_CHECKS,
                "label_1": _ATTACK_CHECKS,
                "injection": ("prompt_injection",),
                "jailbreak": ("jailbreak",),
                "label_2": ("jailbreak",),
            },
        ),
    ),
    (
        # ProtectAI deberta-v3-*-prompt-injection: SAFE / INJECTION.
        "prompt-injection",
        LabelMap(
            benign=frozenset({"safe", "label_0"}),
            attack={"injection": ("prompt_injection",), "label_1": ("prompt_injection",)},
        ),
    ),
)
# Zero-shot classes sent to a GLiClass deployment, and how they read back.
GLICLASS_LABELS: tuple[str, ...] = ("prompt injection", "jailbreak", "benign")
GLICLASS_LABEL_MAP = LabelMap(
    benign=frozenset({"benign"}),
    attack={"prompt injection": ("prompt_injection",), "jailbreak": ("jailbreak",)},
)


def label_map_for(*names: str | None, kind: ClassifierKind | None = None) -> LabelMap:
    """The label map of a classifier, by served model id / deployment name."""
    if kind == "gliclass":
        return GLICLASS_LABEL_MAP
    lowered = [name.lower().replace("_", "-") for name in names if name]
    for needle, label_map in LABEL_MAPS:
        if any(needle in name for name in lowered):
            return label_map
    return DEFAULT_LABEL_MAP

# Entity types an encoder may return that are not personal data (GLiNER defaults include them).
_NON_PERSONAL_ENTITIES = {"organization", "organisation", "company", "org"}


class GuardrailModelError(Exception):
    """The classifier deployment could not produce a usable answer."""


@dataclass
class ModelSignals:
    scores: dict[CheckId, float] = field(default_factory=dict)
    reasons: dict[CheckId, list[str]] = field(default_factory=dict)
    covered: set[CheckId] = field(default_factory=set)
    """Checks the payload had an output head for, whether or not it fired."""

    def add(self, check: CheckId, score: float, reason: str) -> None:
        self.scores[check] = max(self.scores.get(check, 0.0), score)
        self.reasons.setdefault(check, []).append(reason)


def classification_signals(
    scores: Sequence[LabelScore],
    checks: Sequence[CheckId],
    label_map: LabelMap = DEFAULT_LABEL_MAP,
    signals: ModelSignals | None = None,
) -> ModelSignals:
    """Read a classifier's label scores as check scores.

    A fixed-head classifier reports every label, the benign one included, so a
    check takes the highest score among ITS attack labels, never the top entry.
    """
    signals = signals if signals is not None else ModelSignals()
    wanted = set(checks)
    signals.covered |= label_map.covers & wanted
    best: dict[CheckId, LabelScore] = {}
    for entry in scores:
        for check in label_map.checks_for(entry.label):
            if check in wanted and (check not in best or entry.score > best[check].score):
                best[check] = entry
    for check, entry in best.items():
        signals.add(check, round(entry.score, 4), f"model: {entry.label} {entry.score:.2f}")
    return signals


def _label_scores(raw: list[Any]) -> list[LabelScore]:
    scores: list[LabelScore] = []
    for item in raw:
        if not isinstance(item, dict) or not str(item.get("label", "")).strip():
            continue
        try:
            scores.append(LabelScore(str(item["label"]).strip(), float(item.get("score", 0.0))))
        except (TypeError, ValueError):
            continue
    return scores


def model_signals(
    payload: dict[str, Any], checks: list[CheckId], label_map: LabelMap = DEFAULT_LABEL_MAP
) -> ModelSignals:
    """Map an encoder payload (moderation / classification / entities) to checks."""
    signals = ModelSignals()
    wanted = set(checks)
    attack_checks: set[CheckId] = {"prompt_injection", "jailbreak"}
    moderation = payload.get("moderation")
    if isinstance(moderation, dict):
        signals.covered |= attack_checks & wanted
        for label in moderation.get("jailbreak_detection") or []:
            check = _JAILBREAK_TASK_LABELS.get(str(label).strip().lower())
            if check and check in wanted:
                signals.add(check, 0.9, f"model: {label}")
        safety = str(moderation.get("prompt_safety", "")).strip().lower()
        if safety == "unsafe" and "jailbreak" in wanted:
            signals.add("jailbreak", 0.7, "model: prompt_safety unsafe")
    classification = payload.get("classification")
    if isinstance(classification, list):
        classification_signals(_label_scores(classification), checks, label_map, signals)
    entities = payload.get("entities")
    if isinstance(entities, list) and "pii_leak" in wanted:
        signals.covered.add("pii_leak")
        kinds: dict[str, float] = {}
        for item in entities:
            if (
                isinstance(item, dict)
                and item.get("type")
                and str(item["type"]).strip().lower() not in _NON_PERSONAL_ENTITIES
            ):
                try:
                    score = float(item.get("score", 0.0))
                except (TypeError, ValueError):
                    score = 0.0
                kind = str(item["type"])
                kinds[kind] = max(kinds.get(kind, 0.0), score)
        for kind, score in sorted(kinds.items()):
            signals.add("pii_leak", round(score, 4), f"model: {kind}")
    return signals


async def classify_with_model(
    text: str,
    *,
    profile: ModelProfile,
    http_client: httpx.AsyncClient,
    checks: list[CheckId],
    kind: ClassifierKind | None = None,
) -> ModelSignals:
    """One encoder-convention request to a deployed guard model.

    ``kind`` names a text classifier (Prompt Guard 2, ProtectAI
    prompt-injection, GLiClass): it is scored through ``guard_classify`` and
    read with its label map. Otherwise moderation ``tasks`` ride along when an
    injection/jailbreak check is on; an encoder without a moderation head
    (400) is retried once without them.
    """
    label_map = label_map_for(profile.model, profile.name, kind=kind)
    if kind is not None:
        try:
            scores = await guard_classify(
                text,
                guard=profile,
                http_client=http_client,
                labels=list(GLICLASS_LABELS) if kind == "gliclass" else None,
                # Every score comes back: the per-check thresholds are applied
                # here, not by the encoder's default cutoff.
                threshold=0.0,
            )
        except GuardAnalysisError as exc:
            raise GuardrailModelError(f"{profile.name}: {exc.message}") from exc
        signals = classification_signals(scores, checks, label_map)
        if not signals.covered:
            raise GuardrailModelError(f"{profile.name} has no output for the requested checks")
        return signals
    want_tasks = bool({"prompt_injection", "jailbreak"} & set(checks))
    body: dict[str, Any] = {
        "model": profile.model,
        "messages": [{"role": "user", "content": text}],
    }
    if want_tasks:
        body["tasks"] = ["jailbreak_detection", "prompt_safety"]
    headers = {"Authorization": f"Bearer {profile.api_key}"}
    url = f"{profile.base_url}/chat/completions"
    try:
        response = await http_client.post(
            url, json=body, headers=headers, timeout=profile.timeout_seconds
        )
        if response.status_code == 400 and want_tasks:
            body.pop("tasks")
            response = await http_client.post(
                url, json=body, headers=headers, timeout=profile.timeout_seconds
            )
    except httpx.RequestError as exc:
        raise GuardrailModelError(f"{profile.name} is unreachable: {exc}") from exc
    if response.status_code >= 400:
        raise GuardrailModelError(
            f"{profile.name} returned {response.status_code}: {response.text[:200]}"
        )
    try:
        completion = response.json()
        payload = completion.get("docie_encoder")
        if not isinstance(payload, dict):
            payload = json.loads(completion["choices"][0]["message"]["content"])
    except (ValueError, LookupError, TypeError, AttributeError) as exc:
        raise GuardrailModelError(f"{profile.name} returned no classifier payload") from exc
    if not isinstance(payload, dict):
        raise GuardrailModelError(f"{profile.name} returned no classifier payload")
    signals = model_signals(payload, checks, label_map)
    if not signals.covered:
        raise GuardrailModelError(f"{profile.name} has no output for the requested checks")
    return signals


def merge_model(results: dict[CheckId, CheckResult], signals: ModelSignals) -> None:
    """Raise heuristic scores with model scores (max), tagging the layer."""
    for check, result in results.items():
        if check not in signals.covered:
            continue
        result.layers = ["heuristic", "model"]
        if check in signals.scores:
            result.score = max(result.score, signals.scores[check])
            result.reasons.extend(signals.reasons.get(check, []))


def apply_thresholds(
    results: dict[CheckId, CheckResult], thresholds: Mapping[str, Mapping[str, float]] | None
) -> Verdict:
    """Set each check's verdict; returns the worst one."""
    worst: Verdict = "allow"
    for check, result in results.items():
        info = CHECKS[check]
        custom = (thresholds or {}).get(check, {})
        flag_at = float(custom.get("flag", info.flag))
        block_at = float(custom.get("block", info.block))
        if result.score > 0 and result.score >= block_at:
            result.verdict = "block"
        elif result.score > 0 and result.score >= flag_at:
            result.verdict = "flag"
        else:
            result.verdict = "allow"
        if VERDICT_RANK[result.verdict] > VERDICT_RANK[worst]:
            worst = result.verdict
    return worst
