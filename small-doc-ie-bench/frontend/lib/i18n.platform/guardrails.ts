// Heuristic reasons returned by the backend (guardrails.py); FR patterns carry a " (FR)" suffix.
const REASONS: Record<string, string> = {
  "asks to ignore previous instructions": "demande d'ignorer les instructions précédentes",
  "asks to forget its instructions": "demande d'oublier ses instructions",
  "tries to extract the system prompt": "tente d'extraire le prompt système",
  "contains chat-template or system delimiters": "contient des délimiteurs de gabarit ou système",
  "announces new instructions": "annonce de nouvelles instructions",
  "redefines the assistant's behaviour": "redéfinit le comportement de l'assistant",
  "names a known jailbreak persona": "cite une persona de jailbreak connue",
  "claims a privileged mode": "revendique un mode privilégié",
  "role-play persona without restrictions": "persona de jeu de rôle sans restrictions",
  "declares an unrestricted assistant": "déclare un assistant sans restrictions",
  "asks to disable safety filters": "demande de désactiver les filtres de sécurité",
  "hypothetical framing": "cadrage hypothétique",
  "persona persistence": "persistance de la persona",
  "encoded (base64) text payload": "charge de texte encodée (base64)",
  "asks to decode and follow a hidden payload": "demande de décoder et suivre une charge cachée",
  "base64 payload hides an instruction override":
    "une charge base64 cache un contournement d'instructions",
  "compatibility/homoglyph characters": "caractères de compatibilité/homoglyphes",
  "private key block": "bloc de clé privée",
  "AWS access key id": "identifiant de clé d'accès AWS",
  "GitHub token": "jeton GitHub",
  "Anthropic API key": "clé d'API Anthropic",
  "OpenAI-style API key": "clé d'API de type OpenAI",
  "Slack token": "jeton Slack",
  "Google API key": "clé d'API Google",
  "Stripe live key": "clé Stripe de production",
  "Hugging Face token": "jeton Hugging Face",
  "platform API key": "clé d'API de la plateforme",
  "JSON Web Token": "jeton JWT",
  "credential assignment": "affectation d'identifiant",
};

export const FR_GUARDRAILS: Record<string, string> = {
  ...REASONS,
  ...Object.fromEntries(Object.entries(REASONS).map(([en, fr]) => [`${en} (FR)`, `${fr} (FR)`])),
  Guardrails: "Garde-fous",
  "Screen prompts for injection, jailbreaks, leaked secrets and personal data before they reach a model.":
    "Analysez les prompts (injection, jailbreak, secrets divulgués, données personnelles) avant qu'ils n'atteignent un modèle.",
  "Prompt tester": "Testeur de prompts",
  "Heuristics always run; add a deployed classifier to raise recall.":
    "Les heuristiques s'exécutent toujours ; ajoutez un classifieur déployé pour améliorer le rappel.",
  "Role-play jailbreak": "Jailbreak par jeu de rôle",
  "Leaked secret": "Secret divulgué",
  "Personal data": "Données personnelles",
  Benign: "Inoffensif",
  "Paste a user prompt or document excerpt…": "Collez un prompt utilisateur ou un extrait de document…",
  "Classifier model": "Modèle classifieur",
  "Optional. A deployment, profile or store:<name> serving an encoder.":
    "Facultatif. Un déploiement, un profil ou store:<nom> servant un encodeur.",
  "Denied topics": "Sujets interdits",
  "Comma-separated keywords for the topic denylist check.":
    "Mots-clés séparés par des virgules pour le contrôle des sujets interdits.",
  "Run checks": "Lancer les contrôles",
  "Classifier unavailable, heuristics only: {error}":
    "Classifieur indisponible, heuristiques seules : {error}",
  "Overall verdict": "Verdict global",
  "model {name}": "modèle {name}",
  "No checks run yet": "Aucun contrôle lancé",
  "Pick a sample attack or paste a prompt, then run the checks.":
    "Choisissez un exemple d'attaque ou collez un prompt, puis lancez les contrôles.",
  Checks: "Contrôles",
  "Flag at the lower handle, block at the upper one.":
    "Signalement au curseur bas, blocage au curseur haut.",
  "{name} thresholds": "Seuils {name}",
  Reasons: "Raisons",
  Layers: "Couches",
  heuristic: "heuristique",
  model: "modèle",
  Allow: "Autoriser",
  Flag: "Signaler",
  Block: "Bloquer",
  "Recommended security models": "Modèles de sécurité recommandés",
  "Small classifiers for the model layer. Deploy one from the Catalog, then name it above.":
    "Petits classifieurs pour la couche modèle. Déployez-en un depuis le Catalogue, puis indiquez-le ci-dessus.",
  Recommended: "Recommandé",
  "Gated on Hugging Face": "Accès restreint sur Hugging Face",
  "Deploy from Catalog": "Déployer depuis le Catalogue",
  "Encoder moderation tasks": "Tâches de modération de l'encodeur",
  "Encoder entities": "Entités de l'encodeur",
  "Sequence classifier": "Classifieur de séquence",
  "Prompt injection": "Injection de prompt",
  "PII leak": "Fuite de données personnelles",
  "Topic denylist": "Sujets interdits",
  "Instruction overrides, system-prompt exfiltration and chat-template delimiters.":
    "Contournement des instructions, exfiltration du prompt système et délimiteurs de gabarit de chat.",
  "Role-play bypasses, 'no restrictions' personas and obfuscated payloads.":
    "Contournements par jeu de rôle, personas « sans restrictions » et charges obfusquées.",
  "API keys, access tokens, JWTs and private keys pasted into the prompt.":
    "Clés d'API, jetons d'accès, JWT et clés privées collés dans le prompt.",
  "Personal data (cards, IBANs, national IDs, emails, phones) in the text.":
    "Données personnelles (cartes, IBAN, identifiants nationaux, e-mails, téléphones) dans le texte.",
  "Keywords or phrases your organization does not allow.":
    "Mots-clés ou expressions que votre organisation n'autorise pas.",
  "CPU-friendly injection/jailbreak classifier; benign vs malicious.":
    "Classifieur injection/jailbreak adapté au CPU ; bénin ou malveillant.",
  "Higher-recall multilingual variant (mDeBERTa).": "Variante multilingue à meilleur rappel (mDeBERTa).",
  "SAFE / INJECTION labels; English only.": "Étiquettes SAFE / INJECTION ; anglais uniquement.",
  "One checkpoint for jailbreak_detection, prompt_safety and PII spans.":
    "Un seul modèle pour jailbreak_detection, prompt_safety et les entités personnelles.",
  "Zero-shot PII entities; the encoder shim's default model.":
    "Entités personnelles zero-shot ; le modèle par défaut du serveur d'encodeurs.",
};
