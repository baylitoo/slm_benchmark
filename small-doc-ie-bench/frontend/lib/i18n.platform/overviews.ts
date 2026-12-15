// Product nav labels (Parse, Runs, ...) are translated in shell.ts; not repeated here.
// Strings rendered by components/patterns/ProductOverview itself.
const FR_OVERVIEW_SHARED: Record<string, string> = {
  "ADBI AI Platform": "Plateforme IA ADBI",
  Capabilities: "Fonctionnalités",
  Open: "Ouvrir",
  "How it works": "Fonctionnement",
  "Example pipelines": "Exemples de pipelines",
  "Copy curl example": "Copier l'exemple curl",
  Copied: "Copié",
  "Every call is authenticated with an X-API-Key header.":
    "Chaque appel est authentifié par un en-tête X-API-Key.",
  "Create an API key": "Créer une clé API",
  "Why on-prem": "Pourquoi sur site",
  "Data stays on your servers": "Les données restent sur vos serveurs",
  "Documents and prompts never leave your infrastructure.":
    "Documents et prompts ne quittent jamais votre infrastructure.",
  "Metered per API key": "Mesuré par clé API",
  "Every request is attributed to a key, so usage maps to a team or client.":
    "Chaque requête est rattachée à une clé : l'usage se répartit par équipe ou par client.",
  "Lower cost at volume": "Moins cher à grande échelle",
  "Small models cost less than frontier APIs for simple, high-volume tasks.":
    "Pour des tâches simples à fort volume, les petits modèles coûtent moins cher que les API des grands modèles.",
};

export const FR_DOCUMENTS_OVERVIEW: Record<string, string> = {
  ...FR_OVERVIEW_SHARED,
  "Turn PDFs and scans into clean text, retrieval-ready chunks, vectors and validated fields, on your own servers.":
    "Transformez PDF et scans en texte propre, en fragments prêts pour la recherche, en vecteurs et en champs validés, sur vos propres serveurs.",
  "Parse a document": "Analyser un document",
  "Extract fields": "Extraire des champs",
  "Read the PDF text layer, or OCR with Tesseract, PaddleOCR or an OCR vision model. Pick the strategy per document.":
    "Lisez la couche texte du PDF, ou faites l'OCR avec Tesseract, PaddleOCR ou un modèle de vision OCR. Choisissez la stratégie par document.",
  "Split text with fixed, hierarchical, sentence, markdown or semantic chunking for retrieval.":
    "Découpez le texte en fragments fixes, hiérarchiques, par phrase, markdown ou sémantiques pour la recherche.",
  "Vectorize text chunks, page images or native PDFs with the embedding models you serve.":
    "Vectorisez fragments de texte, images de pages ou PDF natifs avec les modèles d'embedding que vous servez.",
  "Pull typed fields into a JSON schema you define, validated on every response.":
    "Extrayez des champs typés selon un schéma JSON que vous définissez, validé à chaque réponse.",
  "Check low-confidence extractions against the source page before they reach your systems.":
    "Vérifiez les extractions peu fiables face à la page source avant qu'elles n'atteignent vos systèmes.",
  "Send a document": "Envoyez un document",
  "Upload a PDF or image through the UI or the API.": "Importez un PDF ou une image via l'interface ou l'API.",
  "Choose a strategy": "Choisissez une stratégie",
  "Text layer, OCR engine or vision model, then chunking and embedding settings.":
    "Couche texte, moteur OCR ou modèle de vision, puis paramètres de découpage et de vectorisation.",
  "Use the output": "Exploitez le résultat",
  "Get markdown, chunks, vectors or schema-valid JSON back in one call.":
    "Récupérez markdown, fragments, vecteurs ou JSON conforme au schéma en un seul appel.",
  "Parse a document to text and markdown.": "Convertit un document en texte et en markdown.",
};

export const FR_SECURITY_OVERVIEW: Record<string, string> = {
  ...FR_OVERVIEW_SHARED,
  "Find and protect personal data, and block unsafe prompts before they reach a model, with every decision logged.":
    "Repérez et protégez les données personnelles, bloquez les prompts dangereux avant qu'ils n'atteignent un modèle, et journalisez chaque décision.",
  "Detect PII": "Détecter les données personnelles",
  "Anonymize text": "Anonymiser un texte",
  "Regex rules for structured identifiers plus small NER models for names, addresses and organizations.":
    "Règles regex pour les identifiants structurés et petits modèles NER pour les noms, adresses et organisations.",
  "Replace detected spans with reversible placeholders, masks, hashes or consistent pseudonyms.":
    "Remplacez les segments détectés par des marqueurs réversibles, des masques, des empreintes ou des pseudonymes cohérents.",
  "Flag prompt injection, jailbreak attempts and leaked secrets before a request is served.":
    "Signalez injections de prompt, tentatives de jailbreak et fuites de secrets avant de servir la requête.",
  "Every detection and block, with the key, the rule and the time, ready for compliance review.":
    "Chaque détection et chaque blocage, avec la clé, la règle et l'heure, prêts pour un contrôle de conformité.",
  "Send text": "Envoyez du texte",
  "Prompts, documents or model outputs through the UI or the API.":
    "Prompts, documents ou sorties de modèle, via l'interface ou l'API.",
  "Detect and decide": "Détectez et décidez",
  "Rules and small models find PII, injections and secrets.":
    "Règles et petits modèles repèrent données personnelles, injections et secrets.",
  "Act and record": "Agissez et tracez",
  "Anonymize or block, and write the decision to the audit log.":
    "Anonymisez ou bloquez, et inscrivez la décision au journal d'audit.",
  "Detect personal data spans in text.": "Détecte les segments de données personnelles dans un texte.",
};

export const FR_WORKFLOWS_OVERVIEW: Record<string, string> = {
  ...FR_OVERVIEW_SHARED,
  "Chain parsing, extraction, security and model steps into pipelines that run on demand or on a schedule.":
    "Enchaînez analyse, extraction, sécurité et appels de modèles dans des pipelines lancés à la demande ou planifiés.",
  "Build a workflow": "Créer un workflow",
  "View runs": "Voir les exécutions",
  "Define ordered steps; each step can use the output of the steps before it.":
    "Définissez des étapes ordonnées ; chaque étape peut utiliser la sortie des précédentes.",
  "Trigger a workflow on a cron schedule, with its input fixed in advance.":
    "Déclenchez un workflow selon une planification cron, avec une entrée fixée à l'avance.",
  "Follow each run step by step, with inputs, outputs, timings and errors.":
    "Suivez chaque exécution étape par étape : entrées, sorties, durées et erreurs.",
  "Define the steps": "Définissez les étapes",
  "Pick step types and set their parameters in the builder.":
    "Choisissez les types d'étapes et réglez leurs paramètres dans l'éditeur.",
  "Trigger a run": "Lancez une exécution",
  "From the UI, an API call or a schedule.": "Depuis l'interface, un appel API ou une planification.",
  "Inspect the result": "Examinez le résultat",
  "Every run keeps its per-step output and errors.": "Chaque exécution conserve la sortie et les erreurs de chaque étape.",
  "Invoice intake": "Réception de factures",
  "Index a document": "Indexer un document",
  "Start a run of a saved workflow.": "Lance une exécution d'un workflow enregistré.",
};
