export const FR_WORKFLOW_BUILDER: Record<string, string> = {
  // Page + list
  "Compose document, security and model steps into a reusable workflow.":
    "Assemblez des étapes document, sécurité et modèle en un workflow réutilisable.",
  "New workflow": "Nouveau workflow",
  "The step catalog could not be loaded; the editor is unavailable.":
    "Le catalogue d'étapes n'a pas pu être chargé ; l'éditeur est indisponible.",
  Steps: "Étapes",
  Enabled: "Activé",
  Disabled: "Désactivé",
  workflows: "workflows",
  "No workflows yet": "Aucun workflow pour l'instant",
  "Start from a template below or create one from scratch.":
    "Partez d'un modèle ci-dessous ou créez-en un de zéro.",
  "Start from a template": "Partir d'un modèle",
  "Invoice intake": "Réception de factures",
  "Parse an invoice, extract its fields, then mask personal data.":
    "Analyse une facture, extrait ses champs, puis masque les données personnelles.",
  "Index a document": "Indexer un document",
  "Parse a document, split it into chunks and embed them for search.":
    "Analyse un document, le découpe en segments et les vectorise pour la recherche.",

  // Editor
  "Steps run in order; each step can read the output of any step before it.":
    "Les étapes s'exécutent dans l'ordre ; chacune peut lire la sortie de toute étape précédente.",
  Form: "Formulaire",
  "Workflow JSON": "JSON du workflow",
  "Lowercase letters, digits and dashes.": "Minuscules, chiffres et tirets.",
  "Disabled workflows keep their definition but are not scheduled.":
    "Un workflow désactivé garde sa définition mais n'est plus planifié.",
  "No steps yet": "Aucune étape",
  "Add a step from the catalog below to start the pipeline.":
    "Ajoutez une étape depuis le catalogue ci-dessous pour démarrer le pipeline.",
  "Add a step": "Ajouter une étape",
  "Add step": "Ajouter",
  "Fix these before saving:": "Corrigez ces points avant d'enregistrer :",
  "Save the workflow before running it.": "Enregistrez le workflow avant de l'exécuter.",
  "Invalid JSON": "JSON invalide",
  "Step {n} needs a string id, a string kind and an object of params.":
    "L'étape {n} doit avoir un id texte, un kind texte et un objet params.",
  "Workflow is valid.": "Le workflow est valide.",
  "Saved version {version}.": "Version {version} enregistrée.",
  "Run {id} queued.": "Exécution {id} en file d'attente.",
  "Run queued.": "Exécution en file d'attente.",
  "The workflow executor is not available yet on this server.":
    "L'exécuteur de workflows n'est pas encore disponible sur ce serveur.",
  "Delete workflow {name}?": "Supprimer le workflow {name} ?",
  "Step id": "Identifiant de l'étape",
  "Move up": "Monter",
  "Move down": "Descendre",
  "Remove step": "Retirer l'étape",
  "Insert this step's output": "Insérer la sortie de cette étape",
  "comma, separated": "séparés, par des virgules",

  // Step catalog (served by GET /v1/workflows/steps)
  "Parse document": "Analyser le document",
  "Turn a PDF or image into text, markdown and layout.":
    "Transforme un PDF ou une image en texte, markdown et mise en page.",
  "auto uses embedded text and falls back to OCR per page.":
    "auto utilise le texte intégré et bascule sur l'OCR page par page.",
  "Document to parse, e.g. {{input.document}}.": "Document à analyser, ex. {{input.document}}.",
  "Chunk text": "Découper le texte",
  "Split parsed text into retrieval-ready chunks.":
    "Découpe le texte analysé en segments prêts pour la recherche.",
  "How chunk boundaries are chosen.": "Comment les limites des segments sont choisies.",
  "Target chunk size in tokens.": "Taille cible d'un segment, en tokens.",
  "Tokens shared between neighbouring chunks.": "Tokens partagés entre segments voisins.",
  "What this step reads, e.g. {{steps.parse.output}}.":
    "Ce que lit cette étape, ex. {{steps.parse.output}}.",
  "Turn chunks into vectors with an embedding deployment.":
    "Transforme les segments en vecteurs avec un déploiement d'embedding.",
  "Embedding deployment name.": "Nom du déploiement d'embedding.",
  "Extract fields": "Extraire des champs",
  "Fill a schema from the document with a structured extractor.":
    "Remplit un schéma à partir du document avec un extracteur structuré.",
  "Schema name, e.g. invoice.": "Nom du schéma, ex. invoice.",
  "Extraction model profile or deployment.": "Profil ou déploiement du modèle d'extraction.",
  "Detect PII": "Détecter les données personnelles",
  "Find personal data spans in text.": "Repère les données personnelles dans le texte.",
  "Entity types to look for. Empty means every supported type.":
    "Types d'entités à rechercher. Vide = tous les types pris en charge.",
  "Mask personal data before it goes further.":
    "Masque les données personnelles avant qu'elles n'aillent plus loin.",
  "How detected values are replaced.": "Comment les valeurs détectées sont remplacées.",
  "Keep a mapping so the output can be de-anonymized later.":
    "Conserve une table de correspondance pour pouvoir désanonymiser plus tard.",
  "Check text for prompt injection and unsafe content; fails the run on a block.":
    "Vérifie l'injection de prompt et le contenu dangereux ; un blocage fait échouer l'exécution.",
  "Checks to run.": "Contrôles à exécuter.",
  "Chat completion": "Complétion de chat",
  "Send a prompt to a chat deployment.": "Envoie un prompt à un déploiement de chat.",
  "Chat deployment name.": "Nom du déploiement de chat.",
  "Prompt template; may reference earlier steps.":
    "Modèle de prompt ; peut référencer les étapes précédentes.",
  "Run agent": "Lancer un agent",
  "Call a registered agent.": "Appelle un agent enregistré.",
  "Agent name from the Agents registry.": "Nom de l'agent dans le registre des agents.",
  "Message sent to the agent; may reference earlier steps.":
    "Message envoyé à l'agent ; peut référencer les étapes précédentes.",
  "HTTP request": "Requête HTTP",
  "Call an outbound webhook with the results so far.":
    "Appelle un webhook sortant avec les résultats obtenus.",
  "Destination URL.": "URL de destination.",
  "HTTP method.": "Méthode HTTP.",
  "Request body template (JSON).": "Modèle du corps de la requête (JSON).",
};
