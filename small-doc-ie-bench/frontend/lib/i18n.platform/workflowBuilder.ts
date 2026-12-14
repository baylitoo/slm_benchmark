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
  "Start from a template": "Partir d'un modèle",
  "Invoice intake": "Réception de factures",
  "Parse an invoice, extract its fields, then mask personal data.":
    "Analyse une facture, extrait ses champs, puis masque les données personnelles.",
  "Index a document": "Indexer un document",
  "Parse a document, split it into chunks and embed them for search.":
    "Analyse un document, le découpe en segments et les vectorise pour la recherche.",

  // List
  "Create one on the canvas, or start from a template.":
    "Créez-en un sur le canevas, ou partez d'un modèle.",
  "Latest run": "Dernière exécution",
  "Delete this workflow?": "Supprimer ce workflow ?",
  "Its schedules and triggers will have nothing to start. Past runs are kept.":
    "Ses planifications et déclencheurs n'auront plus rien à lancer. Les exécutions passées sont conservées.",

  Duplicate: "Dupliquer",
  Description: "Description",
  "Disabled workflows keep their definition but are not scheduled.":
    "Un workflow désactivé garde sa définition mais n'est plus planifié.",
  manual: "manuel",
  schedule: "planification",
  api: "API",

  // Canvas header
  "Back to workflows": "Retour aux workflows",
  "Workflow name": "Nom du workflow",
  "Workflow description": "Description du workflow",
  "Add a description": "Ajouter une description",
  "A saved workflow keeps its name.": "Un workflow enregistré garde son nom.",
  Draft: "Brouillon",
  "v{version}": "v{version}",
  "Unsaved changes": "Modifications non enregistrées",
  Valid: "Valide",
  "{count} problems": "{count} problèmes",
  "{count} warnings": "{count} avertissements",
  "Makes external writes": "Écrit hors de la plateforme",
  "Use a template": "Utiliser un modèle",
  Import: "Importer",
  Export: "Exporter",
  "Import a workflow JSON file": "Importer un fichier JSON de workflow",
  "Imported {name}. Review it, then save.": "{name} importé. Vérifiez-le, puis enregistrez.",
  Test: "Tester",
  "Run starts the saved version: save first, or use Test.":
    "Exécuter lance la version enregistrée : enregistrez d'abord, ou utilisez Tester.",
  "Saved version {version}.": "Version {version} enregistrée.",
  "Fix the problems listed below before saving.":
    "Corrigez les problèmes listés ci-dessous avant d'enregistrer.",
  "Fix the problems listed below before testing.":
    "Corrigez les problèmes listés ci-dessous avant de tester.",
  "Unsaved changes from {when} were kept on this device.":
    "Des modifications non enregistrées du {when} ont été conservées sur cet appareil.",
  "They were made on another version of this workflow.":
    "Elles portaient sur une autre version de ce workflow.",
  Restore: "Restaurer",
  Discard: "Abandonner",
  "“{name}” is already used or is not a valid step name.":
    "« {name} » est déjà utilisé ou n'est pas un nom d'étape valide.",

  // Triggers popover
  Triggers: "Déclencheurs",
  "Nothing starts this workflow automatically yet. It runs when you start it, or through the API.":
    "Rien ne lance encore ce workflow automatiquement. Il s'exécute quand vous le lancez, ou via l'API.",
  "Manage schedules": "Gérer les planifications",
  "Manage triggers": "Gérer les déclencheurs",

  // Templates dialog
  "The template replaces the steps on the canvas. Undo brings them back.":
    "Le modèle remplace les étapes du canevas. Annuler les rétablit.",
  "Use template": "Utiliser ce modèle",

  // Palette and quick add
  "Search steps": "Rechercher une étape",
  "No step matches.": "Aucune étape ne correspond.",
  "Add step: {label}": "Ajouter l'étape : {label}",
  "Add a step": "Ajouter une étape",
  Trigger: "Déclencheur",
  Documents: "Documents",
  Security: "Sécurité",
  Models: "Modèles",
  Logic: "Logique",
  Output: "Sortie",
  "Workflow input": "Entrée du workflow",
  "Declare the fields a run receives.": "Déclarez les champs que reçoit une exécution.",
  "Sticky note": "Note",
  "Branch: add a Condition and link each of its branches. Parallel: add two steps after the same step. Merge: link several steps into one.":
    "Branche : ajoutez une Condition et reliez chacune de ses branches. Parallèle : ajoutez deux étapes après la même étape. Fusion : reliez plusieurs étapes à une seule.",

  // Canvas
  "Workflow canvas": "Canevas du workflow",
  Minimap: "Mini-carte",
  Start: "Départ",
  "No input declared": "Aucune entrée déclarée",
  "Add a step after {step}": "Ajouter une étape après {step}",
  "Insert a step between {source} and {target}": "Insérer une étape entre {source} et {target}",
  "Insert a step here": "Insérer une étape ici",
  "Edit the condition": "Modifier la condition",
  if: "si",
  Undo: "Annuler",
  Redo: "Rétablir",
  "Tidy up": "Ranger",
  "Auto layout": "Disposition auto",
  "Add a sticky note": "Ajouter une note",
  "Zoom in": "Zoom avant",
  "Zoom out": "Zoom arrière",
  "Fit to view": "Ajuster à la vue",
  "Click + on Start, or drag a step from the left, to add the first step.":
    "Cliquez sur + sur Départ, ou glissez une étape depuis la gauche, pour ajouter la première étape.",
  Note: "Note",
  "Delete note": "Supprimer la note",
  "Write a note…": "Écrire une note…",
  "Step name": "Nom de l'étape",
  "Double-click to rename": "Double-cliquez pour renommer",
  "Not configured yet": "Pas encore configurée",
  "Writes outside the platform": "Écrit hors de la plateforme",
  "Workflow graph: {steps}": "Graphe du workflow : {steps}",

  // Inspector
  Inspector: "Inspecteur",
  "Resize the inspector": "Redimensionner l'inspecteur",
  Workflow: "Workflow",
  Settings: "Réglages",
  "Duplicate step": "Dupliquer l'étape",
  "Delete step": "Supprimer l'étape",
  "{count} items selected": "{count} éléments sélectionnés",
  "Select a step to edit it. Use the + on a step to add the next one, drag a step from the left, or drop one on a link to insert it.":
    "Sélectionnez une étape pour la modifier. Utilisez le + d'une étape pour ajouter la suivante, glissez une étape depuis la gauche, ou déposez-en une sur un lien pour l'insérer.",
  "Runs after": "S'exécute après",
  "This is the only step: it runs first.": "C'est la seule étape : elle s'exécute en premier.",
  "Nothing selected: this step runs first, right after Start.":
    "Rien de sélectionné : cette étape s'exécute en premier, juste après Départ.",
  "Merge: this step waits for all of the selected steps.":
    "Fusion : cette étape attend toutes les étapes sélectionnées.",
  "Would create a loop: it already waits for this step.":
    "Créerait une boucle : elle attend déjà cette étape.",
  "Only if…": "Seulement si…",
  "Leave empty to always run. The step is skipped unless this is true, e.g. {{steps.check.output.verdict}} == allow.":
    "Laissez vide pour toujours exécuter. L'étape est ignorée sauf si ceci est vrai, ex. {{steps.check.output.verdict}} == allow.",
  "Insert variable": "Insérer une variable",
  "Search variables": "Rechercher une variable",
  "Nothing to insert yet: declare an input on Start or add a step before this one.":
    "Rien à insérer pour l'instant : déclarez une entrée sur Départ ou ajoutez une étape avant celle-ci.",
  "The whole output of this step.": "Toute la sortie de cette étape.",
  "“{ref}” is this step: a step cannot read its own output.":
    "« {ref} » est cette étape : une étape ne peut pas lire sa propre sortie.",
  "“{ref}” is not a step of this workflow.": "« {ref} » n'est pas une étape de ce workflow.",
  "“{ref}” does not run before this step. Add it under “Runs after” to read it.":
    "« {ref} » ne s'exécute pas avant cette étape. Ajoutez-la sous « S'exécute après » pour la lire.",
  "one, two, three": "un, deux, trois",
  "These fields are what a run receives. Steps read them as {{input.name}}; they also build the form shown when you run the workflow.":
    "Ces champs sont ce que reçoit une exécution. Les étapes les lisent avec {{input.name}} ; ils construisent aussi le formulaire affiché au lancement du workflow.",
  "Input name": "Nom de l'entrée",
  "Input type": "Type de l'entrée",
  "Input description": "Description de l'entrée",
  "Description (shown in the run form)": "Description (affichée dans le formulaire de lancement)",
  Required: "Obligatoire",
  "Remove input": "Retirer l'entrée",
  "Add input": "Ajouter une entrée",

  // Problems
  Problems: "Problèmes",
  "No problems: this workflow can be saved and run.":
    "Aucun problème : ce workflow peut être enregistré et exécuté.",
  "Give the workflow a name.": "Donnez un nom au workflow.",
  "The workflow name takes lowercase letters, digits and dashes, starting with a letter.":
    "Le nom du workflow accepte des minuscules, des chiffres et des tirets, et commence par une lettre.",
  "“{name}” is a reserved name.": "« {name} » est un nom réservé.",
  "Add at least one step.": "Ajoutez au moins une étape.",
  "Input field “{name}” needs a name made of letters, digits and underscores.":
    "Le champ d'entrée « {name} » doit avoir un nom fait de lettres, de chiffres et de tirets bas.",
  "Input field “{name}” is declared twice.": "Le champ d'entrée « {name} » est déclaré deux fois.",
  "Two steps are named “{step}”.": "Deux étapes s'appellent « {step} ».",
  "“{step}” is not a valid step name (lowercase letters, digits and underscores, starting with a letter).":
    "« {step} » n'est pas un nom d'étape valide (minuscules, chiffres et tirets bas, en commençant par une lettre).",
  "“{step}” uses a step type this server does not know ({kind}).":
    "« {step} » utilise un type d'étape que ce serveur ne connaît pas ({kind}).",
  "“{step}” needs a value for “{param}”.": "« {step} » a besoin d'une valeur pour « {param} ».",
  "“{step}” runs after “{need}”, which does not exist.":
    "« {step} » s'exécute après « {need} », qui n'existe pas.",
  "“{step}” is part of a loop: it waits for a step that waits for it.":
    "« {step} » fait partie d'une boucle : elle attend une étape qui l'attend.",
  "“{step}” can never run: something it waits for never finishes.":
    "« {step} » ne peut jamais s'exécuter : ce qu'elle attend ne se termine jamais.",
  "“{step}” references its own output.": "« {step} » référence sa propre sortie.",
  "“{step}” references “{ref}”, which does not exist.":
    "« {step} » référence « {ref} », qui n'existe pas.",
  "“{step}” references “{ref}”, which does not run before it.":
    "« {step} » référence « {ref} », qui ne s'exécute pas avant elle.",
  "“{step}” reads the input “{name}”, which is not declared on Start.":
    "« {step} » lit l'entrée « {name} », qui n'est pas déclarée sur Départ.",
  "The condition of “{step}” has a malformed {{...}} reference.":
    "La condition de « {step} » contient une référence {{...}} mal formée.",
  "The condition of “{step}” must reference a value, such as a step output.":
    "La condition de « {step} » doit référencer une valeur, par exemple la sortie d'une étape.",
  "{path}: {message}": "{path} : {message}",

  // Bottom panel
  Details: "Détails",
  History: "Historique",
  Text: "Texte",
  "Expand panel": "Déplier le panneau",
  "Collapse panel": "Replier le panneau",
  "Workflow JSON": "JSON du workflow",
  "Apply to canvas": "Appliquer au canevas",
  "Discard edits": "Abandonner les modifications",
  "The exact definition that is saved. Edit it, or paste one, then apply.":
    "La définition exacte qui est enregistrée. Modifiez-la, ou collez-en une, puis appliquez.",
  "This is not valid JSON.": "Ce n'est pas du JSON valide.",
  "A workflow needs a “steps” list.": "Un workflow a besoin d'une liste « steps ».",
  "Every step needs a string id and a string kind.":
    "Chaque étape doit avoir un id texte et un kind texte.",

  // Runs
  "Test this workflow": "Tester ce workflow",
  "Run this workflow": "Exécuter ce workflow",
  "Runs the workflow as it is on the canvas, saved or not.":
    "Exécute le workflow tel qu'il est sur le canevas, enregistré ou non.",
  "Runs the saved version.": "Exécute la version enregistrée.",
  "Start test": "Lancer le test",
  "Start run": "Lancer l'exécution",
  "Dry run: {steps} will not be executed, because they write outside the platform.":
    "Essai à blanc : {steps} ne seront pas exécutées, car elles écrivent hors de la plateforme.",
  "Skipped as a result: {steps}.": "Ignorées en conséquence : {steps}.",
  "Input (JSON)": "Entrée (JSON)",
  "No input is declared on Start. Send a raw JSON object if the steps expect one.":
    "Aucune entrée n'est déclarée sur Départ. Envoyez un objet JSON brut si les étapes en attendent un.",
  "The input must be a JSON object.": "L'entrée doit être un objet JSON.",
  "“{name}” is not valid JSON.": "« {name} » n'est pas du JSON valide.",
  "“{name}” is required.": "« {name} » est obligatoire.",
  "“{name}” could not be read.": "« {name} » n'a pas pu être lu.",
  "“{name}” is too large: a run takes files up to {limit} MB.":
    "« {name} » est trop volumineux : une exécution accepte des fichiers jusqu'à {limit} Mo.",
  "Nothing to test: every step writes outside the platform.":
    "Rien à tester : toutes les étapes écrivent hors de la plateforme.",
  "The workflow executor is not available yet on this server.":
    "L'exécuteur de workflows n'est pas encore disponible sur ce serveur.",
  "No run yet. Test runs the workflow as it is on the canvas; Run starts the saved version.":
    "Aucune exécution pour l'instant. Tester exécute le workflow tel qu'il est sur le canevas ; Exécuter lance la version enregistrée.",
  "Total: {duration}": "Total : {duration}",
  "Dry run: external writes simulated": "Essai à blanc : écritures externes simulées",
  "Runs of this workflow": "Exécutions de ce workflow",
  "Show this run on the canvas": "Afficher cette exécution sur le canevas",
  "This workflow has not run yet.": "Ce workflow n'a pas encore été exécuté.",
  Queued: "En file d'attente",
  Running: "En cours",
  Succeeded: "Réussie",
  Cancelled: "Annulée",
  Skipped: "Ignorée",
  Simulated: "Simulée",
  "Skipped.": "Ignorée.",
  "Skipped: its condition was not met.": "Ignorée : sa condition n'était pas remplie.",
  "Skipped: an earlier step failed.": "Ignorée : une étape précédente a échoué.",
  "Skipped: the run was cancelled.": "Ignorée : l'exécution a été annulée.",
  "Skipped: not part of this run.": "Ignorée : ne fait pas partie de cette exécution.",
  "Skipped: it waits for a simulated step.": "Ignorée : elle attend une étape simulée.",
  "Simulated: this step writes outside the platform, so the test did not run it.":
    "Simulée : cette étape écrit hors de la plateforme, le test ne l'a donc pas exécutée.",
  "Test this step": "Tester cette étape",
  "Runs this step alone, reading the outputs of the run shown on the canvas.":
    "Exécute cette étape seule, en lisant les sorties de l'exécution affichée sur le canevas.",
  "This step is not part of the run shown on the canvas.":
    "Cette étape ne fait pas partie de l'exécution affichée sur le canevas.",
  "No run yet. Use Test or Run to see this step's output here.":
    "Aucune exécution pour l'instant. Utilisez Tester ou Exécuter pour voir ici la sortie de cette étape.",
  "This step writes outside the platform: testing it alone would really send it. Use Run instead.":
    "Cette étape écrit hors de la plateforme : la tester seule l'enverrait réellement. Utilisez plutôt Exécuter.",
  "Test or run the workflow first: this step reads {refs}, which has no recorded output.":
    "Testez ou exécutez d'abord le workflow : cette étape lit {refs}, qui n'a pas de sortie enregistrée.",
  Error: "Erreur",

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

  // Step outputs (the variable picker)
  "Plain text of the whole document.": "Texte brut de tout le document.",
  "The document as markdown.": "Le document en markdown.",
  "One entry per page.": "Une entrée par page.",
  "Number of pages.": "Nombre de pages.",
  "The chunks, in reading order.": "Les segments, dans l'ordre de lecture.",
  "Number of chunks.": "Nombre de segments.",
  "Size statistics.": "Statistiques de taille.",
  "One vector per input.": "Un vecteur par entrée.",
  "Number of vectors.": "Nombre de vecteurs.",
  "Vector size.": "Taille des vecteurs.",
  "Deployment that produced the vectors.": "Déploiement qui a produit les vecteurs.",
  "The extracted fields.": "Les champs extraits.",
  "Schema that was filled.": "Schéma qui a été rempli.",
  "Schema validation result.": "Résultat de la validation du schéma.",
  "Detected personal data spans.": "Données personnelles détectées.",
  "Number of spans per entity type.": "Nombre d'occurrences par type d'entité.",
  "The anonymized text.": "Le texte anonymisé.",
  "What was replaced.": "Ce qui a été remplacé.",
  "Token to de-anonymize later (reversible only).":
    "Jeton pour désanonymiser plus tard (mode réversible uniquement).",
  "allow, or flag; a block fails the step.": "allow ou flag ; un blocage fait échouer l'étape.",
  "The result of each check.": "Le résultat de chaque contrôle.",
  "The model's answer.": "La réponse du modèle.",
  "Token usage.": "Consommation de tokens.",
  "The agent's answer.": "La réponse de l'agent.",
  "HTTP status of the response.": "Statut HTTP de la réponse.",
  "Response body (JSON when it parses, else text).":
    "Corps de la réponse (JSON s'il est lisible, sinon texte).",

  // Canvas v2: trigger node, condition branches, delay
  Canvas: "Canevas",
  Zoom: "Zoom",
  "{kind} +{count}": "{kind} +{count}",
  "Add a step on branch {branch} of {step}": "Ajouter une étape sur la branche {branch} de {step}",
  Condition: "Condition",
  Delay: "Délai",
  Deliver: "Livrer",
  "Send the run down the first branch whose expression holds.":
    "Oriente l'exécution vers la première branche dont l'expression est vraie.",
  "Wait before the steps that follow.": "Attend avant les étapes suivantes.",
  "Send results through a saved connector: webhook, S3 bucket or email.":
    "Envoie les résultats via un connecteur enregistré : webhook, bucket S3 ou e-mail.",
  "Tried in order; the first expression that holds wins.":
    "Évaluées dans l'ordre ; la première expression vraie l'emporte.",
  "Name of the branch taken when no expression holds.":
    "Nom de la branche prise quand aucune expression n'est vraie.",
  "How long to wait: 30s, 15m, 2h or 3d.": "Durée de l'attente : 30s, 15m, 2h ou 3d.",
  "Name of the branch that was taken.": "Nom de la branche prise.",
  "The wait, as written.": "L'attente, telle qu'écrite.",
  "The wait in seconds.": "L'attente en secondes.",
  Branches: "Branches",
  "Branch name": "Nom de la branche",
  "Remove branch": "Supprimer la branche",
  "Add branch": "Ajouter une branche",
  "Branch of {step}": "Branche de {step}",
  "The step runs only when the condition takes this branch.":
    "L'étape ne s'exécute que si la condition prend cette branche.",
  "Any branch": "Toutes les branches",
  "{branch} (removed)": "{branch} (supprimée)",
  "Shown on the trigger node.": "Affiché sur le nœud déclencheur.",
  "Input example": "Exemple de valeur",
  "Example value (shown on the trigger node)": "Valeur d'exemple (affichée sur le nœud déclencheur)",
  "Waits {duration}.": "Attend {duration}.",
  "“{step}” needs at least one branch.": "« {step} » a besoin d'au moins une branche.",
  "The default branch of “{step}” needs a name made of letters, digits, spaces, dashes and underscores.":
    "La branche par défaut de « {step} » doit avoir un nom fait de lettres, chiffres, espaces, tirets et underscores.",
  "A branch of “{step}” needs a name made of letters, digits, spaces, dashes and underscores.":
    "Une branche de « {step} » doit avoir un nom fait de lettres, chiffres, espaces, tirets et underscores.",
  "“{step}” has two branches named “{branch}”.": "« {step} » a deux branches nommées « {branch} ».",
  "Branch “{branch}” of “{step}” needs an expression.":
    "La branche « {branch} » de « {step} » a besoin d'une expression.",
  "The expression of branch “{branch}” of “{step}” must reference a value, such as {{input.plan}} == pro.":
    "L'expression de la branche « {branch} » de « {step} » doit référencer une valeur, par exemple {{input.plan}} == pro.",
  "“{step}” is on branch “{branch}” of “{condition}”, which no longer exists.":
    "« {step} » est sur la branche « {branch} » de « {condition} », qui n'existe plus.",
  "“{step}” needs a duration such as 30s, 15m, 2h or 3d.":
    "« {step} » a besoin d'une durée comme 30s, 15m, 2h ou 3d.",
  "Skipped: its branch was not taken.": "Ignorée : sa branche n'a pas été prise.",
  "Previewing a proposal": "Aperçu d'une proposition",
  "The canvas shows the proposed workflow. Nothing is changed until you apply it.":
    "Le canevas montre le workflow proposé. Rien n'est modifié tant que vous ne l'appliquez pas.",
  Apply: "Appliquer",
  Assistant: "Assistant",
  "Default branch": "Branche par défaut",
  "Simulated: the test did not wait.": "Simulée : le test n'a pas attendu.",
};
