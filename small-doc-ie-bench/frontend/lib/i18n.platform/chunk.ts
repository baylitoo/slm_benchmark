export const FR_CHUNK: Record<string, string> = {
  Chunk: "Découpage",
  "Split parsed documents into retrieval-ready chunks.":
    "Découpez les documents analysés en segments prêts pour la recherche.",
  "Load sample": "Charger un exemple",
  Input: "Entrée",
  Markdown: "Markdown",
  "Plain text": "Texte brut",
  "Document text": "Texte du document",
  "Paste text or markdown, or load the sample.":
    "Collez du texte ou du markdown, ou chargez l'exemple.",
  characters: "caractères",
  Strategy: "Stratégie",
  "Chunk document": "Découper le document",
  "No chunks yet": "Aucun segment pour l'instant",
  "Paste a document, pick a strategy and run it to see where the boundaries fall.":
    "Collez un document, choisissez une stratégie et lancez-la pour voir où tombent les coupures.",
  "Semantic chunking needs an embedding deployment. Deploy an embedding model first.":
    "Le découpage sémantique nécessite un déploiement d'embeddings. Déployez d'abord un modèle d'embeddings.",
  "No embedding deployment": "Aucun déploiement d'embeddings",
  Chunks: "Segments",
  "Average size": "Taille moyenne",
  median: "médiane",
  chars: "caractères",
  tokens: "jetons",
  "Min / max": "Min / max",
  "Est. tokens": "Jetons estimés",
  "Size distribution": "Répartition des tailles",
  "Chunks per size range, in characters.": "Segments par plage de taille, en caractères.",
  "No chunks": "Aucun segment",
  "The input had no text to chunk.": "L'entrée ne contenait aucun texte à découper.",
  Page: "Page",
  // Strategy labels and descriptions served by GET /v1/documents/chunk/strategies
  "Fixed size": "Taille fixe",
  "Sentence packing": "Regroupement de phrases",
  "Markdown headings": "Titres markdown",
  Hierarchical: "Hiérarchique",
  Semantic: "Sémantique",
  "Windows of a fixed size with overlap. Predictable sizes; ignores structure.":
    "Fenêtres de taille fixe avec chevauchement. Tailles prévisibles ; ignore la structure.",
  "Whole sentences packed up to a target size. Never cuts mid-sentence.":
    "Phrases entières regroupées jusqu'à une taille cible. Ne coupe jamais une phrase.",
  "One chunk per heading, with its heading path as metadata.":
    "Un segment par titre, avec son chemin de titres en métadonnée.",
  "Keeps a heading's whole subtree together when it fits; opens it otherwise.":
    "Garde la sous-arborescence d'un titre entière si elle tient ; l'ouvre sinon.",
  "Splits where the topic shifts, measured by sentence embeddings from a deployed embedding model.":
    "Coupe là où le sujet change, mesuré par les embeddings de phrases d'un modèle déployé.",
  Unit: "Unité",
  Size: "Taille",
  Overlap: "Chevauchement",
  "Max size": "Taille max",
  "Target size": "Taille cible",
  "Overlap sentences": "Phrases en chevauchement",
  Model: "Modèle",
  "Breakpoint percentile": "Percentile de coupure",
  "Unit of every size parameter (tokens are ~4 chars).":
    "Unité de chaque paramètre de taille (un jeton ≈ 4 caractères).",
  "Window size.": "Taille de la fenêtre.",
  "Shared with the previous window.": "Partagé avec la fenêtre précédente.",
  "Largest section subtree kept whole.": "Plus grande sous-arborescence gardée entière.",
  "Overlap of the fixed-window fallback.": "Chevauchement des fenêtres fixes de repli.",
  "Pack sentences up to this size.": "Regroupe les phrases jusqu'à cette taille.",
  "Sentences repeated across chunks.": "Phrases répétées d'un segment au suivant.",
  "Sections above this are sentence-packed.":
    "Les sections plus longues sont regroupées par phrases.",
  "Embedding deployment that embeds each sentence.":
    "Déploiement d'embeddings qui encode chaque phrase.",
  "Split where adjacent-sentence distance exceeds this percentile.":
    "Coupe là où la distance entre phrases voisines dépasse ce percentile.",
  "Hard cap per chunk.": "Plafond strict par segment.",
};
