export const FR_GATEWAY: Record<string, string> = {
  "Privacy gateway": "Passerelle de confidentialité",
  "Send prompts to any frontier model with personal data masked and restored.":
    "Envoyez vos prompts à n'importe quel modèle frontière, données personnelles masquées puis restaurées.",
  "Add upstream": "Ajouter un fournisseur",
  "Edit upstream": "Modifier le fournisseur",
  "Delete upstream": "Supprimer le fournisseur",
  "Delete upstream {name}?": "Supprimer le fournisseur {name} ?",
  "A frontier provider the gateway forwards masked requests to.":
    "Un fournisseur frontière auquel la passerelle transmet les requêtes masquées.",
  "Save upstream": "Enregistrer",
  Upstreams: "Fournisseurs",
  Upstream: "Fournisseur",
  "Frontier providers this workspace may reach through the gateway.":
    "Fournisseurs frontière accessibles depuis cet espace via la passerelle.",
  "No upstreams yet": "Aucun fournisseur",
  "Add a provider to start sending masked requests to it.":
    "Ajoutez un fournisseur pour commencer à lui envoyer des requêtes masquées.",
  Provider: "Fournisseur",
  "Base URL": "URL de base",
  "Required for an OpenAI-compatible provider.": "Obligatoire pour un fournisseur compatible OpenAI.",
  "Leave empty to keep the stored key. Keys are encrypted and never shown again.":
    "Laissez vide pour conserver la clé enregistrée. Les clés sont chiffrées et jamais réaffichées.",
  "Encrypted at rest and never shown again.": "Chiffrée au repos et jamais réaffichée.",
  "Default model": "Modèle par défaut",
  "Drop sampling parameters the model rejects":
    "Retirer les paramètres d'échantillonnage refusés par le modèle",
  "temperature / top_p / top_k on models that refuse them; reported in the response.":
    "temperature / top_p / top_k sur les modèles qui les refusent ; signalé dans la réponse.",
  "Allowed models": "Modèles autorisés",
  "Comma separated, * wildcards. Empty = any.":
    "Séparés par des virgules, jokers * acceptés. Vide = tous.",
  "Any model": "Tous les modèles",
  "Key stored": "Clé enregistrée",
  "No key": "Aucune clé",
  "Guardrails are not available on this server.": "Les garde-fous ne sont pas disponibles sur ce serveur.",
  "API_KEY_ENCRYPTION_KEY is not set: provider keys cannot be stored until it is configured.":
    "API_KEY_ENCRYPTION_KEY n'est pas définie : impossible d'enregistrer des clés de fournisseur tant qu'elle n'est pas configurée.",
  "See exactly what leaves your perimeter and what comes back.":
    "Voyez exactement ce qui sort de votre périmètre et ce qui revient.",
  "Block prompt injection": "Bloquer les injections de prompt",
  "Preview masked request": "Prévisualiser la requête masquée",
  "Send through gateway": "Envoyer via la passerelle",
  "Sent to provider": "Envoyé au fournisseur",
  "Returned to you": "Ce que vous recevez",
  "Preview only: nothing was sent to the provider.":
    "Aperçu uniquement : rien n'a été envoyé au fournisseur.",
  "No personal data found": "Aucune donnée personnelle détectée",
  "Use it from your code": "Utilisez-la depuis votre code",
  "Any OpenAI SDK works: point base_url at the gateway.":
    "Tout SDK OpenAI fonctionne : pointez base_url vers la passerelle.",
  "Copy snippet": "Copier l'extrait",
  Gateway: "Passerelle",
  Latency: "Latence",
  "Added latency by context length": "Latence ajoutée selon la taille du contexte",
  "Time the gateway's guardrails, detection and masking, and restore add to a request on this server, measured on synthetic conversations without calling any provider. Tokens are estimated as characters / 4.":
    "Temps que les garde-fous, la détection et le masquage, puis la restauration de la passerelle ajoutent à une requête sur ce serveur, mesuré sur des conversations synthétiques sans appeler aucun fournisseur. Les tokens sont estimés à caractères / 4.",
  "policy and routing": "politique et routage",
  "On a live request, upstream is only the time spent waiting on the provider, downstream is the time a streaming client takes to read, and the gateway overhead is everything else (total - upstream - downstream).":
    "Sur une requête réelle, upstream est uniquement le temps d'attente du fournisseur, downstream le temps que met un client en streaming à lire, et le surcoût de la passerelle tout le reste (total - upstream - downstream).",
  "The chart shows the first {n} configurations; the table lists all of them.":
    "Le graphique montre les {n} premières configurations ; le tableau les liste toutes.",
  "The last benchmark run failed ({error}).": "Le dernier benchmark a échoué ({error}).",
  "No benchmark run on this server yet": "Aucun benchmark exécuté sur ce serveur pour l'instant",
  "Run the benchmark to measure what masking adds on this deployment.":
    "Lancez le benchmark pour mesurer ce que le masquage ajoute sur ce déploiement.",
  "Run benchmark": "Lancer le benchmark",
  "Running {done} of {total}": "En cours : {done} sur {total}",
  "Last run:": "Dernière exécution :",
  "stopped at the time budget": "arrêté au budget de temps",
  cancelled: "annulé",
  "Context length": "Taille du contexte",
  "Context length (tokens, log scale)": "Taille du contexte (tokens, échelle logarithmique)",
  "Added latency (p50) by context length, one line per configuration":
    "Latence ajoutée (p50) selon la taille du contexte, une ligne par configuration",
  tokens: "tokens",
  "Not measured": "Non mesuré",
  "time budget reached": "budget de temps atteint",
  "{n} values masked": "{n} valeurs masquées",
  "Per 1k tokens (fit)": "Par millier de tokens (ajustement)",
  "Rules only": "Règles seules",
  "Rules + {model}": "Règles + {model}",
  guardrails: "garde-fous",
  "classifier {model}": "classifieur {model}",
  masking: "masquage",
  restore: "restauration",
  "Estimate for your model": "Estimation pour votre modèle",
  "The added latency depends on the context length and the analyzers, not on the provider's speed.":
    "La latence ajoutée dépend de la taille du contexte et des analyseurs, pas de la vitesse du fournisseur.",
  Analyzers: "Analyseurs",
  "Context window (tokens)": "Fenêtre de contexte (tokens)",
  "Enter a context window in tokens.": "Saisissez une fenêtre de contexte en tokens.",
  "Estimated added latency per request:": "Latence ajoutée estimée par requête :",
  "For a full {tokens}-token context sent to {model} through {upstream}.":
    "Pour un contexte complet de {tokens} tokens envoyé à {model} via {upstream}.",
  "the selected model": "le modèle sélectionné",
  "the gateway": "la passerelle",
  "Extrapolated: beyond the largest measured size ({tokens} tokens)":
    "Extrapolé : au-delà de la plus grande taille mesurée ({tokens} tokens)",
  "Classifier guardrails are not applied by the gateway chat route yet.":
    "Les garde-fous par classifieur ne sont pas encore appliqués par la route de chat de la passerelle.",
  "Guardrail classifier": "Classifieur de garde-fous",
  "A deployed classifier scores the prompt on top of the heuristics. If it cannot answer, the heuristics decide.":
    "Un classifieur déployé note le prompt en plus des heuristiques. S'il ne répond pas, les heuristiques décident.",
};
