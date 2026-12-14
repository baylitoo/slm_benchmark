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
};
