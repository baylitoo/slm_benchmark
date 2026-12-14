export const FR_ANONYMIZE: Record<string, string> = {
  "Mask, redact or pseudonymize personal data, reversibly.":
    "Masquez, supprimez ou pseudonymisez les données personnelles, de façon réversible.",
  "Anonymize text": "Anonymiser le texte",
  Input: "Entrée",
  "Text sent to the anonymizer. Nothing is stored unless reversible mode is on.":
    "Texte envoyé à l'anonymiseur. Rien n'est conservé sauf en mode réversible.",
  "Text to anonymize": "Texte à anonymiser",
  Settings: "Paramètres",
  "Default operator": "Opérateur par défaut",
  Placeholder: "Jeton",
  Mask: "Masquer",
  Redact: "Supprimer",
  Hash: "Hacher",
  Pseudonymize: "Pseudonymiser",
  Reversible: "Réversible",
  "Keep the mapping in an encrypted, short-lived vault so a model answer can be restored.":
    "Conserve la correspondance dans un coffre chiffré à durée limitée pour restaurer la réponse d'un modèle.",
  "Reversible mode needs API_KEY_ENCRYPTION_KEY on the server.":
    "Le mode réversible nécessite API_KEY_ENCRYPTION_KEY côté serveur.",
  "Vault lifetime (minutes)": "Durée de vie du coffre (minutes)",
  "No hash salt configured: hashes and pseudonyms change when the server restarts.":
    "Aucun sel de hachage configuré : hachages et pseudonymes changent au redémarrage du serveur.",
  "Operators per entity type": "Opérateurs par type d'entité",
  "Mask, redact and other non-reversible operators are never restored.":
    "Les opérateurs non réversibles (masquer, supprimer) ne sont jamais restaurés.",
  "Entity type": "Type d'entité",
  Detect: "Détecter",
  "Visible chars": "Caractères visibles",
  Restorable: "Restaurable",
  Yes: "Oui",
  No: "Non",
  "Detect {type}": "Détecter {type}",
  "Operator for {type}": "Opérateur pour {type}",
  "Visible chars for {type}": "Caractères visibles pour {type}",
  "Before / after": "Avant / après",
  "{count} values replaced": "{count} valeurs remplacées",
  "Copy anonymized text": "Copier le texte anonymisé",
  Original: "Original",
  Anonymized: "Anonymisé",
  "No result yet": "Aucun résultat",
  "Run the anonymizer to compare the original and anonymized text side by side.":
    "Lancez l'anonymiseur pour comparer le texte original et le texte anonymisé côte à côte.",
  "Vault token": "Jeton de coffre",
  "expires {time}": "expire à {time}",
  "Restore a model answer": "Restaurer la réponse d'un modèle",
  "Paste an LLM answer that kept the placeholders; the original values are put back.":
    "Collez une réponse de LLM qui a conservé les jetons ; les valeurs d'origine sont rétablies.",
  "Model answer": "Réponse du modèle",
  "Model answer containing [EMAIL_1], [PHONE_1]…":
    "Réponse du modèle contenant [EMAIL_1], [PHONE_1]…",
  Restore: "Restaurer",
  "{count} values restored": "{count} valeurs restaurées",
  "Restored text": "Texte restauré",
};
