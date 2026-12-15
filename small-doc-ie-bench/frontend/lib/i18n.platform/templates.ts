export const FR_TEMPLATES: Record<string, string> = {
  // Page
  "Ready-made workflows by use case. Open one to see its steps, schema and sample output, then install it in one click.":
    "Des workflows prêts à l'emploi par cas d'usage. Ouvrez-en un pour voir ses étapes, son schéma et un exemple de résultat, puis installez-le en un clic.",
  "Search templates": "Rechercher un modèle",
  Industry: "Secteur",
  templates: "modèles",
  "No templates match": "Aucun modèle ne correspond",
  "Try another industry or clear the search.": "Essayez un autre secteur ou effacez la recherche.",
  Inputs: "Entrées",
  Steps: "Étapes",
  "Sample output": "Exemple de résultat",
  "Recommended models": "Modèles recommandés",
  "Workflow name": "Nom du workflow",
  "Lowercase letters, digits and dashes. Schemas keep their own names.":
    "Minuscules, chiffres et tirets. Les schémas gardent leur propre nom.",
  "Install template": "Installer le modèle",
  "Installed as {name}. Schemas: {schemas}.": "Installé sous {name}. Schémas : {schemas}.",
  created: "créé",
  "already registered": "déjà enregistré",
  "Install failed": "Échec de l'installation",
  "Workflow definitions are not available on this server yet, so templates cannot be installed.":
    "Les définitions de workflow ne sont pas encore disponibles sur ce serveur : les modèles ne peuvent pas être installés.",

  // Industries
  Finance: "Finance",
  Procurement: "Achats",
  Logistics: "Logistique",
  "Banking & KYC": "Banque et KYC",
  Legal: "Juridique",
  HR: "RH",
  "Customer support": "Support client",
  "Privacy & GDPR": "Confidentialité et RGPD",
  Insurance: "Assurance",
  Productivity: "Productivité",

  // Step kinds
  "Detect PII": "Détection PII",
  Webhook: "Webhook",

  // Models
  "Structured extraction into the template schema": "Extraction structurée selon le schéma du modèle",
  "Checks, summaries and short drafts on CPU": "Contrôles, résumés et brouillons courts sur CPU",
  "Personal data detection (optional encoder; regex rules run without it)":
    "Détection des données personnelles (encodeur optionnel ; les règles regex fonctionnent sans)",

  // Catalog
  "Invoice intake": "Réception de factures",
  "Supplier invoice to structured lines, totals and a consistency check.":
    "Facture fournisseur vers lignes structurées, totaux et contrôle de cohérence.",
  "Extracts supplier, dates, line items, tax and totals from an invoice, then has a small model check that the lines add up to the total before the invoice is booked.":
    "Extrait fournisseur, dates, lignes, TVA et totaux d'une facture, puis un petit modèle vérifie que les lignes correspondent au total avant la comptabilisation.",
  "Supplier invoice (PDF or scan)": "Facture fournisseur (PDF ou scan)",
  "Purchase order matching": "Rapprochement bon de commande",
  "Two-way match of an invoice against its purchase order.":
    "Rapprochement à deux voies d'une facture avec son bon de commande.",
  "Extracts both the invoice and the purchase order, then compares quantities, unit prices and totals line by line and reports every mismatch before approval.":
    "Extrait la facture et le bon de commande, compare quantités, prix unitaires et totaux ligne par ligne et signale chaque écart avant validation.",
  "Purchase order (PDF)": "Bon de commande (PDF)",
  "Delivery note and goods receipt": "Bon de livraison et réception",
  "Delivery note to received quantities and damage reserves.":
    "Bon de livraison vers quantités reçues et réserves.",
  "Reads a delivery note or goods receipt, extracts what was delivered and any reserve noted on receipt, and writes a one-paragraph receiving report.":
    "Lit un bon de livraison ou de réception, extrait ce qui a été livré et les réserves notées, et rédige un rapport de réception d'un paragraphe.",
  "Delivery note or goods receipt (PDF or photo)": "Bon de livraison ou de réception (PDF ou photo)",
  "KYC identity onboarding": "Entrée en relation KYC",
  "ID document to verified identity fields plus a personal-data inventory.":
    "Pièce d'identité vers champs d'identité et inventaire des données personnelles.",
  "Extracts holder identity, document number and validity dates from an ID card, passport or residence permit, and lists every personal-data span found for the compliance file.":
    "Extrait l'identité du titulaire, le numéro et les dates de validité d'une carte d'identité, d'un passeport ou d'un titre de séjour, et liste chaque donnée personnelle trouvée pour le dossier de conformité.",
  "ID card, passport or residence permit (scan or photo)": "Carte d'identité, passeport ou titre de séjour (scan ou photo)",
  "Contract review": "Revue de contrat",
  "Key terms, renewal and liability clauses with a risk note.":
    "Clauses clés, reconduction et responsabilité, avec une note de risques.",
  "Pulls parties, term, renewal, notice period, value, liability cap and governing law out of a contract, then flags clauses a reviewer should look at first.":
    "Extrait parties, durée, reconduction, préavis, montant, plafond de responsabilité et droit applicable, puis signale les clauses à revoir en priorité.",
  "Contract (PDF)": "Contrat (PDF)",
  "Anonymized CV parsing": "Analyse de CV anonymisée",
  "Blind-hiring profile: personal data masked before extraction.":
    "Profil pour recrutement à l'aveugle : données personnelles masquées avant extraction.",
  "Masks names, contact details and other personal data first, then extracts experience, education, skills and languages from the anonymized resume, so reviewers screen on skills only.":
    "Masque d'abord noms, coordonnées et autres données personnelles, puis extrait expériences, formation, compétences et langues du CV anonymisé : l'évaluation porte sur les compétences seules.",
  "Resume (PDF or scan)": "CV (PDF ou scan)",
  "Support ticket triage": "Tri des tickets support",
  "Screen, classify and prioritize a ticket, then draft a reply.":
    "Filtrer, classer et prioriser un ticket, puis rédiger une réponse.",
  "Screens the incoming message for prompt injection and leaked secrets, classifies category, priority and sentiment, and drafts a first reply for the agent to edit.":
    "Contrôle le message entrant (injection de prompt, secrets divulgués), classe catégorie, priorité et sentiment, et rédige une première réponse à retoucher.",
  "Ticket or email body": "Corps du ticket ou de l'e-mail",
  "GDPR data subject request": "Demande d'exercice de droits RGPD",
  "Qualify a DSAR and find the requester's personal data in records.":
    "Qualifier une demande d'accès et retrouver les données du demandeur.",
  "Extracts who is asking, what right they exercise and the identifiers they give, then scans the records you provide for personal data so the response can be assembled within the legal deadline.":
    "Extrait le demandeur, le droit exercé et les identifiants fournis, puis analyse les enregistrements fournis pour y trouver ses données personnelles et répondre dans le délai légal.",
  "The request (letter, form or saved email)": "La demande (courrier, formulaire ou e-mail enregistré)",
  "Records to search (CRM export, tickets, emails)":
    "Enregistrements à analyser (export CRM, tickets, e-mails)",
  "Bank statement categorization": "Catégorisation de relevés bancaires",
  "Statement lines extracted and categorized for bookkeeping.":
    "Lignes de relevé extraites et catégorisées pour la comptabilité.",
  "Extracts balances and every transaction from a bank statement, assigns each line a bookkeeping category, and summarizes spending by category.":
    "Extrait les soldes et chaque opération d'un relevé, attribue une catégorie comptable à chaque ligne et résume les dépenses par catégorie.",
  "Bank statement (PDF)": "Relevé bancaire (PDF)",
  "Insurance claim intake": "Déclaration de sinistre",
  "First notice of loss to a structured claim and a routing decision.":
    "Déclaration de sinistre vers dossier structuré et décision d'orientation.",
  "Extracts policy, incident, damaged items and claimed amount from a claim form or email, inventories personal data, and recommends fast-track or adjuster review.":
    "Extrait contrat, sinistre, biens endommagés et montant réclamé d'un formulaire ou e-mail, inventorie les données personnelles et recommande un traitement rapide ou une expertise.",
  "Claim form or declaration (PDF or scan)": "Formulaire ou déclaration de sinistre (PDF ou scan)",
  "Meeting notes to actions": "Compte rendu vers actions",
  "Decisions, owners and due dates out of raw meeting notes.":
    "Décisions, responsables et échéances à partir de notes brutes.",
  "Turns raw notes or a transcript into decisions, action items with owners and due dates, and open questions, plus a recap ready to send to attendees.":
    "Transforme des notes ou une transcription en décisions, actions avec responsables et échéances, et questions ouvertes, plus un récapitulatif prêt à envoyer.",
  "Notes or transcript": "Notes ou transcription",
};
