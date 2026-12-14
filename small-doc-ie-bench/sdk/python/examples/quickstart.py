"""Quickstart: extract an invoice, chat, embed and rerank.

    export ADBI_BASE_URL=https://adbi.example.com
    export ADBI_API_KEY=sk-...
    python quickstart.py invoice.pdf
"""

from __future__ import annotations

import sys

from adbi_platform import Client, ModelLoadingError


def main(path: str) -> None:
    with Client() as client:
        try:
            invoice = client.extract.file(path, schema_name="invoice", model_profile="nuextract3")
        except ModelLoadingError as exc:
            print(f"{exc.deployment} is starting, retry in ~{exc.eta_seconds}s")
            return
        print(invoice.flatten(), invoice.validation.valid, f"{invoice.latency_ms} ms")

        reply = client.chat.completions.create(
            model="lfm2.5-350m",
            messages=[{"role": "user", "content": "One sentence: what is an invoice?"}],
        )
        print(reply.choices[0].message.content)

        vectors = client.embeddings.create(model="embeddinggemma-300m", input=["net 30", "due"])
        print(len(vectors.data), "vectors of", len(vectors.data[0].embedding), "dims")

        ranked = client.rerank(
            model="bge-reranker-v2-m3",
            query="payment terms",
            documents=["Payment due within 30 days", "Ship to Lyon"],
        )
        print([(r.index, round(r.relevance_score, 3)) for r in ranked.results])


if __name__ == "__main__":
    main(sys.argv[1])
