class Answerer:
    def __init__(self, client, retriever, prompt_builder, conversation):
        self.client = client
        self.retriever = retriever
        self.prompt_builder = prompt_builder
        self.conversation = conversation

    def ask(self, question: str) -> dict:
        standalone = self.conversation.rewrite(question)
        retrieval = self.retriever.retrieve(standalone)
        system, prompt = self.prompt_builder.build(
            standalone, retrieval, self.conversation.history
        )
        answer = self.client.generate(prompt, system=system)

        self.conversation.record("user", question)
        self.conversation.record("assistant", answer)

        # Cite both vector chunks and the source docs behind any graph facts, so a
        # relationship answer grounded purely in the graph still has a citation.
        doc_ids = {c.get("doc_id") for c in retrieval["text_chunks"]}
        for f in retrieval["graph_facts"]:
            cid = f.get("chunk_id")
            if isinstance(cid, str) and "-" in cid:
                doc_ids.add(cid.rsplit("-", 1)[0])
        citations = sorted(d for d in doc_ids if d)
        return {
            "answer": answer,
            "citations": citations,
            "graph_facts": retrieval["graph_facts"],
            "linked_entities": retrieval["linked_entities"],
        }
