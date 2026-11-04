REWRITE_SYSTEM = (
    "Rewrite the user's follow-up question into a standalone question that "
    "makes sense without the conversation. Resolve pronouns using the history. "
    "Return ONLY the rewritten question, nothing else."
)

class ConversationManager:
    def __init__(self, client):
        self.client = client
        self.history: list[dict] = []

    def record(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content})

    def rewrite(self, question: str) -> str:
        if not self.history:
            return question
        convo = "\n".join(f"{h['role']}: {h['content']}" for h in self.history)
        prompt = f"History:\n{convo}\n\nFollow-up: {question}\n\nStandalone question:"
        return self.client.generate(prompt, system=REWRITE_SYSTEM).strip()
