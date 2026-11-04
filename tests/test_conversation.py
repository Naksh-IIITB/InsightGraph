# tests/test_conversation.py
from insightgraph.query.conversation import ConversationManager

class FakeClient:
    def __init__(self, response="What is Alice's role at Acme?"):
        self.response = response
        self.called = 0
    def generate(self, prompt, system="", format_json=False):
        self.called += 1
        return self.response

def test_first_question_not_rewritten():
    client = FakeClient()
    cm = ConversationManager(client)
    assert cm.rewrite("Who is Alice?") == "Who is Alice?"
    assert client.called == 0

def test_followup_is_rewritten_with_history():
    client = FakeClient("What is Alice's role at Acme?")
    cm = ConversationManager(client)
    cm.record("user", "Who is Alice?")
    cm.record("assistant", "Alice works at Acme.")
    out = cm.rewrite("What about her role there?")
    assert client.called == 1
    assert out == "What is Alice's role at Acme?"
