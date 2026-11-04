import requests
from insightgraph import config

class OllamaUnavailable(Exception):
    pass

class OllamaClient:
    def __init__(self, url: str = config.OLLAMA_URL,
                 llm_model: str = config.LLM_MODEL,
                 embed_model: str = config.EMBED_MODEL):
        self.url = url.rstrip("/")
        self.llm_model = llm_model
        self.embed_model = embed_model
        self._session = requests.Session()

    def generate(self, prompt: str, system: str = "", format_json: bool = False) -> str:
        body = {
            "model": self.llm_model,
            "prompt": prompt,
            "system": system,
            "stream": False,
        }
        if format_json:
            body["format"] = "json"
        resp = self._session.post(f"{self.url}/api/generate", json=body, timeout=300)
        resp.raise_for_status()
        return resp.json()["response"]

    def embed(self, text: str) -> list[float]:
        resp = self._session.post(
            f"{self.url}/api/embeddings",
            json={"model": self.embed_model, "prompt": text},
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["embedding"]

    def health_check(self) -> None:
        try:
            resp = self._session.get(f"{self.url}/api/tags", timeout=5)
            resp.raise_for_status()
        except Exception as e:
            raise OllamaUnavailable(
                "Cannot reach Ollama at "
                f"{self.url}. Start it with `ollama serve`."
            ) from e
        names = {m["name"] for m in resp.json().get("models", [])}
        for model in (self.llm_model, self.embed_model):
            if not any(n.startswith(model) for n in names):
                raise OllamaUnavailable(
                    f"Model '{model}' not installed. Run: ollama pull {model}"
                )
