from .usage import UsageTracker, estimate_tokens


class MockLLMAdapter:
    provider = "mock"
    model = "mock-empty"

    def __init__(self):
        self.usage = UsageTracker()

    def generate_structured(
        self, *, system_prompt, user_prompt, response_schema, temperature=0.0
    ):
        self.usage.record_attempt()
        self.usage.record(
            prompt_tokens=estimate_tokens(system_prompt) + estimate_tokens(user_prompt),
            output_tokens=1,
            estimated=True,
        )
        return response_schema()
