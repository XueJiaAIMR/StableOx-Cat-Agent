from langchain_core.language_models.llms import LLM
from langchain_community.llms.utils import enforce_stop_tokens
import requests
import os
from typing import Optional, List


class SiliconFlow(LLM):
    api_key: str = os.getenv("CUSTOM_API_KEY")
    base_url: str = "https://api.siliconflow.cn/v1/chat/completions"
    model: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"

    @property
    def _llm_type(self) -> str:
        return "siliconflow"

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        **kwargs
    ) -> str:
        if not self.api_key:
            raise RuntimeError("CUSTOM_API_KEY not set")

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "Return ONLY valid JSON. Never respond with text, code, or explanations."},

                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
            "stream": False,
        }

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        r = requests.post(self.base_url, json=payload, headers=headers, timeout=60)
        r.raise_for_status()

        text = r.json()["choices"][0]["message"]["content"]

        if stop:
            text = enforce_stop_tokens(text, stop)

        return text
