import base64
import json
import logging
import os
from typing import Any

from openai import AzureOpenAI
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


class AzureOpenAIClient:

    def __init__(self):
        self.endpoint   = os.getenv("DEV_OPENAI_AZURE_MODEL_ENPOINT")
        self.api_key    = os.getenv("DEV_OPENAI_AZURE_MODEL_KEY")
        self.deployment = os.getenv("DEV_OPENAI_AZURE_DEPLOYMENT_NAME")
        self.api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01")
        self.timeout    = int(os.getenv("AZURE_OPENAI_TIMEOUT", "120"))
        print(f"Using Azure OpenAI endpoint: {self.endpoint}")
        self._client = AzureOpenAI(
            api_key=self.api_key,
            api_version=self.api_version,
            azure_endpoint=self.endpoint,
        )

    def call(
        self,
        image_path: str | list[str],
        system_prompt: str,
        user_prompt: str,
        mode="grid",
    ) -> dict[str, Any]:
        if mode == "single":
            with open(image_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("utf-8")
            content = [
                {"type": "text", "text": user_prompt},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{b64}",
                        "detail": "high",
                    },
                },
            ]
       

        if mode == "grid":
            with open(image_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("utf-8")
            content = [
                        {"type": "text", "text": user_prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{b64}",
                                "detail": "high",
                            },
                        },
                    ]
        
        if mode == "many":
            content = []
            content.append({"type": "text", "text": user_prompt})
            for img in image_path:
                with open(img, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode("utf-8")
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{b64}",
                            "detail": "high",
                        },
                    }
                )


        
        response = self._client.chat.completions.create(
            model=self.deployment,
            temperature=0,
            max_completion_tokens=1000,
            timeout=self.timeout,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": content,
                },
            ],
        )

        return self.parse_json(response.choices[0].message.content)

    @staticmethod
    def parse_json(raw: str) -> dict[str, Any]:
        text = raw.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1]
            text = text.rsplit("```", 1)[0].strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            logger.error(f"JSON parse error: {e}")
            return {"error": str(e), "raw": raw}
