import os
import base64
import io
import json
import logging
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime
from typing import Optional, List, Dict, Any

import numpy as np
from PIL import Image
from openai import AzureOpenAI
from azure.identity import ManagedIdentityCredential

logger = logging.getLogger(__name__)

DEFAULT_PRODUCT_TYPE = "blazer"


class ImageGridClassifier:
    """
    Classifies objects in a 2x2 matrix image using Azure OpenAI Vision.
    Elements are loaded from the product-specific element manager table in the DB.
    """

    GRID_POSITIONS = ["top-left", "top-right", "bottom-left", "bottom-right"]

    def __init__(
        self,
        elements: List[Dict[str, Any]],
        product_type: str = DEFAULT_PRODUCT_TYPE,
        endpoint: str = None,
        api_key: str = None,
        deployment: str = None,
        api_version: str = None,
        timeout: int = None,
    ):
        """
        Args:
            elements:     List of element dicts from DB (keys: code, name, base_prompt, user_prompt).
                          Also accepts plain strings for backward compatibility.
            product_type: Product type used when loading from DB (default: "blazer").
            endpoint:     Azure OpenAI endpoint (falls back to AZURE_OPENAI_ENDPOINT).
            api_key:      Azure OpenAI API key (falls back to AZURE_OPENAI_API_KEY).
            deployment:   Deployment/model name (falls back to AZURE_OPENAI_CHAT_DEPLOYMENT_NAME).
            api_version:  API version (falls back to AZURE_OPENAI_API_VERSION).
            timeout:      Request timeout in seconds (falls back to AZURE_OPENAI_TIMEOUT, default 120).
        """
        # Normalise plain strings to dicts for uniform handling
        self.elements = [
            e if isinstance(e, dict) else {"code": e, "name": e}
            for e in elements
        ]
        self.product_type = product_type
        self.endpoint = endpoint or os.getenv("AZURE_OPENAI_ENDPOINT")
        self.deployment = deployment or os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT_NAME")
        self.api_version = api_version or os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01")
        self.api_key = api_key or os.getenv("AZURE_OPENAI_API_KEY")
        self.timeout = timeout or int(os.getenv("AZURE_OPENAI_TIMEOUT", "120"))

        if not all([self.endpoint, self.deployment]):
            raise ValueError(
                "AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_CHAT_DEPLOYMENT_NAME must be set."
            )

        self.client = self._build_client()

    # ------------------------------------------------------------------
    # Async factory — load elements from DB
    # ------------------------------------------------------------------

    @classmethod
    async def from_db(
        cls,
        db,
        product_type: str = DEFAULT_PRODUCT_TYPE,
        endpoint: str = None,
        api_key: str = None,
        deployment: str = None,
        api_version: str = None,
        timeout: int = None,
    ) -> "ImageGridClassifier":
        """
        Async factory: create an ImageGridClassifier with elements loaded
        from the product-specific element manager table.

        Args:
            db:           AsyncSession from SQLAlchemy.
            product_type: Product type key (default: "blazer").
                          Supports all keys in PRODUCT_ELEMENT_MANAGER_BY_TYPE.

        Example:
            async with get_db() as db:
                classifier = await ImageGridClassifier.from_db(db, product_type="blazer")
                result = classifier.classify(image_array, "Identify elements in this image.")
        """
        from database.service import get_product_element_manager_map

        element_map = await get_product_element_manager_map(db, product_type)
        elements = list(element_map.values())
        logger.info(
            f"[ImageGridClassifier] Loaded {len(elements)} elements "
            f"for product_type='{product_type}' from DB"
        )
        return cls(
            elements=elements,
            product_type=product_type,
            endpoint=endpoint,
            api_key=api_key,
            deployment=deployment,
            api_version=api_version,
            timeout=timeout,
        )

    # ------------------------------------------------------------------
    # Client initialisation
    # ------------------------------------------------------------------

    def _build_client(self) -> AzureOpenAI:
        use_managed_identity = os.getenv("USE_MANAGED_IDENTITY", "false").lower() == "true"
        managed_identity_client_id = os.getenv("AZURE_MANAGED_IDENTITY_CLIENT_ID")

        if use_managed_identity and managed_identity_client_id:
            credential = ManagedIdentityCredential(client_id=managed_identity_client_id)
            scope = "https://cognitiveservices.azure.com/.default"

            def token_provider() -> str:
                return credential.get_token(scope).token

            logger.info("ImageGridClassifier: using Managed Identity")
            return AzureOpenAI(
                azure_ad_token_provider=token_provider,
                api_version=self.api_version,
                azure_endpoint=self.endpoint,
            )

        if self.api_key:
            logger.info("ImageGridClassifier: using API Key")
            return AzureOpenAI(
                api_key=self.api_key,
                api_version=self.api_version,
                azure_endpoint=self.endpoint,
            )

        raise ValueError(
            "No authentication method available. "
            "Set USE_MANAGED_IDENTITY=true + AZURE_MANAGED_IDENTITY_CLIENT_ID, "
            "or set AZURE_OPENAI_API_KEY."
        )

    # ------------------------------------------------------------------
    # Image helpers
    # ------------------------------------------------------------------

    def _numpy_to_base64(self, image: np.ndarray) -> str:
        """Convert an RGB numpy array to a base64-encoded PNG string."""
        pil_image = Image.fromarray(image.astype(np.uint8))
        buffer = io.BytesIO()
        pil_image.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    def _split_grid(self, image: np.ndarray) -> list:
        """Split a 2x2 grid image into 4 individual cell arrays."""
        h, w = image.shape[:2]
        mid_h, mid_w = h // 2, w // 2
        return [
            image[:mid_h, :mid_w],   # top-left
            image[:mid_h, mid_w:],   # top-right
            image[mid_h:, :mid_w],   # bottom-left
            image[mid_h:, mid_w:],   # bottom-right
        ]

    # ------------------------------------------------------------------
    # Prompt helpers
    # ------------------------------------------------------------------

    def _build_system_message(self) -> str:
        lines = []
        for e in self.elements:
            code = e.get("code", "")
            name = e.get("name", code)
            hint = e.get("base_prompt") or e.get("user_prompt") or ""
            entry = f"  - {code}: {name}"
            if hint:
                entry += f" ({hint.strip()})"
            lines.append(entry)
        element_list = "\n".join(lines)
        return (
            f"You are an image classification assistant for product_type='{self.product_type}'.\n"
            "Given an image, identify which of the following elements are present:\n"
            f"{element_list}\n\n"
            "Respond with a JSON object using this exact schema:\n"
            '{"results": [{"element_code": "<code>", "element_name": "<name>", '
            '"present": true|false, "confidence": 0.0-1.0}]}\n'
            "Include every element in the results list. Do not include any text outside the JSON."
        )

    # ------------------------------------------------------------------
    # Azure OpenAI call
    # ------------------------------------------------------------------

    def _call_openai(self, base64_image: str, prompt: str) -> str:
        system_message = self._build_system_message()

        def _call():
            return self.client.chat.completions.create(
                model=self.deployment,
                temperature=0,
                max_completion_tokens=1000,
                timeout=self.timeout,
                messages=[
                    {"role": "system", "content": system_message},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{base64_image}",
                                    "detail": "high",
                                },
                            },
                        ],
                    },
                ],
            )

        start = datetime.now()
        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(_call)
                response = future.result(timeout=self.timeout)
            elapsed = (datetime.now() - start).total_seconds()
            logger.info(f"[OPENAI] response received in {elapsed:.2f}s")
            return response.choices[0].message.content
        except FuturesTimeoutError:
            elapsed = (datetime.now() - start).total_seconds()
            raise TimeoutError(
                f"Azure OpenAI timed out after {elapsed:.1f}s (limit: {self.timeout}s)"
            )

    def _parse_response(self, raw: str) -> dict:
        raw = raw.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        try:
            return json.loads(raw.strip())
        except Exception:
            return {"raw": raw}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def classify(self, image: np.ndarray, prompt: str) -> dict:
        """
        Classify objects in a 2x2 matrix image.

        Args:
            image:  RGB numpy array of a 2x2 grid (H x W x 3).
            prompt: User instruction forwarded to the model alongside the image.

        Returns:
            {
                "full_image": {"results": [{"element": ..., "present": ..., "confidence": ...}]},
                "cells": {
                    "top-left":     {"results": [...]},
                    "top-right":    {"results": [...]},
                    "bottom-left":  {"results": [...]},
                    "bottom-right": {"results": [...]},
                }
            }
        """
        # Classify the full 2x2 grid
        full_b64 = self._numpy_to_base64(image)
        full_raw = self._call_openai(full_b64, prompt)
        full_result = self._parse_response(full_raw)

        # Classify each individual cell
        cells = self._split_grid(image)
        cell_results = {}
        for position, cell in zip(self.GRID_POSITIONS, cells):
            cell_b64 = self._numpy_to_base64(cell)
            cell_prompt = f"[Cell: {position}] {prompt}"
            raw = self._call_openai(cell_b64, cell_prompt)
            cell_results[position] = self._parse_response(raw)
            logger.info(f"[{position}] classified")

        return {"full_image": full_result, "cells": cell_results}


# ---------------------------------------------------------------------------
# Quick smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import asyncio
    logging.basicConfig(level=logging.INFO)

    dummy_image = np.ones((400, 400, 3), dtype=np.uint8) * 255

    # --- Option A: load elements from DB (default product_type="blazer") ---
    async def run_from_db():
        from sqlalchemy.ext.asyncio import AsyncSession
        from database.config import async_engine

        async with AsyncSession(async_engine) as db:
            classifier = await ImageGridClassifier.from_db(db, product_type="blazer")

        result = classifier.classify(
            image=dummy_image,
            prompt="Identify which elements are present in this image.",
        )
        print(json.dumps(result, indent=2))

    asyncio.run(run_from_db())

    # --- Option B: pass elements manually (no DB required) ---
    # classifier = ImageGridClassifier(
    #     elements=[
    #         {"code": "collar", "name": "Collar"},
    #         {"code": "lapel",  "name": "Lapel"},
    #         {"code": "pocket", "name": "Pocket"},
    #     ],
    #     product_type="blazer",
    # )
    # result = classifier.classify(dummy_image, "Identify elements.")
    # print(json.dumps(result, indent=2))
