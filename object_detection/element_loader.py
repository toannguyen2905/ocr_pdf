"""
ElementLoader — load product element definitions from PostgreSQL.

Wraps database.service.get_product_element_manager_map and manages
its own AsyncSession so callers don't need to wire up a db dependency.

Usage
-----
    from object_detection.element_loader import ElementLoader

    loader = ElementLoader()

    # Load elements for a product type
    elements = await loader.load("blazer")
    # [{"code": "collar", "name": "Collar", "base_prompt": ..., "user_prompt": ...}, ...]

    # Load as a code → dict map (same shape returned by the DB helper)
    element_map = await loader.load_map("blazer")
    # {"collar": {"code": "collar", ...}, ...}

    # List all supported product types
    types = ElementLoader.supported_types()
    # ["blazer", "coat", "dress", ...]
"""

from typing import Any

from database.config import AsyncSessionLocal
from database.service import (
    PRODUCT_ELEMENT_MANAGER_BY_TYPE,
    get_product_element_manager_map,
)


class ElementLoader:
    """
    Async helper that retrieves element definitions from the DB for a given
    product type, using the same logic as the rest of the service layer.

    All methods are coroutines; call them with ``await``.
    """

    @staticmethod
    def supported_types() -> list[str]:
        """Return all product type keys that have a DB element table."""
        return sorted(PRODUCT_ELEMENT_MANAGER_BY_TYPE.keys())

    async def load_map(self, product_type: str) -> dict[str, dict[str, Any]]:
        """
        Return a ``code → element_dict`` mapping for *product_type*.

        Mirrors the raw output of ``get_product_element_manager_map``.

        Each value contains:
            code              : str
            name              : str
            base_prompt       : str | None
            user_prompt       : str | None
            extracted_from_pdf: int
        """
        async with AsyncSessionLocal() as db:
            return await get_product_element_manager_map(db, product_type)

    async def load(self, product_type: str) -> list[dict[str, Any]]:
        """
        Return a flat list of element dicts for *product_type*.

        Equivalent to ``list(load_map(...).values())``.
        Suitable for passing directly to ``ImageGridClassifier(elements=...)``.
        """
        element_map = await self.load_map(product_type)
        return list(element_map.values())

    async def load_codes(self, product_type: str) -> list[str]:
        """Return only the element codes (e.g. ["collar", "lapel", ...])."""
        element_map = await self.load_map(product_type)
        return [v["code"] for v in element_map.values()]


# ---------------------------------------------------------------------------
# CLI smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import asyncio
    import json
    import sys

    product_type = sys.argv[1] if len(sys.argv) > 1 else "blazer"

    async def main():
        loader = ElementLoader()
        print(f"Supported types: {ElementLoader.supported_types()}\n")
        print(f"Loading elements for product_type='{product_type}' ...")
        elements = await loader.load(product_type)
        print(f"Found {len(elements)} elements:\n")
        print(json.dumps(elements, ensure_ascii=False, indent=2))

    asyncio.run(main())
