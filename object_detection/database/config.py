"""
Database configuration for PostgreSQL
"""
from sqlalchemy import create_engine
from sqlalchemy import select
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
import os
from pathlib import Path
from urllib.parse import quote_plus
from dotenv import load_dotenv
import yaml

load_dotenv()

#Get individual database variables
DB_HOST = os.getenv("POSTGRE_HOST")
DB_USER = os.getenv("POSTGRE_USER")
DB_PORT = os.getenv("POSTGRE_PORT", "5432")
DB_NAME = os.getenv("POSTGRE_DATABASE")
DB_PASSWORD = os.getenv("POSTGRE_PASSWORD")


# Validate required variables
if not DB_PASSWORD:
    raise ValueError("POSTGRE_PASSWORD environment variable is required!")


# Database URL từ environment variables
DATABASE_URL = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

# Async database URL (replace postgresql:// with postgresql+asyncpg://)
# ASYNC_DATABASE_URL = f"postgresql+asyncpg://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

# Create engines
engine = create_engine(DATABASE_URL, echo=False)
# async_engine = create_async_engine(ASYNC_DATABASE_URL, echo=False)
# async_engine = create_async_engine(
#     ASYNC_DATABASE_URL, 
#     echo=False, 
#     pool_pre_ping=True,
#     connect_args={
#         "ssl": True  # Azure PostgreSQL requires SSL
#     }
# )
# URL-encode credentials to handle special characters (@, #, etc.)
encoded_user = quote_plus(DB_USER)
encoded_password = quote_plus(DB_PASSWORD)

# Async database URL (postgresql+asyncpg://) - NO sslmode in URL for asyncpg
ASYNC_DATABASE_URL = f"postgresql+asyncpg://{encoded_user}:{encoded_password}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

# Create async engine with SSL in connect_args (asyncpg way)
async_engine = create_async_engine(
    ASYNC_DATABASE_URL, 
    echo=False, 
    pool_pre_ping=True,
    # Recycle connections to avoid server-side idle disconnects (asyncpg can otherwise
    # surface ConnectionDoesNotExistError mid-operation after long transactions).
    pool_recycle=int(os.getenv("DB_POOL_RECYCLE_SECONDS", "1800")),
    connect_args={
        "ssl": True  # Azure PostgreSQL requires SSL
    }
)

# Session makers
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
AsyncSessionLocal = sessionmaker(
    async_engine, class_=AsyncSession, expire_on_commit=False
)

# Dependency để get database session
async def get_database():
    async with AsyncSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()

# Alias for backward compatibility
get_db = get_database


async def init_db():
    """Create any missing tables defined in SQLAlchemy metadata."""
    from .models import Base

    async with async_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    # await seed_product_element_managers()
    # await seed_element_manager()


def load_element_definitions():
    """Load and merge element definitions from YAML config files."""
    config_dir = Path(__file__).resolve().parent.parent / "config"
    yaml_files = [
        (config_dir / "element_info.yaml", 1, True),
        (config_dir / "element_info_ext.yaml", 0, False),
    ]

    merged_elements = {}
    for yaml_file, extracted_from_pdf, use_name_as_base_prompt in yaml_files:
        if not yaml_file.exists():
            continue

        with yaml_file.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or []

        for item in data:
            if not isinstance(item, dict):
                continue

            element_code = str(item.get("code", "")).strip()
            element_name = str(item.get("name", "")).strip()
            base_prompt = str(item.get("base_prompt", "")).strip()
            if not element_code or not element_name:
                continue

            if use_name_as_base_prompt:
                base_prompt = element_name
            elif not base_prompt:
                base_prompt = None

            # Keep the extended file last so it can override duplicate codes.
            merged_elements[element_code] = {
                "product_type": "global",
                "element_code": element_code,
                "element_name": element_name,
                "base_prompt": base_prompt,
                "user_prompt": None,
                "extracted_from_pdf": extracted_from_pdf,
            }

    return list(merged_elements.values())


async def seed_element_manager():
    """Seed element_manager from YAML files without removing existing data."""
    from .models import ElementManager

    element_definitions = load_element_definitions()
    if not element_definitions:
        return

    async with AsyncSessionLocal() as session:
        existing_result = await session.execute(
            select(ElementManager).where(ElementManager.product_type == "global")
        )
        existing_rows = {
            row.element_code: row
            for row in existing_result.scalars().all()
        }

        for element in element_definitions:
            existing_row = existing_rows.get(element["element_code"])
            if existing_row is None:
                session.add(ElementManager(**element))
                continue

            existing_row.element_name = element["element_name"]
            existing_row.base_prompt = element["base_prompt"]
            existing_row.extracted_from_pdf = element["extracted_from_pdf"]

        await session.commit()
