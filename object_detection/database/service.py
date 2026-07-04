"""
Database service cho operations với PostgreSQL
"""
import logging
import json
from datetime import datetime
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update, text
from typing import List, Dict, Optional, Any
from .models import (
    PDFDocument,
    PageExtractedJson,
    PageImage,
    ExtractedObject,
    ImageDocument,
    ElementManager,
    ElementBlazerManager,
    ElementCoatManager,
    ElementDressManager,
    ElementGhileManager,
    ElementJacketManager,
    ElementPantsManager,
    ElementPoloManager,
    ElementShirtManager,
    ElementSkirtManager,
    ElementTshirtManager,
)
from database.config import async_engine

logger = logging.getLogger(__name__)


PRODUCT_ELEMENT_MANAGER_BY_TYPE = {
    "blazer": ElementBlazerManager,
    "coat": ElementCoatManager,
    "dress": ElementDressManager,
    "ghile": ElementGhileManager,
    "jacket": ElementJacketManager,
    "pants": ElementPantsManager,
    "polo": ElementPoloManager,
    "shirt": ElementShirtManager,
    "skirt": ElementSkirtManager,
    "tshirt": ElementTshirtManager,
}


def normalize_product_type(product_type: Optional[str]) -> str:
    """Normalize template/product names to product-specific element manager keys."""
    normalized = (product_type or "").strip().lower()
    if not normalized:
        return ""
    if "quần" in normalized:
        return "pants"
    if "jacket" in normalized or "áo khoác" in normalized:
        return "jacket"
    if "coat" in normalized or "áo choàng" in normalized:
        return "coat"
    if "dress" in normalized or "đầm" in normalized :
        return "dress"
    if "tshirt" in normalized or "t-shirt" in normalized or "tshirt" in normalized or "tshirt" in normalized:
        return "tshirt"
    if "skirt" in normalized or "váy" in normalized or "vay" in normalized:
        return "skirt"
    if "ghile" in normalized:
        return "ghile"

    if "shirt" in normalized or "sơ mi" in normalized or "so mi" in normalized or "somi" in normalized or "somi" in normalized:
        return "shirt"
    if "polo" in normalized or "polo" in normalized or "polo" in normalized or "polo" in normalized:
        return "polo"

    for known_product_type in PRODUCT_ELEMENT_MANAGER_BY_TYPE:
        if known_product_type in normalized:
            return known_product_type

    return normalized

def json_serialize_datetime(obj):
    """Helper function to serialize datetime objects to JSON"""
    if isinstance(obj, datetime):
        return obj.isoformat()
    elif isinstance(obj, dict):
        return {k: json_serialize_datetime(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [json_serialize_datetime(item) for item in obj]
    return obj

async def get_pdf_document_by_file_id(
    db: AsyncSession, 
    file_id: str
) -> Optional[PDFDocument]:
    """
    Lookup existing PDF document record by file_id (UUID)
    
    Args:
        db: Database session
        file_id: UUID string from queue message
        
    Returns:
        PDFDocument object if found, None otherwise
    """
    stmt = select(PDFDocument).where(PDFDocument.file_id == file_id)
    result = await db.execute(stmt)
    pdf_doc = result.scalar_one_or_none()
    
    return pdf_doc

async def get_pdf_document_by_id(
    db: AsyncSession, 
    document_id: int
) -> Optional[PDFDocument]:
    """
    Lookup existing PDF document record by document ID (primary key)
    
    Args:
        db: Database session
        document_id: Primary key ID of the PDF document
        
    Returns:
        PDFDocument object if found, None otherwise
    """
    stmt = select(PDFDocument).where(PDFDocument.id == document_id)
    result = await db.execute(stmt)
    pdf_doc = result.scalar_one_or_none()
    
    return pdf_doc

async def update_pdf_document_enable_ocr(
    db: AsyncSession,
    file_id: str,
    enable_ocr: int
) -> bool:
    """
    Update enable_ocr flag for a PDF document by file_id
    
    Args:
        db: Database session
        file_id: UUID string from queue message
        enable_ocr: 0 (disabled) or 1 (enabled)
        
    Returns:
        True if updated successfully, False if record not found
    """
    # Check if record exists
    pdf_doc = await get_pdf_document_by_file_id(db, file_id)
    
    if not pdf_doc:
        return False
    
    # Update enable_ocr column
    stmt = update(PDFDocument).where(
        PDFDocument.file_id == file_id
    ).values(
        enable_ocr=enable_ocr
    )
    await db.execute(stmt)
    await db.commit()
    
    return True


async def get_element_manager_map(db: AsyncSession) -> Dict[str, Dict[str, Any]]:
    """Load all element definitions from DB and return a code-indexed mapping."""
    result = await db.execute(select(ElementManager))
    rows = result.scalars().all()

    if not rows:
        raise ValueError("element_manager table is empty")

    element_map: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        code = (row.element_code or "").strip()
        if not code:
            continue

        element_map[code.lower()] = {
            "code": code,
            "name": row.element_name,
            "base_prompt": row.base_prompt,
            "user_prompt": row.user_prompt,
            "extracted_from_pdf": row.extracted_from_pdf,
        }

    if not element_map:
        raise ValueError("element_manager table has no usable element_code rows")

    return element_map


async def get_product_element_manager_map(
    db: AsyncSession,
    product_type: Optional[str],
) -> Dict[str, Dict[str, Any]]:
    """Load element definitions from the product-specific manager table."""
    normalized_product_type = normalize_product_type(product_type)
    manager_class = PRODUCT_ELEMENT_MANAGER_BY_TYPE.get(normalized_product_type)
    if manager_class is None:
        raise ValueError(
            f"No product-specific element manager for product_type={product_type}"
        )

    result = await db.execute(
        select(manager_class).where(manager_class.extracted_from_pdf == 1)
    )
    rows = result.scalars().all()

    if not rows:
        raise ValueError(
            f"{manager_class.__tablename__} table has no TKT-extracted element rows"
        )

    element_map: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        code = (row.element_code or "").strip()
        if not code:
            continue

        element_map[code.lower()] = {
            "code": code,
            "name": row.element_name,
            "base_prompt": row.base_prompt,
            "user_prompt": row.user_prompt,
            "extracted_from_pdf": row.extracted_from_pdf,
        }

    if not element_map:
        raise ValueError(
            f"{manager_class.__tablename__} table has no usable element_code rows"
        )

    return element_map


def _merge_user_prompt(existing_prompt: Optional[Any], api_prompt: Optional[Any]) -> Optional[str]:
    """Prefer DB metadata, but keep API prompt as per-element user guidance."""
    db_prompt = str(existing_prompt).strip() if existing_prompt is not None else ""
    new_prompt = str(api_prompt).strip() if api_prompt is not None else ""
    if db_prompt and new_prompt and new_prompt not in db_prompt:
        return f"{db_prompt}\n{new_prompt}"
    return db_prompt or new_prompt or None


def _find_element_for_prompt_only_item(
    prompt: str,
    element_map: Dict[str, Dict[str, Any]],
) -> Optional[str]:
    """Best-effort map for API rows with prompt but no code."""
    normalized_prompt = prompt.strip().lower()
    if not normalized_prompt:
        return None

    for normalized_code, element in element_map.items():
        code = str(element.get("code") or "").strip().lower()
        name = str(element.get("name") or "").strip().lower()
        if code and code in normalized_prompt:
            return normalized_code
        if name and name in normalized_prompt:
            return normalized_code

    return None


def _custom_prompt_element(
    index: int,
    prompt: str,
    code: Optional[str] = None,
) -> Dict[str, Any]:
    custom_code = str(code or f"custom_prompt_{index}").strip()
    return {
        "code": custom_code,
        "name": prompt or custom_code.replace("_", " "),
        "base_prompt": None,
        "user_prompt": prompt or None,
        "extracted_from_pdf": 1,
        "is_custom_prompt": True,
        "source": "api_only",
    }


async def resolve_elements_for_template_analysis(
    db: AsyncSession,
    requested_elements: Optional[List[Dict[str, Any]]] = None,
    product_type: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Resolve runtime element definitions from DB.

    If requested_elements is provided, preserve the order coming from REST API first,
    then append DB elements that were not included by the API. Elements matched in DB
    reuse DB metadata. Elements missing in DB are still kept as standalone entries so
    they can be sent to the LLM for independent analysis.
    If requested_elements is omitted/empty, return all DB elements.
    """
    element_map = await get_product_element_manager_map(db, product_type)
    lookup_element_map = element_map

    if not requested_elements:
        return list(element_map.values())

    resolved_elements: List[Dict[str, Any]] = []
    seen_codes: set[str] = set()
    missing_codes: List[str] = []
    prompt_only_count = 0

    for item in requested_elements:
        if isinstance(item, dict):
            raw_code = item.get("code")
            code = str(raw_code).strip() if raw_code is not None else ""
            api_prompt = item.get("prompt")
        else:
            code = str(item).strip()
            api_prompt = None

        if not code:
            prompt = str(api_prompt).strip() if api_prompt is not None else ""
            if not prompt:
                continue

            matched_code = _find_element_for_prompt_only_item(prompt, lookup_element_map)
            if matched_code:
                if matched_code in seen_codes:
                    for resolved_element in resolved_elements:
                        if str(resolved_element.get("code", "")).strip().lower() == matched_code:
                            resolved_element["user_prompt"] = _merge_user_prompt(
                                resolved_element.get("user_prompt"),
                                prompt,
                            )
                            break
                    continue

                db_element = dict(lookup_element_map[matched_code])
                db_element["user_prompt"] = _merge_user_prompt(
                    db_element.get("user_prompt"),
                    prompt,
                )
                resolved_elements.append(db_element)
                seen_codes.add(matched_code)
                continue

            prompt_only_count += 1
            resolved_elements.append(_custom_prompt_element(prompt_only_count, prompt))
            seen_codes.add(f"custom_prompt_{prompt_only_count}")
            continue

        normalized_code = code.lower()
        if normalized_code in seen_codes:
            if api_prompt is not None:
                for resolved_element in resolved_elements:
                    if str(resolved_element.get("code", "")).strip().lower() == normalized_code:
                        resolved_element["user_prompt"] = _merge_user_prompt(
                            resolved_element.get("user_prompt"),
                            api_prompt,
                        )
                        break
            continue

        db_element = lookup_element_map.get(normalized_code)
        if db_element:
            resolved_element = dict(db_element)
            resolved_element["api_prompt"] = (
                str(api_prompt).strip() if api_prompt is not None else None
            )
        else:
            prompt_only_count += 1
            custom_prompt = str(api_prompt).strip() if api_prompt is not None else ""
            resolved_element = _custom_prompt_element(
                prompt_only_count,
                custom_prompt,
                code=code,
            )
        resolved_elements.append(resolved_element)
        seen_codes.add(normalized_code)

        if not db_element:
            missing_codes.append(code)

    for normalized_code, db_element in element_map.items():
        if normalized_code not in seen_codes:
            resolved_elements.append(dict(db_element))
            seen_codes.add(normalized_code)

    if not resolved_elements:
        raise ValueError("No usable elements were provided from REST API")

    if missing_codes:
        logger.warning(
            "Elements missing in DB metadata for product_type=%s, using standalone fallback entries: %s",
            product_type,
            missing_codes,
        )
    if prompt_only_count:
        logger.warning(
            "API-only elements for product_type=%s could not be mapped to DB metadata; added to prompt_custom: %s",
            product_type,
            prompt_only_count,
        )

    return resolved_elements

class DatabaseService:
    
    @staticmethod
    async def create_pdf_document(
        db: AsyncSession,
        filename: str,
        file_size: int,
        total_pages: int
    ) -> PDFDocument:
        """Tạo record PDF document mới"""
        pdf_doc = PDFDocument(
            filename=filename,
            file_size=file_size,
            total_pages=total_pages,
            processing_status="pending"
        )
        db.add(pdf_doc)
        await db.commit()
        await db.refresh(pdf_doc)
        return pdf_doc
    
    @staticmethod
    async def save_page_image(
        db: AsyncSession,
        pdf_document_id: int,
        page_number: int,
        width: int,
        height: int,
        image_base64: str,
        image_format: str = "png"
    ) -> PageImage:
        """Lưu page image vào database"""
        page_image = PageImage(
            pdf_document_id=pdf_document_id,
            page_number=page_number,
            width=width,
            height=height,
            image_base64=image_base64,
            image_format=image_format
        )
        db.add(page_image)
        await db.commit()
        await db.refresh(page_image)
        return page_image
    
    @staticmethod
    async def save_extracted_objects(
        db: AsyncSession,
        page_image_id: int,
        pdf_document_id: int,
        page_number: int,
        extracted_objects: List[Dict]
    ) -> List[ExtractedObject]:
        """Lưu danh sách extracted objects vào database"""
        db_objects = []
        
        for obj in extracted_objects:
            bbox = obj['bbox']
            db_obj = ExtractedObject(
                page_image_id=page_image_id,
                pdf_document_id=pdf_document_id,
                page_number=page_number,
                object_id=obj['object_id'],
                bbox_x=bbox['x'],
                bbox_y=bbox['y'],
                bbox_width=bbox['width'],
                bbox_height=bbox['height'],
                area=obj['area'],
                image_base64=obj['image_base64'],
                image_format=obj['image_format']
            )
            db_objects.append(db_obj)
        
        db.add_all(db_objects)
        await db.commit()
        
        for obj in db_objects:
            await db.refresh(obj)
        
        return db_objects
    
    @staticmethod
    async def update_pdf_status(db: AsyncSession, pdf_document_id: int, status: str):
        """Cập nhật processing status của PDF document"""
        await db.execute(
            update(PDFDocument)
            .where(PDFDocument.id == pdf_document_id)
            .values(processing_status=status)
        )
        await db.commit()
    
    @staticmethod
    async def update_pdf_status_by_file_id(db: AsyncSession, file_id: str, status: str, template_name_dynamic_layout: str):
        """Update processing status của PDF document by file_id (UUID)"""
        await db.execute(
            update(PDFDocument)
            .where(PDFDocument.file_id == file_id)
            .values(processing_status=status)
            .values(template_name_dynamic_layout=template_name_dynamic_layout)
        )
        await db.commit()
    
    
    @staticmethod
    async def get_pdf_with_objects(db: AsyncSession, pdf_document_id: int) -> Dict:
        """
        Lấy thông tin PDF document và tất cả objects đã extract
        
        Args:
            db: Database session
            pdf_document_id: ID của PDF document
            
        Returns:
            Dict: Thông tin PDF và objects
        """
        # Lấy thông tin PDF document
        pdf_result = await db.execute(
            select(PDFDocument).where(PDFDocument.id == pdf_document_id)
        )
        pdf_doc = pdf_result.scalar_one_or_none()
        
        if not pdf_doc:
            return None
        
        # Lấy tất cả page images
        page_images_result = await db.execute(
            select(PageImage).where(PageImage.pdf_document_id == pdf_document_id)
            .order_by(PageImage.page_number)
        )
        page_images = page_images_result.scalars().all()
        
        # Lấy tất cả extracted objects
        objects_result = await db.execute(
            select(ExtractedObject).where(ExtractedObject.pdf_document_id == pdf_document_id)
            .order_by(ExtractedObject.page_number, ExtractedObject.object_id)
        )
        extracted_objects = objects_result.scalars().all()
        
        # Group objects theo page
        pages_data = {}
        for page_img in page_images:
            pages_data[page_img.page_number] = {
                "page_number": page_img.page_number,
                "page_image_id": page_img.id,
                "page_image": {
                    "width": page_img.width,
                    "height": page_img.height,
                    "image_base64": page_img.image_base64,
                    "image_format": page_img.image_format,
                    "created_at": page_img.created_at.isoformat()
                },
                "extracted_objects": [],
                "object_count": 0
            }
        
        # Thêm objects vào từng page
        for obj in extracted_objects:
            if obj.page_number in pages_data:
                obj_data = {
                    "object_id": obj.object_id,
                    "bbox": {
                        "x": obj.bbox_x,
                        "y": obj.bbox_y,
                        "width": obj.bbox_width,
                        "height": obj.bbox_height
                    },
                    "area": obj.area,
                    "image_base64": obj.image_base64,
                    "image_format": obj.image_format
                }
                pages_data[obj.page_number]["extracted_objects"].append(obj_data)
                pages_data[obj.page_number]["object_count"] += 1
        
        # Tạo response
        result = {
            "pdf_document_id": pdf_doc.id,
            "filename": pdf_doc.filename,
            "file_size": pdf_doc.file_size,
            "total_pages": pdf_doc.total_pages,
            "processing_status": pdf_doc.processing_status,
            "upload_time": pdf_doc.upload_time.isoformat(),
            "total_objects": len(extracted_objects),
            "pages": list(pages_data.values())
        }
        
        return result
    
    @staticmethod
    async def get_page_objects(db: AsyncSession, page_image_id: int) -> List[Dict]:
        """
        Lấy tất cả objects của một page cụ thể
        
        Args:
            db: Database session
            page_image_id: ID của page image
            
        Returns:
            List[Dict]: Danh sách objects của page
        """
        objects_result = await db.execute(
            select(ExtractedObject).where(ExtractedObject.page_image_id == page_image_id)
            .order_by(ExtractedObject.object_id)
        )
        objects = objects_result.scalars().all()
        
        result = []
        for obj in objects:
            obj_data = {
                "object_id": obj.object_id,
                "bbox": {
                    "x": obj.bbox_x,
                    "y": obj.bbox_y,
                    "width": obj.bbox_width,
                    "height": obj.bbox_height
                },
                "area": obj.area,
                "image_base64": obj.image_base64,
                "image_format": obj.image_format
            }
            result.append(obj_data)
        
        return result
    
    @staticmethod
    async def save_page_extract_json(
        db: AsyncSession,
        pdf_document_id: int,
        page_number: int,
        json_path: dict
    ) -> PageExtractedJson:
        """Lưu page image vào database"""
        page_extracted_json = PageExtractedJson(
            pdf_document_id=pdf_document_id,
            page_number=page_number,
            json_path=json_path,
        )
        db.add(page_extracted_json)
        await db.commit()
        await db.refresh(page_extracted_json)
        return page_extracted_json
    
    @staticmethod
    async def cleanup_old_data() -> Dict:
        """Clean up old data, keep only latest PDF document and its related data"""
        try:
            logger.info("🧹 Starting database cleanup...")
            
            async with async_engine.begin() as conn:
                # 1. Find the max PDF document ID
                result = await conn.execute(text("SELECT MAX(id) as max_id FROM pdf_documents"))
                max_pdf_id = result.scalar()
                
                if not max_pdf_id:
                    logger.info("No data found in database")
                    return {
                        "status": "success",
                        "message": "No data found in database",
                        "deleted_records": {
                            "pdf_documents": 0,
                            "page_images": 0,
                            "extracted_objects": 0,
                            "page_extracted_json": 0
                        }
                    }
                
                logger.info(f"📄 Latest PDF document ID: {max_pdf_id}")
                
                # 2. Count records before deletion
                pdf_count = await conn.execute(text("SELECT COUNT(*) FROM pdf_documents WHERE id != :max_id"), {"max_id": max_pdf_id})
                pages_count = await conn.execute(text("SELECT COUNT(*) FROM page_images WHERE pdf_document_id != :max_id"), {"max_id": max_pdf_id})
                objects_count = await conn.execute(text("SELECT COUNT(*) FROM extracted_objects WHERE pdf_document_id != :max_id"), {"max_id": max_pdf_id})
                json_count = await conn.execute(text("SELECT COUNT(*) FROM page_extracted_json WHERE pdf_document_id != :max_id"), {"max_id": max_pdf_id})
                
                deleted_counts = {
                    "pdf_documents": pdf_count.scalar(),
                    "page_images": pages_count.scalar(),
                    "extracted_objects": objects_count.scalar(),
                    "page_extracted_json": json_count.scalar()
                }
                
                # 3. Delete old records (in correct order due to foreign keys)
                logger.info("🗑️ Deleting old extracted objects...")
                await conn.execute(text("DELETE FROM extracted_objects WHERE pdf_document_id != :max_id"), {"max_id": max_pdf_id})
                
                logger.info("🗑️ Deleting old page extracted json...")
                await conn.execute(text("DELETE FROM page_extracted_json WHERE pdf_document_id != :max_id"), {"max_id": max_pdf_id})
                
                logger.info("🗑️ Deleting old page images...")
                await conn.execute(text("DELETE FROM page_images WHERE pdf_document_id != :max_id"), {"max_id": max_pdf_id})
                
                logger.info("🗑️ Deleting old PDF documents...")
                await conn.execute(text("DELETE FROM pdf_documents WHERE id != :max_id"), {"max_id": max_pdf_id})
                
                # 4. Get remaining record counts
                remaining_pdf = await conn.execute(text("SELECT COUNT(*) FROM pdf_documents"))
                remaining_pages = await conn.execute(text("SELECT COUNT(*) FROM page_images"))
                remaining_objects = await conn.execute(text("SELECT COUNT(*) FROM extracted_objects"))
                remaining_json = await conn.execute(text("SELECT COUNT(*) FROM page_extracted_json"))
                
                remaining_counts = {
                    "pdf_documents": remaining_pdf.scalar(),
                    "page_images": remaining_pages.scalar(),
                    "extracted_objects": remaining_objects.scalar(),
                    "page_extracted_json": remaining_json.scalar()
                }
                
                total_deleted = sum(deleted_counts.values())
                logger.info(f"✅ Database cleanup completed! Deleted {total_deleted} records total")
                
                return {
                    "status": "success",
                    "message": f"Database cleaned up successfully. Kept latest PDF document (ID: {max_pdf_id})",
                    "latest_pdf_document_id": max_pdf_id,
                    "deleted_records": deleted_counts,
                    "remaining_records": remaining_counts,
                    "total_deleted": total_deleted
                }
                
        except Exception as e:
            logger.error(f"❌ Database cleanup failed: {str(e)}", exc_info=True)
            raise Exception(f"Database cleanup failed: {str(e)}")
    
    @staticmethod
    async def get_pdf_document_by_id(db: AsyncSession, pdf_document_id: int) -> PDFDocument:
        """Lấy PDF document theo ID"""
        result = await db.execute(
            select(PDFDocument).where(PDFDocument.id == pdf_document_id)
        )
        return result.scalar_one_or_none()
    
    @staticmethod
    async def get_page_images_by_pdf_id(db: AsyncSession, pdf_document_id: int) -> List[PageImage]:
        """Lấy tất cả page images theo PDF document ID"""
        result = await db.execute(
            select(PageImage)
            .where(PageImage.pdf_document_id == pdf_document_id)
            .order_by(PageImage.page_number)
        )
        return result.scalars().all()
    
    @staticmethod
    async def get_extracted_objects_by_pdf_id(db: AsyncSession, pdf_document_id: int) -> List[ExtractedObject]:
        """Lấy tất cả extracted objects theo PDF document ID"""
        result = await db.execute(
            select(ExtractedObject)
            .where(ExtractedObject.pdf_document_id == pdf_document_id)
            .order_by(ExtractedObject.page_number, ExtractedObject.object_id)
        )
        return result.scalars().all()
    
    @staticmethod
    async def get_page_extracted_json_by_pdf_id(db: AsyncSession, pdf_document_id: int) -> List[PageExtractedJson]:
        """Lấy tất cả page extracted JSON theo PDF document ID"""
        result = await db.execute(
            select(PageExtractedJson)
            .where(PageExtractedJson.pdf_document_id == pdf_document_id)
            .order_by(PageExtractedJson.page_number)
        )
        return result.scalars().all()
    
    @staticmethod
    async def get_page_images_count_by_pdf_id(db: AsyncSession, pdf_document_id: int) -> int:
        """Đếm số page images theo PDF document ID"""
        result = await db.execute(
            select(PageImage.id).where(PageImage.pdf_document_id == pdf_document_id)
        )
        return len(result.scalars().all())
    
    @staticmethod
    async def get_extracted_objects_count_by_pdf_id(db: AsyncSession, pdf_document_id: int) -> int:
        """Đếm số extracted objects theo PDF document ID"""
        result = await db.execute(
            select(ExtractedObject.id).where(ExtractedObject.pdf_document_id == pdf_document_id)
        )
        return len(result.scalars().all())
    
    @staticmethod
    async def create_excel_document(
        db: AsyncSession,
        filename: str,
        file_size: int,
        models_data: dict = None,
        total_models: int = 0
    ):
        """Tạo record Excel document mới"""
        from .models import ExcelDocument
        
        # Serialize datetime objects in models_data
        serialized_models_data = json_serialize_datetime(models_data) if models_data else None
        
        excel_doc = ExcelDocument(
            filename=filename,
            file_size=file_size,
            models_data=serialized_models_data,
            total_models=total_models,
            processing_status="completed" if models_data else "pending"
        )
        db.add(excel_doc)
        await db.commit()
        await db.refresh(excel_doc)
        return excel_doc
    
    @staticmethod
    async def get_excel_document_by_id(db: AsyncSession, excel_document_id: int):
        """Lấy Excel document theo ID"""
        from .models import ExcelDocument
        
        result = await db.execute(
            select(ExcelDocument).where(ExcelDocument.id == excel_document_id)
        )
        return result.scalar_one_or_none()
    
    @staticmethod
    async def update_excel_status(db: AsyncSession, excel_document_id: int, status: str):
        """Cập nhật status của Excel document"""
        from .models import ExcelDocument
        
        await db.execute(
            update(ExcelDocument)
            .where(ExcelDocument.id == excel_document_id)
            .values(processing_status=status)
        )
        await db.commit()

    # Image Document methods
    @staticmethod
    async def save_image_document(
        db: AsyncSession,
        filename: str,
        file_size: int,
        image_content: bytes,
        ocr_result: Dict
    ) -> 'ImageDocument':
        """Save image document with OCR results to database - Updated for intelligent re-mapping"""
        from .models import ImageDocument
        import base64
        
        # Encode image to base64
        image_base64 = base64.b64encode(image_content).decode('utf-8')
        
        # Determine image format from filename
        image_format = filename.split('.')[-1].lower() if '.' in filename else 'jpg'
        
        # Create updated OCR result with proper structure
        updated_ocr_result = ocr_result.copy()
        
        # Store raw_response in OCR result if available
        if "raw_response" in ocr_result:
            updated_ocr_result["raw_response"] = ocr_result["raw_response"]
        
        # Store extracted_data (after intelligent re-mapping) in extracted_lines field
        if "extracted_data" in ocr_result:
            updated_ocr_result["extracted_lines"] = ocr_result["extracted_data"]
        elif "extracted_lines" in ocr_result:
            updated_ocr_result["extracted_lines"] = ocr_result["extracted_lines"]
        else:
            updated_ocr_result["extracted_lines"] = []
        
        image_doc = ImageDocument(
            filename=filename,
            file_size=file_size,
            image_base64=image_base64,
            image_format=image_format,
            processing_status="completed",
            ocr_result=updated_ocr_result,  # Full OCR result with raw_response and extracted_data
            ocr_type=ocr_result.get("ocr_type", "azure_openai_intelligent"),
            extracted_lines=updated_ocr_result["extracted_lines"],  # After intelligent re-mapping
            structured_info=ocr_result.get("structured_info", {}),
            method=ocr_result.get("method", "Azure OpenAI GPT-4V"),
            model_used=ocr_result.get("model", "gpt-4.1"),
            processing_time=ocr_result.get("processing_time", 0.0),
            total_lines=ocr_result.get("total_lines", 0)
        )
        
        db.add(image_doc)
        await db.commit()
        await db.refresh(image_doc)
        
        logger.info(f"Saved image document to database - ID: {image_doc.id}, Lines: {image_doc.total_lines}")
        logger.info(f"OCR result structure: raw_response={len(ocr_result.get('raw_response', []))}, extracted_data={len(ocr_result.get('extracted_data', []))}")
        return image_doc
    
    @staticmethod
    async def get_image_document_by_id(db: AsyncSession, image_document_id: int) -> 'ImageDocument':
        """Get image document by ID"""
        from .models import ImageDocument
        
        result = await db.execute(
            select(ImageDocument).where(ImageDocument.id == image_document_id)
        )
        return result.scalar_one_or_none()
    
    @staticmethod
    async def get_all_image_documents(db: AsyncSession, limit: int = 100) -> List['ImageDocument']:
        """Get all image documents with limit"""
        from .models import ImageDocument
        
        result = await db.execute(
            select(ImageDocument)
            .order_by(ImageDocument.upload_time.desc())
            .limit(limit)
        )
        return result.scalars().all()
    
    @staticmethod
    async def update_image_document_status(db: AsyncSession, image_document_id: int, status: str):
        """Update image document processing status"""
        from .models import ImageDocument
        
        await db.execute(
            update(ImageDocument)
            .where(ImageDocument.id == image_document_id)
            .values(processing_status=status)
        )
        await db.commit()
    
    @staticmethod
    async def delete_image_document(db: AsyncSession, image_document_id: int) -> bool:
        """Delete image document by ID"""
        from .models import ImageDocument
        
        result = await db.execute(
            select(ImageDocument).where(ImageDocument.id == image_document_id)
        )
        image_doc = result.scalar_one_or_none()
        
        if image_doc:
            await db.delete(image_doc)
            await db.commit()
            logger.info(f"Deleted image document - ID: {image_document_id}")
            return True
        return False
