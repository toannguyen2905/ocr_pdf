"""
Database models for PDF document retrieval
Updated models to support file_id (UUID) lookup
"""
from sqlalchemy import Column, Integer, String, Text, DateTime, Float, JSON
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.sql import func

Base = declarative_base()


class PDFDocument(Base):
    """PDF document metadata"""
    __tablename__ = "pdf_documents"
    
    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    file_id = Column(String(255), unique=True, nullable=False, index=True)  # UUID from queue message_id
    tech_doc_id = Column(String(255), nullable=True, index=True)  # ID from tech-docs-svc via Dapr
    created_by = Column(String(255), nullable=True, index=True)  # User ID who created the document
    filename = Column(String(255), nullable=False)
    file_size = Column(Integer, nullable=False)
    total_pages = Column(Integer, nullable=False)
    template_name = Column(String(100), nullable=False, index=True)  # Template type from queue (e.g., "tuxedo", "pants") - REQUIRED
    template_name_dynamic_layout = Column(String(200), nullable=True, index=True)
    upload_time = Column(DateTime, default=func.now())
    processing_status = Column(String(50), default="pending")
    enable_ocr = Column(Integer, default=1)
    mime_type = Column(String(100), nullable=True)  # MIME type of the document
    display_name = Column(String(255), nullable=True)  # Display name of the user
    source_system = Column(String(50), nullable=True, index=True)  # Source system that inserted/updated this record (e.g., 'docprocess')
    operation_type = Column(String(20), nullable=True)  # Operation type: 'insert' or 'update'
    blob_name = Column(String(500), nullable=True)  # Blob storage path

    # Processing time tracking
    processing_started_at = Column(DateTime, nullable=True)  # When OCR processing started
    processing_completed_at = Column(DateTime, nullable=True)  # When OCR processing completed
    processing_duration_seconds = Column(Float, nullable=True)  # Total processing time in seconds

    # Error tracking fields
    error_message = Column(Text, nullable=True)  # Full error details + traceback
    error_type = Column(String(100), nullable=True)  # Error category: ocr_error, api_error, timeout_error, etc.
    failed_at = Column(DateTime, nullable=True)  # Timestamp when error occurred


class PageImage(Base):
    """Page image data with OCR results"""
    __tablename__ = "page_images"
    
    id = Column(Integer, primary_key=True, index=True)
    pdf_document_id = Column(Integer, nullable=False)  # Still use integer ID for relationships
    file_id = Column(String(255), nullable=False, index=True)  # UUID for easy lookup
    page_number = Column(Integer, nullable=False)
    width = Column(Integer, nullable=False)
    height = Column(Integer, nullable=False)
    image_base64 = Column(Text, nullable=False)
    image_format = Column(String(10), default="png")
    created_at = Column(DateTime, default=func.now())
    
    # OCR results for this page
    ocr_text = Column(Text, nullable=True)
    ocr_technical_specifications = Column(Text, nullable=True)  # HTML table


class PageExtractedImage(Base):
    """Extracted images from PDF pages"""
    __tablename__ = "page_extracted_images"
    
    id = Column(Integer, primary_key=True, index=True)
    pdf_document_id = Column(Integer, nullable=False)  # Still use integer ID for relationships
    file_id = Column(String(255), nullable=False, index=True)  # UUID for easy lookup
    page_number = Column(Integer, nullable=False)
    blob_url = Column(String(500), nullable=True)
    template_classifications = Column(JSON, nullable=True)  # Array of template names
    filename = Column(String(255), nullable=True)
    width = Column(Integer, nullable=True)
    height = Column(Integer, nullable=True)
    image_pdf_context = Column(String(500), nullable=True)  # Full context string (e.g., "4KFJ4410.pdf (Page 7 of 52)")
    created_at = Column(DateTime, default=func.now())


class ExtractedObject(Base):
    """Extracted objects from page images"""
    __tablename__ = "extracted_objects"
    
    id = Column(Integer, primary_key=True, index=True)
    page_image_id = Column(Integer, nullable=False)
    pdf_document_id = Column(Integer, nullable=False)  # Still use integer ID for relationships
    file_id = Column(String(255), nullable=False, index=True)  # UUID for easy lookup
    page_number = Column(Integer, nullable=False)
    object_id = Column(Integer, nullable=False)
    
    # Bounding box coordinates
    bbox_x = Column(Integer, nullable=False)
    bbox_y = Column(Integer, nullable=False)
    bbox_width = Column(Integer, nullable=False)
    bbox_height = Column(Integer, nullable=False)
    area = Column(Integer, nullable=False)
    
    # Image data
    image_base64 = Column(Text, nullable=False)
    image_format = Column(String(10), default="jpg")
    extracted_at = Column(DateTime, default=func.now())


class PageExtractedJson(Base):
    """Extracted JSON data from PDF pages"""
    __tablename__ = "page_extracted_json"
    
    id = Column(Integer, primary_key=True, index=True)
    pdf_document_id = Column(Integer, nullable=False)  # Still use integer ID for relationships
    file_id = Column(String(255), nullable=False, index=True)  # UUID for easy lookup
    page_number = Column(Integer, nullable=False)
    json_path = Column(JSON, nullable=False)
    extracted_at = Column(DateTime, default=func.now())


class ExcelDocument(Base):
    """Excel document data"""
    __tablename__ = "excel_documents"
    
    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String(255), nullable=False)
    file_size = Column(Integer, nullable=False)
    upload_time = Column(DateTime, default=func.now())
    processing_status = Column(String(50), default="pending")
    models_data = Column(JSON, nullable=True)  # Store the processed XLSM models data
    total_models = Column(Integer, default=0)


class ImageDocument(Base):
    """Image document data with OCR results"""
    __tablename__ = "image_documents"
    
    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String(255), nullable=False)
    file_size = Column(Integer, nullable=False)
    image_base64 = Column(Text, nullable=False)  # Store original image
    image_format = Column(String(10), nullable=False)  # jpg, png, etc.
    upload_time = Column(DateTime, default=func.now())
    processing_status = Column(String(50), default="pending")
    
    # OCR Results
    ocr_result = Column(JSON, nullable=True)  # Store full OCR result
    ocr_type = Column(String(50), nullable=True)  # default, fabric, structured, json
    extracted_lines = Column(JSON, nullable=True)  # Store extracted text lines
    structured_info = Column(JSON, nullable=True)  # Store structured information
    
    # Processing metadata
    method = Column(String(100), nullable=True)  # Azure OpenAI GPT-4V
    model_used = Column(String(100), nullable=True)  # deployment name
    processing_time = Column(Float, nullable=True)  # seconds
    total_lines = Column(Integer, default=0)  # number of extracted lines



class ElementManager(Base):
    """Manager for tracking elements across pages and documents id | product_type | element_code | element_name | base_prompt | user_prompt | extracted_from_pdf - boolean   """
    __tablename__ = "element_manager"
    
    id = Column(Integer, primary_key=True, index=True)
    product_type = Column(String(100), nullable=False, index=True)  # e.g
    element_code = Column(String(100), nullable=False, index=True)  # e.g. "part_number", "description", "material"
    element_name = Column(String, nullable=False)  # e.g. "Part
    base_prompt = Column(Text, nullable=True)  # Base prompt for this element
    user_prompt = Column(Text, nullable=True)  # User-provided prompt for this element
    extracted_from_pdf = Column(Integer, default=1)  # Whether this element is extracted from PDF (1) or not (0)


class _ProductElementManagerMixin:
    """Shared schema for product-specific element manager tables."""

    id = Column(Integer, primary_key=True, index=True)
    product_type = Column(String(100), nullable=False, index=True)
    element_code = Column(String(100), nullable=False, index=True)
    element_name = Column(String, nullable=False)
    base_prompt = Column(Text, nullable=True)
    user_prompt = Column(Text, nullable=True)
    extracted_from_pdf = Column(Integer, default=1)


class ElementBlazerManager(_ProductElementManagerMixin, Base):
    __tablename__ = "element_blazer_manager"


class ElementCoatManager(_ProductElementManagerMixin, Base):
    __tablename__ = "element_coat_manager"


class ElementDressManager(_ProductElementManagerMixin, Base):
    __tablename__ = "element_dress_manager"


class ElementGhileManager(_ProductElementManagerMixin, Base):
    __tablename__ = "element_ghile_manager"


class ElementJacketManager(_ProductElementManagerMixin, Base):
    __tablename__ = "element_jacket_manager"


class ElementPantsManager(_ProductElementManagerMixin, Base):
    __tablename__ = "element_pants_manager"


class ElementPoloManager(_ProductElementManagerMixin, Base):
    __tablename__ = "element_polo_manager"


class ElementShirtManager(_ProductElementManagerMixin, Base):
    __tablename__ = "element_shirt_manager"


class ElementSkirtManager(_ProductElementManagerMixin, Base):
    __tablename__ = "element_skirt_manager"


class ElementTshirtManager(_ProductElementManagerMixin, Base):
    __tablename__ = "element_tshirt_manager"
