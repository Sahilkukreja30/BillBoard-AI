from fastapi import APIRouter, UploadFile, File, HTTPException, Form
from pydantic import BaseModel
from typing import Optional, Dict, Any
import io
from PIL import Image
import uuid
from datetime import datetime

from services.image_service import ImageService
from services.policy_service import PolicyService
from services.llm_service import LLMService

router = APIRouter()

class ImageAnalysisResponse(BaseModel):
    analysis_id: str
    timestamp: str
    image_metadata: Dict
    extracted_text: str
    text_extraction_details: Dict
    rule_based_analysis: Dict
    ai_analysis: Optional[Dict] = None
    final_compliance: Dict
    processing_time: float

@router.post("/analyze/image", response_model=ImageAnalysisResponse)
async def analyze_billboard_image(
    file: UploadFile = File(..., description="Billboard image file"),
    use_ai_analysis: bool = Form(True),
    use_vision_api: bool = Form(True),
    categories_filter: Optional[str] = Form(None)
):
    """
    Analyze billboard image for compliance violations
    """
    import time
    
    start_time = time.time()
    analysis_id = str(uuid.uuid4())
    
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read and process image
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data))
        
        # Initialize services
        image_service = ImageService()
        policy_service = PolicyService()
        llm_service = LLMService()
        
        # Perform comprehensive image analysis
        image_analysis = await image_service.comprehensive_image_analysis(image)
        
        if 'error' in image_analysis:
            raise HTTPException(status_code=400, detail=image_analysis['error'])
        
        extracted_text = image_analysis['final_text']
        
        if not extracted_text or len(extracted_text.strip()) < 5:
            raise HTTPException(
                status_code=400, 
                detail="Could not extract sufficient text from image. Please ensure the image contains clear, readable text."
            )
        
        # Load policies with optional filtering
        policies = policy_service.load_policies()
        if categories_filter:
            filter_list = [cat.strip() for cat in categories_filter.split(',')]
            filtered_policies = []
            for category in filter_list:
                filtered_policies.extend(policy_service.get_policies_by_category(category))
            policies = filtered_policies if filtered_policies else policies
        
        # Perform rule-based analysis on extracted text
        rule_analysis = policy_service.validate_content_against_policies(extracted_text, policies)
        
        # Perform AI analysis if requested
        ai_analysis = None
        if use_ai_analysis:
            try:
                ai_analysis = await llm_service.analyze_content_compliance(extracted_text, policies)
            except Exception as e:
                ai_analysis = {
                    "error": f"AI analysis failed: {str(e)}",
                    "overall_compliance": False,
                    "compliance_score": 0
                }
        
        # Combine analyses for final compliance decision
        final_compliance = _combine_image_analyses(rule_analysis, ai_analysis, image_analysis)
        
        processing_time = time.time() - start_time
        
        return ImageAnalysisResponse(
            analysis_id=analysis_id,
            timestamp=datetime.now().isoformat(),
            image_metadata=image_analysis['metadata'],
            extracted_text=extracted_text,
            text_extraction_details={
                'ocr_analysis': image_analysis['ocr_analysis'],
                'vision_analysis': image_analysis.get('vision_analysis', {}),
                'extraction_success': image_analysis['extraction_success'],
                'methods_used': image_analysis['analysis_methods']
            },
            rule_based_analysis=rule_analysis,
            ai_analysis=ai_analysis,
            final_compliance=final_compliance,
            processing_time=round(processing_time, 3)
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Image analysis failed: {str(e)}")

@router.post("/analyze/image/quick")
async def quick_image_analyze(file: UploadFile = File(...)):
    """
    Quick image analysis for basic compliance checking
    """
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read and process image
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data))
        
        # Initialize services
        image_service = ImageService()
        policy_service = PolicyService()
        
        # Extract text using OCR only (faster)
        ocr_result = image_service.extract_text_from_image(image)
        extracted_text = ocr_result.get('combined_text', '')
        
        if not extracted_text or len(extracted_text.strip()) < 5:
            return {
                "error": "Could not extract text from image",
                "extracted_text": extracted_text,
                "compliance_status": "unknown"
            }
        
        # Quick rule-based analysis
        policies = policy_service.load_policies()
        analysis = policy_service.validate_content_against_policies(extracted_text, policies)
        
        return {
            "extracted_text": extracted_text,
            "is_compliant": analysis["is_compliant"],
            "compliance_score": analysis["compliance_score"],
            "violations_count": analysis["violations_found"],
            "risk_level": "high" if analysis["violations_found"] > 2 else "medium" if analysis["violations_found"] > 0 else "low",
            "processing_method": "quick_ocr"
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Quick image analysis failed: {str(e)}")

@router.post("/analyze/image/extract-text")
async def extract_text_from_image(file: UploadFile = File(...)):
    """
    Extract text from billboard image without compliance analysis
    """
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read and process image
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data))
        
        # Initialize image service
        image_service = ImageService()
        
        # Perform comprehensive text extraction
        analysis = await image_service.comprehensive_image_analysis(image)
        
        if 'error' in analysis:
            raise HTTPException(status_code=400, detail=analysis['error'])
        
        return {
            "extracted_text": analysis['final_text'],
            "metadata": analysis['metadata'],
            "ocr_details": analysis['ocr_analysis'],
            "vision_details": analysis.get('vision_analysis', {}),
            "extraction_success": analysis['extraction_success']
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Text extraction failed: {str(e)}")

def _combine_image_analyses(rule_analysis: Dict, ai_analysis: Optional[Dict], image_analysis: Dict) -> Dict:
    """
    Combine rule-based, AI, and image analyses for final compliance decision
    """
    # Base compliance from rule analysis
    base_compliance = {
        "overall_compliance": rule_analysis["is_compliant"],
        "compliance_score": rule_analysis["compliance_score"],
        "total_violations": rule_analysis["violations_found"],
        "analysis_method": "rule_based_only"
    }
    
    # Factor in text extraction quality
    extraction_quality = "high" if image_analysis['extraction_success'] else "low"
    
    if not ai_analysis:
        base_compliance.update({
            "risk_level": "high" if rule_analysis["violations_found"] > 2 else "medium" if rule_analysis["violations_found"] > 0 else "low",
            "text_extraction_quality": extraction_quality
        })
        return base_compliance
    
    # Combine with AI analysis
    rule_score = rule_analysis["compliance_score"]
    ai_score = ai_analysis.get("compliance_score", 0)
    
    # Adjust weights based on text extraction quality
    if extraction_quality == "high":
        combined_score = (rule_score * 0.4) + (ai_score * 0.6)
    else:
        # Give more weight to AI if OCR quality is poor
        combined_score = (rule_score * 0.3) + (ai_score * 0.7)
    
    # Overall compliance (both must pass)
    overall_compliance = (
        rule_analysis["is_compliant"] and 
        ai_analysis.get("overall_compliance", False)
    )
    
    # Combine violations
    total_violations = rule_analysis["violations_found"]
    if "violations" in ai_analysis:
        total_violations += len(ai_analysis["violations"])
    
    # Risk assessment
    ai_risk = ai_analysis.get("risk_level", "medium")
    rule_risk = "high" if rule_analysis["violations_found"] > 2 else "medium" if rule_analysis["violations_found"] > 0 else "low"
    
    risk_levels = {"low": 1, "medium": 2, "high": 3}
    final_risk = max(ai_risk, rule_risk, key=lambda x: risk_levels.get(x, 2))
    
    return {
        "overall_compliance": overall_compliance,
        "compliance_score": round(combined_score, 1),
        "total_violations": total_violations,
        "risk_level": final_risk,
        "analysis_method": "combined_with_image",
        "rule_based_score": rule_score,
        "ai_score": ai_score,
        "text_extraction_quality": extraction_quality
    }
