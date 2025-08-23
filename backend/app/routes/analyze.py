from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, Dict, Any
import asyncio
from services.llm_service import LLMService
from services.policy_service import PolicyService

router = APIRouter()

class AnalyzeRequest(BaseModel):
    content: str
    metadata: Optional[Dict[str, Any]] = None
    use_ai_analysis: Optional[bool] = True
    categories_filter: Optional[list] = None

class AnalyzeResponse(BaseModel):
    content: str
    analysis_id: str
    timestamp: str
    rule_based_analysis: Dict
    ai_analysis: Optional[Dict] = None
    final_compliance: Dict
    processing_time: float

@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_advertisement(request: AnalyzeRequest):
    """
    Analyze advertisement content against compliance policies
    """
    import time
    import uuid
    from datetime import datetime
    
    start_time = time.time()
    analysis_id = str(uuid.uuid4())
    
    try:
        # Initialize services
        policy_service = PolicyService()
        llm_service = LLMService()
        
        # Load policies (with optional category filtering)
        policies = policy_service.load_policies()
        if request.categories_filter:
            filtered_policies = []
            for category in request.categories_filter:
                filtered_policies.extend(policy_service.get_policies_by_category(category))
            policies = filtered_policies if filtered_policies else policies
        
        # Perform rule-based analysis
        rule_analysis = policy_service.validate_content_against_policies(
            request.content, policies
        )
        
        # Perform AI analysis if requested
        ai_analysis = None
        if request.use_ai_analysis:
            try:
                ai_analysis = await llm_service.analyze_content_compliance(
                    request.content, policies
                )
            except Exception as e:
                ai_analysis = {
                    "error": f"AI analysis failed: {str(e)}",
                    "overall_compliance": False,
                    "compliance_score": 0
                }
        
        # Combine analyses for final compliance decision
        final_compliance = _combine_analyses(rule_analysis, ai_analysis)
        
        processing_time = time.time() - start_time
        
        return AnalyzeResponse(
            content=request.content,
            analysis_id=analysis_id,
            timestamp=datetime.now().isoformat(),
            rule_based_analysis=rule_analysis,
            ai_analysis=ai_analysis,
            final_compliance=final_compliance,
            processing_time=round(processing_time, 3)
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

@router.get("/analyze/quick/{content}")
async def quick_analyze(content: str):
    """
    Quick analysis endpoint for simple content checking
    """
    try:
        policy_service = PolicyService()
        policies = policy_service.load_policies()
        
        analysis = policy_service.validate_content_against_policies(content, policies)
        
        return {
            "content": content,
            "is_compliant": analysis["is_compliant"],
            "compliance_score": analysis["compliance_score"],
            "violations_count": analysis["violations_found"],
            "risk_level": "high" if analysis["violations_found"] > 2 else "medium" if analysis["violations_found"] > 0 else "low"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Quick analysis failed: {str(e)}")

def _combine_analyses(rule_analysis: Dict, ai_analysis: Optional[Dict]) -> Dict:
    """
    Combine rule-based and AI analyses for final compliance decision
    """
    if not ai_analysis:
        return {
            "overall_compliance": rule_analysis["is_compliant"],
            "compliance_score": rule_analysis["compliance_score"],
            "total_violations": rule_analysis["violations_found"],
            "risk_level": "high" if rule_analysis["violations_found"] > 2 else "medium" if rule_analysis["violations_found"] > 0 else "low",
            "analysis_method": "rule_based_only"
        }
    
    # Weight rule-based analysis (40%) and AI analysis (60%)
    rule_score = rule_analysis["compliance_score"]
    ai_score = ai_analysis.get("compliance_score", 0)
    
    combined_score = (rule_score * 0.4) + (ai_score * 0.6)
    
    # Determine overall compliance (both must pass for true compliance)
    overall_compliance = (
        rule_analysis["is_compliant"] and 
        ai_analysis.get("overall_compliance", False)
    )
    
    # Combine violations
    total_violations = rule_analysis["violations_found"]
    if "violations" in ai_analysis:
        total_violations += len(ai_analysis["violations"])
    
    # Determine risk level
    ai_risk = ai_analysis.get("risk_level", "medium")
    rule_risk = "high" if rule_analysis["violations_found"] > 2 else "medium" if rule_analysis["violations_found"] > 0 else "low"
    
    # Take the higher risk level
    risk_levels = {"low": 1, "medium": 2, "high": 3}
    final_risk = max(ai_risk, rule_risk, key=lambda x: risk_levels.get(x, 2))
    
    return {
        "overall_compliance": overall_compliance,
        "compliance_score": round(combined_score, 1),
        "total_violations": total_violations,
        "risk_level": final_risk,
        "analysis_method": "combined",
        "rule_based_score": rule_score,
        "ai_score": ai_score
    }
