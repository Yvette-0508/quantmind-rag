"""
Verifier for QuantMind RAG System - Hallucination Mitigation

Based on research:
- InterpDetect: ECS vs PKS scoring for hallucination detection
- RAGBench TRACe: Relevance, Utilization, Adherence, Completeness
- FAVA: Fine-grained claim verification

Verifies:
1. Claims are grounded in sources
2. Source authority is appropriate
3. No contradictions exist
"""

import logging
import re
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum

from ..models.document import KnowledgeUnit, SourceTier
from ..models.query import QueryResponse, Citation, VerificationResult

logger = logging.getLogger(__name__)


# =============================================================================
# CLAIM TYPES (Based on FAVA taxonomy)
# =============================================================================

class ClaimType(Enum):
    FACTUAL = "factual"
    NUMERICAL = "numerical"
    TEMPORAL = "temporal"
    ENTITY = "entity"
    RELATION = "relation"
    OPINION = "opinion"


@dataclass
class ExtractedClaim:
    """A single claim extracted from response"""
    text: str
    claim_type: ClaimType
    entities: List[str]
    numbers: List[str]
    dates: List[str]
    
    # Verification results
    is_verified: bool = False
    supporting_chunks: List[str] = None  # chunk IDs
    confidence: float = 0.0
    error_type: Optional[str] = None


# =============================================================================
# CLAIM EXTRACTOR
# =============================================================================

class ClaimExtractor:
    """Extract atomic claims from response text"""
    
    def __init__(self):
        self.number_pattern = re.compile(r'\$?[\d,]+\.?\d*%?|\d+\s*(?:million|billion|%)')
        self.date_pattern = re.compile(r'(?:Q[1-4]|FY)?\s*\d{4}|\d{1,2}/\d{1,2}/\d{2,4}')
    
    def extract_claims(self, text: str) -> List[ExtractedClaim]:
        """Extract claims from response text"""
        claims = []
        
        # Split into sentences
        sentences = self._split_sentences(text)
        
        for sentence in sentences:
            if self._is_claim(sentence):
                claim = self._create_claim(sentence)
                claims.append(claim)
        
        return claims
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences"""
        # Simple sentence splitting
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _is_claim(self, sentence: str) -> bool:
        """Check if sentence contains a verifiable claim"""
        # Skip meta-sentences
        skip_patterns = [
            r'^I don\'t',
            r'^Based on',
            r'^According to',
            r'^The context',
            r'^\[Source',
        ]
        
        for pattern in skip_patterns:
            if re.match(pattern, sentence, re.I):
                return False
        
        # Must contain some substantive content
        return len(sentence.split()) > 3
    
    def _create_claim(self, sentence: str) -> ExtractedClaim:
        """Create claim object from sentence"""
        # Extract numbers
        numbers = self.number_pattern.findall(sentence)
        
        # Extract dates
        dates = self.date_pattern.findall(sentence)
        
        # Determine claim type
        claim_type = self._classify_claim(sentence, numbers, dates)
        
        # Extract entity-like words (simplified)
        entities = self._extract_entities(sentence)
        
        return ExtractedClaim(
            text=sentence,
            claim_type=claim_type,
            entities=entities,
            numbers=numbers,
            dates=dates,
            supporting_chunks=[]
        )
    
    def _classify_claim(
        self,
        sentence: str,
        numbers: List[str],
        dates: List[str]
    ) -> ClaimType:
        """Classify claim type"""
        if numbers:
            return ClaimType.NUMERICAL
        elif dates:
            return ClaimType.TEMPORAL
        elif any(word in sentence.lower() for word in ['company', 'corp', 'inc']):
            return ClaimType.ENTITY
        else:
            return ClaimType.FACTUAL
    
    def _extract_entities(self, sentence: str) -> List[str]:
        """Extract potential entities from sentence"""
        # Simple capitalized word extraction
        words = sentence.split()
        entities = []
        
        for word in words:
            cleaned = word.strip('.,!?()[]')
            if cleaned and cleaned[0].isupper() and len(cleaned) > 1:
                entities.append(cleaned)
        
        return entities


# =============================================================================
# CLAIM VERIFIER
# =============================================================================

class ClaimVerifier:
    """Verify individual claims against source chunks"""
    
    def __init__(self, similarity_threshold: float = 0.6):
        self.similarity_threshold = similarity_threshold
    
    def verify_claim(
        self,
        claim: ExtractedClaim,
        knowledge_units: List[KnowledgeUnit]
    ) -> ExtractedClaim:
        """Verify a claim against available knowledge units"""
        
        best_match_score = 0.0
        supporting_chunks = []
        
        for unit in knowledge_units:
            # Check if claim content appears in source
            score = self._calculate_support_score(claim, unit)
            
            if score > self.similarity_threshold:
                supporting_chunks.append(unit.chunk_id)
                best_match_score = max(best_match_score, score)
        
        claim.is_verified = len(supporting_chunks) > 0
        claim.supporting_chunks = supporting_chunks
        claim.confidence = best_match_score
        
        # Check for specific error types
        if not claim.is_verified:
            claim.error_type = self._identify_error_type(claim, knowledge_units)
        
        return claim
    
    def _calculate_support_score(
        self,
        claim: ExtractedClaim,
        unit: KnowledgeUnit
    ) -> float:
        """Calculate how well a unit supports a claim"""
        score = 0.0
        source_text = unit.text.lower()
        claim_text = claim.text.lower()
        
        # Word overlap
        claim_words = set(claim_text.split())
        source_words = set(source_text.split())
        overlap = len(claim_words & source_words) / max(len(claim_words), 1)
        score += overlap * 0.4
        
        # Entity match
        for entity in claim.entities:
            if entity.lower() in source_text:
                score += 0.2
        
        # Number match (important for financial claims)
        for number in claim.numbers:
            if number in unit.text:
                score += 0.3
        
        # Date match
        for date in claim.dates:
            if date.lower() in source_text:
                score += 0.1
        
        return min(score, 1.0)
    
    def _identify_error_type(
        self,
        claim: ExtractedClaim,
        knowledge_units: List[KnowledgeUnit]
    ) -> Optional[str]:
        """Identify type of verification failure"""
        if claim.claim_type == ClaimType.NUMERICAL:
            # Check if numbers exist but are different
            for unit in knowledge_units:
                if any(entity.lower() in unit.text.lower() for entity in claim.entities):
                    # Entity found but numbers don't match
                    return "numerical_error"
            return "unverifiable_number"
        
        elif claim.claim_type == ClaimType.TEMPORAL:
            return "temporal_error"
        
        return "unsupported_claim"


# =============================================================================
# SOURCE AUTHORITY CHECKER
# =============================================================================

class SourceAuthorityChecker:
    """Check source authority and trust levels"""
    
    def __init__(self, min_tier: SourceTier = SourceTier.TIER_3_SECONDARY):
        self.min_tier = min_tier
    
    def check_sources(
        self,
        knowledge_units: List[KnowledgeUnit]
    ) -> Dict[str, Any]:
        """Check authority of sources used"""
        results = {
            "all_sources_trusted": True,
            "untrusted_sources": [],
            "tier_distribution": {},
            "warnings": []
        }
        
        for unit in knowledge_units:
            tier = unit.provenance.source_tier
            tier_name = tier.name
            
            # Count tier distribution
            results["tier_distribution"][tier_name] = \
                results["tier_distribution"].get(tier_name, 0) + 1
            
            # Check if source meets minimum tier
            if tier.value > self.min_tier.value:
                results["all_sources_trusted"] = False
                results["untrusted_sources"].append({
                    "chunk_id": unit.chunk_id,
                    "url": unit.provenance.source_url,
                    "tier": tier_name
                })
                results["warnings"].append(
                    f"Source {unit.provenance.source_url} has low trust tier: {tier_name}"
                )
        
        return results


# =============================================================================
# MAIN VERIFIER
# =============================================================================

class ResponseVerifier:
    """
    Main verification pipeline for hallucination mitigation.
    
    Implements multi-level verification:
    1. Claim extraction
    2. Claim-level verification
    3. Source authority checking
    4. Consistency checking
    """
    
    def __init__(
        self,
        similarity_threshold: float = 0.6,
        min_source_tier: SourceTier = SourceTier.TIER_3_SECONDARY
    ):
        self.claim_extractor = ClaimExtractor()
        self.claim_verifier = ClaimVerifier(similarity_threshold)
        self.authority_checker = SourceAuthorityChecker(min_source_tier)
    
    def verify(
        self,
        response: QueryResponse,
        knowledge_units: List[KnowledgeUnit]
    ) -> VerificationResult:
        """
        Verify response against source knowledge.
        
        Returns VerificationResult with:
        - Overall verification status
        - Per-claim verification results
        - Source authority assessment
        - Warnings and errors
        """
        # Extract claims from response
        claims = self.claim_extractor.extract_claims(response.answer)
        
        # Verify each claim
        verified_claims = []
        for claim in claims:
            verified = self.claim_verifier.verify_claim(claim, knowledge_units)
            verified_claims.append(verified)
        
        # Check source authority
        authority_result = self.authority_checker.check_sources(knowledge_units)
        
        # Check for contradictions
        contradictions = self._check_contradictions(verified_claims)
        
        # Compile results
        claims_verified = sum(1 for c in verified_claims if c.is_verified)
        claims_total = len(verified_claims)
        
        errors = []
        warnings = authority_result["warnings"].copy()
        
        # Add claim-level errors
        for claim in verified_claims:
            if not claim.is_verified:
                errors.append({
                    "type": claim.error_type or "unverified",
                    "claim": claim.text,
                    "severity": "high" if claim.claim_type == ClaimType.NUMERICAL else "medium"
                })
        
        # Add contradiction warnings
        warnings.extend(contradictions)
        
        # Calculate overall confidence
        if claims_total > 0:
            verification_rate = claims_verified / claims_total
        else:
            verification_rate = 1.0  # No claims to verify
        
        overall_confidence = verification_rate * 0.7 + \
                           (0.3 if authority_result["all_sources_trusted"] else 0.1)
        
        return VerificationResult(
            is_verified=verification_rate >= 0.7 and authority_result["all_sources_trusted"],
            overall_confidence=overall_confidence,
            claims_total=claims_total,
            claims_verified=claims_verified,
            claims_unverified=claims_total - claims_verified,
            claims_contradicted=len(contradictions),
            errors=errors,
            warnings=warnings,
            claim_results=[
                {
                    "claim": c.text,
                    "verified": c.is_verified,
                    "confidence": c.confidence,
                    "type": c.claim_type.value,
                    "error": c.error_type
                }
                for c in verified_claims
            ]
        )
    
    def _check_contradictions(
        self,
        claims: List[ExtractedClaim]
    ) -> List[str]:
        """Check for contradictions between claims"""
        contradictions = []
        
        # Simple contradiction detection: same entity, different numbers
        entity_numbers: Dict[str, List[Tuple[str, str]]] = {}
        
        for claim in claims:
            for entity in claim.entities:
                for number in claim.numbers:
                    key = entity.lower()
                    if key not in entity_numbers:
                        entity_numbers[key] = []
                    entity_numbers[key].append((number, claim.text))
        
        # Check for conflicting numbers for same entity
        for entity, number_claims in entity_numbers.items():
            if len(number_claims) > 1:
                numbers = set(nc[0] for nc in number_claims)
                if len(numbers) > 1:
                    contradictions.append(
                        f"Potential contradiction: {entity} has different values: {numbers}"
                    )
        
        return contradictions
    
    def quick_verify(
        self,
        response_text: str,
        source_texts: List[str]
    ) -> Tuple[bool, float]:
        """
        Quick verification without full pipeline.
        Returns (is_likely_grounded, confidence_score)
        """
        response_lower = response_text.lower()
        combined_sources = " ".join(source_texts).lower()
        
        # Check word overlap
        response_words = set(response_lower.split())
        source_words = set(combined_sources.split())
        
        overlap = len(response_words & source_words) / max(len(response_words), 1)
        
        # Check if key phrases from response appear in sources
        sentences = response_text.split('.')
        grounded_sentences = 0
        
        for sentence in sentences:
            sentence_lower = sentence.lower().strip()
            if len(sentence_lower) < 10:
                continue
            
            # Check if significant words appear in sources
            words = [w for w in sentence_lower.split() if len(w) > 4]
            if words:
                matches = sum(1 for w in words if w in combined_sources)
                if matches / len(words) > 0.5:
                    grounded_sentences += 1
        
        total_sentences = len([s for s in sentences if len(s.strip()) > 10])
        grounding_rate = grounded_sentences / max(total_sentences, 1)
        
        confidence = (overlap * 0.4) + (grounding_rate * 0.6)
        is_grounded = confidence > 0.5
        
        return is_grounded, confidence
