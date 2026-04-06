"""Feature extraction and matching module."""

from mandorlo.features.descriptor import PieceDescriptor, PieceDescriptorExtractor
from mandorlo.features.edge_extractor import EdgeFeatureExtractor
from mandorlo.features.matcher import MatchCandidate, MatchResult, PieceMatcher

__all__ = [
    "PieceDescriptor",
    "PieceDescriptorExtractor",
    "EdgeFeatureExtractor",
    "MatchCandidate",
    "MatchResult",
    "PieceMatcher",
]
