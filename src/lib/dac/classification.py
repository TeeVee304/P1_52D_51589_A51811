import cv2 as cv
import numpy as np
from dataclasses import dataclass
from ..piece import LegoPiece, PieceType

@dataclass
class ClassificationResult:
    piece: LegoPiece
    piece_type: PieceType
    confidence: float = 0.0 # Confiança da classificação (0.0 a 1.0 - Sempre 1.0 para peças completas)

class Classifier:
    """
    Classe para classificação de peças Lego baseada no aspect ratio.
    """    
    # THRESHOLDS: Critérios de classificação com base no AR (tolerância de ±15%)
    THRESHOLDS = {
        PieceType.TWOBYTWO: (0.85, 1.15),   # AR: ~1 
        PieceType.TWOBYFOUR: (1.7, 2.4),    # AR: ~2  
        PieceType.TWOBYSIX: (2.55, 3.39),   # AR: ~3
        PieceType.TWOBYEIGHT: (3.40, 4.6)   # AR: ~4
    }
    # EXPECTED_RATIOS: Aspect ratios esperados para cada tipo de peça (para estimativa de peças parciais)
    EXPECTED_RATIOS = {
        PieceType.TWOBYTWO: 1.0,            # 2/2 = 1
        PieceType.TWOBYFOUR: 2.0,           # 4/2 = 2
        PieceType.TWOBYSIX: 3.0,            # 6/2 = 3
        PieceType.TWOBYEIGHT: 4.0           # 8/2 = 4
    }
    # RECTANGULARITY_THRESHOLD: Limite para considerar uma peça como retangular
    RECTANGULARITY_THRESHOLD = 0.70       
    # CONFIDENCE_THRESHOLD: Limite mínimo de confiança para aceitar estimativa de peça parcial
    CONFIDENCE_THRESHOLD = 0.8
    def __init__(self):
        self.__results = []

    def __str__(self):
        str = "Resultados da classificação:\n"
        for piece_type, count in self.__results.items():
            str += f"{piece_type.value}: {count}\n"
        return str
    
    def classify(self, pieces):
        """
        Classifica uma lista de peças Lego.
        Params:
            pieces (List[LegoPiece]) : Lista de peças para classificar.
        Returns:
            List[ClassificationResult] : Lista de resultados de classificação.
        """
        self.__results = []
        
        for piece in pieces:
            if piece.is_partial:
                result = self.__estimate_single(piece)
            else:
                result = self.__classify_single(piece)
            self.__results.append(result)
        
        return self.__results
    
    def __classify_single(self, piece):
        """
        Classifica uma peça completa usando aspect ratio e retangularidade.
        Params:
            piece (LegoPiece) : Peça completa para classificar.
        Returns:
            ClassificationResult : Resultado da classificação.
        """
        if not self.__is_rectangular(piece):
            return ClassificationResult(
                piece=piece,
                piece_type=PieceType.INDEF,
                confidence=1.0
            )
        
        for piece_type, (min_ratio, max_ratio) in Classifier.THRESHOLDS.items():
            if min_ratio <= piece.aspect_ratio <= max_ratio:
                return ClassificationResult(
                    piece=piece,
                    piece_type=piece_type,
                    confidence=1.0
                )
        
        return ClassificationResult(
            piece=piece,
            piece_type=PieceType.INDEF,
            confidence=1.0
        )
    
    def __estimate_single(self, piece):
        """
        Estima o tipo de uma peça parcial usando heurísticas.
        Params:
            piece (LegoPiece) : Peça parcial para classificar
        Returns:
            ClassificationResult : Resultado da classificação estimada
        """
        if not self.__is_rectangular(piece):
            return ClassificationResult(
                piece=piece,
                piece_type=PieceType.INDEF,
                confidence=0.0
            )
        best_match = PieceType.INDEF
        best_confidence = 0.0
        
        for piece_type, expected_ratio in Classifier.EXPECTED_RATIOS.items():
            confidence = self.__calc_confidence(piece, expected_ratio)
            if confidence > best_confidence:
                best_confidence = confidence
                best_match = piece_type
        
        if best_confidence >= Classifier.CONFIDENCE_THRESHOLD:
            return ClassificationResult(
                piece=piece,
                piece_type=best_match,
                confidence=best_confidence
            )
        else:
            return ClassificationResult(
                piece=piece,
                piece_type=PieceType.INDEF,  
                confidence=best_confidence
            )
        
    def __calc_confidence(self, piece, expected_ratio):
        """
        Calcula confiança para peças parciais baseado no desvio do aspect ratio esperado
        e na completude da peça.
        Params:
            piece (LegoPiece): Peça parcial a ser avaliada.
            expected_ratio (float): Aspect ratio esperado para o tipo de peça
        """
        ratio_error = abs(piece.aspect_ratio - expected_ratio) # Erro absoluto do aspect ratio
        
        if piece.aspect_ratio > expected_ratio:                # Penaliza mais se o aspect ratio for maior que o esperado
            ratio_error *= 1.5
        
        theoretical_area = piece.width * piece.height          # Cálculo da "completude" da peça parcial
        completeness = piece.area / theoretical_area if theoretical_area > 0 else 0
        
        adjusted_error = ratio_error / (completeness + 0.1)    # Ajusta o erro baseado na completude (mais completa = menor erro)
        
        max_reasonable_error = 2.0                             # Erro máximo razoável para normalização
        confidence = 1.0 - min(adjusted_error / max_reasonable_error, 1.0)
        
        return max(0.0, min(confidence, 1.0))
    
    def __is_rectangular(self, piece):
        """
        Verifica se uma peça é aproximadamente retangular.
        Params:
            piece (LegoPiece): Peça a ser verificada   
        Returns:
            bool : True se a peça for aproximadamente retangular, False caso contrário
        """
        return piece.rectangularity >= Classifier.RECTANGULARITY_THRESHOLD

    @property
    def results(self):
        """Retorna todos os resultados de classificação"""
        return self.__results.copy()

    @property
    def pieces(self):
        """Retorna lista compatível (peça, tipo) para transição"""
        return [
            (result.piece, result.piece_type) 
            for result in self.__results
        ]