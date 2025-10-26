import cv2 as cv
import numpy as np
from typing import List
from dataclasses import dataclass
from ..piece import LegoPiece, BoxGeometry

@dataclass
class DetectionResult:
    """Resultado da detecção - APENAS dados, sem lógica de negócio"""
    pieces: List[LegoPiece]
    contours: List[np.ndarray]
    pieces_count: int
    partial_pieces_count: int

class Detector:
    """
    Detecta e analisa peças LEGO em máscaras binárias.
    """
    # BORDER_MARGIN: Margem para considerar contornos em contacto com as bordas como parciais
    BORDER_MARGIN = 5  
    def __init__(self, __img_shape = None):
        self.__img_shape = __img_shape
        self.__results = None
        
    def detect(self, mask):
        """
        Detecta e analisa peças LEGO em máscaras binárias e extrai cores.
        Params:
            mask (numpy.ndarray): Máscara binária com as peças a serem detectadas
        Returns:
            List[LegoPiece]: Lista de peças detectadas, com suas propriedades geométricas
        """
        self.__img_shape = mask.shape

        contours = self.__find_contours(mask)
        pieces = [self.__analyze_contour(contour) for contour in contours]
        partial_count = sum(1 for piece in pieces if piece.is_partial)
        
        self.__results = DetectionResult(
            pieces=pieces,
            contours=contours,
            pieces_count=len(pieces),
            partial_pieces_count=partial_count
        )
        
        return pieces
    
    def __find_contours(self, mask):
        """Encontra os contornos dos objetos na máscara."""
        contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    
        return [cnt for cnt in contours]
    
    def __analyze_contour(self, contour):
        """Analisa um contorno individual - responsabilidade CORE do detector."""
        min_area_rect = cv.minAreaRect(contour)
        center, dimensions, angle = min_area_rect
            
        width, height = dimensions
        if width > height:
            width, height = height, width # Garante que a altura é sempre o lado maior
            angle += 90

        geometry = BoxGeometry(
            center=center,
            dimensions=(width, height),
            angle=angle,
            bounding_box=cv.boxPoints(min_area_rect),
            contour=contour
        )
        
        return LegoPiece(
            geometry=geometry,
            area=cv.contourArea(contour),
            width=width,
            height=height,
            is_partial=self.__is_contour_touching_border(contour)
        )
    
    def __is_contour_touching_border(self, contour):
        """Identifica peças parcialmente fora da janela."""
        x, y, w, h = cv.boundingRect(contour)
        
        touches_left = x <= Detector.BORDER_MARGIN
        touches_right = x + w >= self.__img_shape[1] - Detector.BORDER_MARGIN
        touches_top = y <= Detector.BORDER_MARGIN
        touches_bottom = y + h >= self.__img_shape[0] - Detector.BORDER_MARGIN
        
        return any([touches_left, touches_right, touches_top, touches_bottom])
    
    def stats(self):
        """Estatísticas da detecção / métricas de performance."""
        if self.__results is not None:
            result = self.__results
            return {
                "total_pieces": result.pieces_count,
                "partial_pieces": result.partial_pieces_count,
                "complete_pieces": result.pieces_count - result.partial_pieces_count,
                "contours_analyzed": len(result.contours)
            }
    
    @property
    def results(self):
        return self.__results