import cv2 as cv
import numpy as np
from typing import Tuple, Dict, Optional
from dataclasses import dataclass
from .toolkit.bwLabel import labeling
from .toolkit.psColor import Gray2PseudoColor, CreateColorMap
from ..piece import PieceType

@dataclass
class Config:
    """Configurações de visualização."""
    piece_colors: Dict[PieceType, Tuple[int, int, int]] = None
    font_scale: float = 0.5
    font_thickness: int = 1
    contour_thickness: int = 3
    show_confidence: bool = True
    show_aspect_ratio: bool = True

    def __post_init__(self):
        """
        __post_init__ é um método especial do dataclass que é chamado após a inicialização.
         Aqui garantimos que o dicionário de cores está sempre inicializado.
        """
        if self.piece_colors is None:
            self.piece_colors = {
                PieceType.TWOBYTWO: (0, 200, 0),      # Verde
                PieceType.TWOBYFOUR: (200, 0, 0),     # Azul  
                PieceType.TWOBYSIX: (200, 0, 200),    # Magenta
                PieceType.TWOBYEIGHT: (0, 0, 200),    # Vermelho
                PieceType.INDEF: (80, 80, 80)         # Cinzento
            }

class Visualizer:
    """Responsável por toda a renderização visual de peças de LEGO."""
    def __init__(self, config = None):
        self.__config = config or Config()
    
    def draw_detection(self, img, pieces):
        """Desenha resultados da detecção na imagem. Refere-se aos contornos."""
        result_img = img.copy()
        for i, piece in enumerate(pieces):
            color = (0, 0, 200) if piece.is_partial else (0, 200, 0)
            # Contornos
            cv.drawContours(
                result_img, 
                [piece.geometry.contour], 
                -1, 
                color, 
                self.__config.contour_thickness
            )
            # Informações - Deteção
            self.__draw_piece_info(result_img, piece, i, color)
        return result_img

    def draw_classification(self, img, classification_results):
        """Desenha os resultados da classificação na imagem."""
        result_img = img.copy()
        for i, classif_result in enumerate(classification_results):
            piece = classif_result.piece
            piece_type = classif_result.piece_type
            color = self.__config.piece_colors.get(piece_type, (128, 128, 128))
            # Bounding box (cor conforme o tipo)
            box_points = np.int32(piece.geometry.bounding_box)
            cv.drawContours(
                result_img,
                [box_points],
                0,
                color,
                self.__config.contour_thickness
            )
            self.__draw_classif_info(result_img, classif_result, color)
        return result_img

    def draw_combined(self, img, pieces, classification_results):
        """Desenha detecção e classificação combinadas."""
        result_img = img.copy()
        # Contornos da deteção
        for piece in pieces:
            color = (0, 0, 255) if piece.is_partial else (0, 255, 0)
            cv.drawContours(
                result_img,
                [piece.geometry.contour],
                -1,
                color,
                1
            )
        # Bounding boxes e info. de classificação
        for i, classif_result in enumerate(classification_results):
            piece = classif_result.piece
            piece_type = classif_result.piece_type
            color = self.__config.piece_colors.get(piece_type, (128, 128, 128))

            box_points = np.int32(piece.geometry.bounding_box)
            cv.drawContours(
                result_img,
                [box_points],
                0,
                color,
                self.__config.contour_thickness
            )
            self.__draw_classif_info(result_img, classif_result, color)
        return result_img

    def draw_processing_steps(self, processing_steps):
        """Exibe visualmente as etapas do processamento morfológico referentes à separação de peças."""
        for step_name, step_image in processing_steps.items():
            if len(step_image.shape) == 2:
                display_image = cv.cvtColor(step_image, cv.COLOR_GRAY2BGR)
            else:
                display_image = step_image.copy()

        cv.imshow(f"Processing Step: {step_name}", display_image)
        cv.waitKey(0)
        cv.destroyAllWindows()

    def draw_color_map(self, mask):
        """Gera um color map a partir de uma máscara binária."""
        # Aplica labeling na máscara
        num_labels, labeled_image = labeling(mask)
        
        # Cria mapa de cores
        color_map = CreateColorMap(num_labels + 1, firstColorBlack=1)
        
        # Converte para imagem colorida
        return Gray2PseudoColor(labeled_image.astype(np.uint8), color_map)

    def __draw_piece_info(self, img, piece, piece_number, color):
        """Desenha as informações básicas da peça."""
        center_x, center_y = int(piece.geometry.center[0]), int(piece.geometry.center[1])
        # Número da peça
        cv.putText(
            img,
            f"{piece_number}",
            (center_x, center_y),
            cv.FONT_HERSHEY_SIMPLEX,
            self.__config.font_scale,
            color,
            self.__config.font_thickness
        )
        # Status
        status = "INCOMPLETA" if piece.is_partial else "COMPLETA"
        cv.putText(
            img,
            status,
            (center_x - 25, center_y - 20),
            cv.FONT_HERSHEY_SIMPLEX,
            self.__config.font_scale - 0.1,
            color,
            self.__config.font_thickness
        )
        # Aspect ratio
        if self.__config.show_aspect_ratio:
            cv.putText(
                img,
                f"AR:{piece.aspect_ratio:.2f}",
                (center_x - 25, center_y + 20),
                cv.FONT_HERSHEY_SIMPLEX,
                self.__config.font_scale - 0.1,
                color,
                self.__config.font_thickness
            )

    def __draw_classif_info(self, img, classification_result, color):
        """Desenha as informações de classificação da peça, incluindo confiança para peças parciais."""
        piece = classification_result.piece
        piece_type = classification_result.piece_type
        confidence = classification_result.confidence
        center_x, center_y = int(piece.geometry.center[0]), int(piece.geometry.center[1])
        # Tipo da peça
        cv.putText(
            img,
            piece_type.value,
            (center_x - 20, center_y - 5),
            cv.FONT_HERSHEY_SIMPLEX,
            self.__config.font_scale,
            color,
            self.__config.font_thickness
        )
        # Aspect ratio
        if self.__config.show_aspect_ratio:
            cv.putText(
                img,
                f"AR:{piece.aspect_ratio:.2f}",
                (center_x - 25, center_y + 15),
                cv.FONT_HERSHEY_SIMPLEX,
                self.__config.font_scale - 0.1,
                color,
                self.__config.font_thickness
            )
        # Confiança (somente para peças parciais)
        if piece.is_partial and self.__config.show_confidence:
            cv.putText(
                img,
                f"Conf:{(confidence*100):.1f}%",
                (center_x - 25, center_y + 35),
                cv.FONT_HERSHEY_SIMPLEX,
                self.__config.font_scale - 0.1,
                color,
                self.__config.font_thickness
            )