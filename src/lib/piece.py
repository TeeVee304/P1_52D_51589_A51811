import numpy as np
from enum import Enum
from dataclasses import dataclass
from typing import Tuple

class PieceType(Enum):
	"""Tipos de peças Lego reconhecidas."""
	TWOBYTWO   = '2x2'
	TWOBYFOUR  = '2x4'
	TWOBYSIX   = '2x6'
	TWOBYEIGHT = '2x8'
	INDEF      = 'Indef'

@dataclass
class BoxGeometry:
    """Geometria de fronteira de uma peça."""
    center: Tuple[float, float]     # Centro do retângulo (x,y)
    dimensions: Tuple[float, float] # Dimensões do retângulo (width, height)
    angle: float                    # Ângulo de rotação
    bounding_box: np.ndarray        # Pontos do retângulo de fronteira
    contour: np.ndarray             # Contorno

@dataclass
class LegoPiece:
    """Entidade que representa uma peça Lego detectada e armazena suas propriedades."""
    geometry: BoxGeometry      # Geometria de fronteira da peça
    area: float                # Área da peça
    width: float               # Largura da peça
    height: float              # Altura da peça
    is_partial: bool = False   # Indica se a peça está parcialmente fora da imagem

    @property
    def aspect_ratio(self):
        """Razão entre altura e largura da peça."""
        return self.height / self.width if self.width > 0 else 0
    
    @property
    def rectangularity(self):
        """Razão entre área real e área do retângulo de fronteira."""
        theoretical_area = self.width * self.height  
        if theoretical_area == 0:
            return 0
        return self.area / theoretical_area