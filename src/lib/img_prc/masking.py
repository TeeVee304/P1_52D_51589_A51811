import cv2 as cv
import numpy as np

class Mask:
    """Classe responsável pela criação de máscaras binárias e aplicação de operações morfológicas."""
    EKERNEL_SIZE = (75,75)  # Tamanho do kernel para operação morfológica: erosão
    DKERNEL_SIZE = (65,65)  # Tamanho do kernel para operação morfológica: dilatação
    MIN_MARGIN = -110       # Limite inferior para detecção do fundo azul
    MAX_MARGIN = 60        # Limite superior para detecção do fundo azul
    
    def generate(self, img):
        """
        Gera uma máscara para uma imagem.

        A máscara é gerada com base na cor do fundo, que foi delimitada com base na análise de histogramas. 
        A cor do fundo é obtida pela quantização dos pixels da imagem em tons de 16, e a máscara
        é gerada com base nessa cor mais os tons mais claros e mais escuros do fundo.

        A máscara é aplicada com operações morfológicas (dilatação e erosão) para remover
        pequenos ruídos e melhorar a qualidade da máscara.
        Params:
            img (np.ndarray): Imagem de entrada
        Returns:
            np.ndarray: Máscara gerada
        """
        if img is None or img.size == 0:
            raise ValueError("ERRO: Imagem inválida.")
        
        mblur_img_basic = cv.medianBlur(img, 31)
        mblur_img = cv.medianBlur(mblur_img_basic, 31)

        small = cv.resize(mblur_img, (100, 100)) # Reduz a resolução para acelerar
        pixels = small.reshape(-1, 3)            # Reorganiza pixels como linhas: [[B,G,R], [B,G,R], ...]
        quantized = (pixels // 16) * 16          # Quantização: dividir cada canal por 16

        colors, counts = np.unique(quantized, axis=0, return_counts=True) # Contar cores únicas quantizadas
        dominant_color = colors[np.argmax(counts)]                        # Cor mais comum

        # Margens de forma a abrangir tanto os tons mais claros como os mais escuros do fundo sem afetar outras cores
        minLim = np.clip(dominant_color.astype(np.int16) + Mask.MIN_MARGIN, 0, 255).astype(np.uint8)
        maxLim = np.clip(dominant_color.astype(np.int16) + Mask.MAX_MARGIN, 0, 255).astype(np.uint8)

        maskInv = cv.inRange(mblur_img, minLim, maxLim)
        mask = 255 - maskInv
        
        return self.__apply_morphology(mask)
    
    def __apply_morphology(self, mask):
        """
        Aplica operações morfológicas (erosão e dilatação) numa máscara binária
        com a finalidade de separação de peças conectadas.
        Params:
            mask (np.ndarray) : Máscara binária de entrada.
        Returns:
            np.ndarray: Máscara binária com peças separadas.
        """
        ekernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, Mask.EKERNEL_SIZE)
        dkernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, Mask.DKERNEL_SIZE)
        emask = cv.erode(mask, ekernel)
        dmask = cv.dilate(emask, dkernel)
        
        return dmask